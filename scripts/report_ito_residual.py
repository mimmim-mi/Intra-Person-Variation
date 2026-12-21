"""Xuất metric, kết quả can thiệp và biểu đồ tiến trình của ITO-Residual (báo cáo mục 4.8.2).

Hướng KHẢO SÁT, không thuộc pipeline Model 2 cuối cùng (V2).
"""

import argparse
import xml.etree.ElementTree as ET
import csv
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from diagnose_ito_population import load_model, plt, population, take
from model2.eval.bootstrap import auc_difference, gain_gap, paired_interval
from model2.eval.hypotheses import _controls, _groups, k1
from model2.eval.protocols import apply_threshold, b0_centroid_cosine, validate_protocol
from model2.models.residual import ITOResidual
from model2.train.checkpoint import fingerprint, read_checkpoint
from model2.train.config import authorized_data, load_config
from model2.train.validation import _metrics
from run_ito_residual import batches, collect, feature_tensor, publish

CI = dict(seed=42, replicates=1000)
OLD = Path("results/pilot/phase1")


def static_records(cache, manifest):
    """Điểm B0 (cosine tĩnh) cho mọi trial của manifest, kèm thông tin ô và nhãn."""
    rows = []
    from model2.models.residual import static_cosine
    for (na, nb), trials, args in batches(cache, manifest, 512):
        values = static_cosine(*args).tolist()
        galleries, probes = ([row[key] for row in trials] for key in ("a", "b"))
        reference = b0_centroid_cosine(cache.embeddings[galleries], cache.embeddings[probes])
        np.testing.assert_allclose(values, reference, rtol=1e-6, atol=1e-7)
        for row, score in zip(trials, values):
            rows.append(dict(cell=f"{na}x{nb}", label=row["label"], kind=row["kind"],
                             probe=str(cache.identity_ids[row["b"][0]]), b0=score))
    return rows


def legacy_scores(model, cache, inverse, manifest):
    """Điểm của ITO-Net cũ trên cùng manifest để đối chiếu."""
    stats = model.evidence_ema.snapshot()
    values = []
    for trials in _groups(manifest["trials"]).values():
        for start in range(0, len(trials), 160):
            rows = trials[start:start+160]
            a, b = (torch.from_numpy(inverse[np.asarray([row[key] for row in rows])])
                    for key in ("a", "b"))
            if (a < 0).any() or (b < 0).any():
                raise ValueError("OLD-P0 trial is outside validation")
            result = model.population_head(cache, a, b, a >= 0, b >= 0, stats)
            values.extend(result.score.tolist())
    return np.asarray(values, dtype=np.float32)


def decisions(values, metric, far=".001"):
    """Quyết định chấp nhận tại ngưỡng FAR cho trước lấy từ metric."""
    return apply_threshold(values, metric["operating"][str(float(far))]["threshold"])


def paired(y, first, second, probes, m1, m2):
    """So sánh cặp hai hệ: CI 95% của hiệu AUC và hiệu TAR, bootstrap theo danh tính probe."""
    first_decision, second_decision = decisions(first, m1), decisions(second, m2)
    changed = first_decision.astype(float) - second_decision
    positive = y == 1

    def tar(weights):
        w = weights[positive]
        return np.average(changed[positive], weights=w) if w.sum() else np.nan

    return dict(auc=paired_interval(probes, auc_difference(y, first, second), **CI),
                tar=paired_interval(probes, tar, **CI),
                genuine_fixed=int((positive & (changed > 0)).sum()),
                genuine_harmed=int((positive & (changed < 0)).sum()),
                impostor_fixed=int((~positive & (changed < 0)).sum()),
                impostor_harmed=int((~positive & (changed > 0)).sum()))


def scores_for(records, controls, train_alpha):
    """Tạo điểm của các hệ (B0, NEW-P0, POP-RES, EVIDENCE-ONLY, ...) từ bản ghi trial."""
    scores = {"B0": np.asarray([r["b0"] for r in records], dtype=np.float32)}
    scores["NEW-P0"] = scores["B0"].copy()
    if controls is not None:
        for key, system in (("population", "POP-RES"), ("evidence", "EVIDENCE-ONLY")):
            mean, scale, weights = map(torch.tensor, controls[key])
            x = (feature_tensor(records, key) - mean) / scale
            scores[system] = scores["B0"] + train_alpha * (x @ weights[:-1] + weights[-1]).tanh().numpy()
    return scores


def add_metrics(records, scores, manifest, historical):
    """Tính metric cho từng nhóm (overall, từng ô, hard, random) và so sánh cặp."""
    y, probes, cells, kinds = (np.asarray([r[k] for r in records]) for k in ("label", "probe", "cell", "kind"))
    groups = dict(overall=np.ones(len(y), dtype=bool))
    groups.update({cell: cells == cell for cell in sorted(set(cells))})
    groups.update({kind: (kinds == "genuine") | (kinds == kind) for kind in ("hard", "random")})
    overall = {system: _metrics(y, values) for system, values in scores.items()}
    result = dict(fingerprint=manifest["fingerprint"], trials=len(y), groups={}, paired={})
    for key, mask in groups.items():
        group = {}
        for system, values in scores.items():
            stat = overall[system] if key == "overall" else _metrics(y[mask], values[mask])
            if key != "overall":
                stat["operating"] = {}
                for far, point in overall[system]["operating"].items():
                    accept = decisions(values[mask], overall[system], far)
                    stat["operating"][far] = dict(threshold=point["threshold"], tar=float(accept[y[mask] == 1].mean()),
                                                  far=float(accept[y[mask] == 0].mean()))
            stat["delta_auc_b0"] = stat["roc_auc"] - group["B0"]["roc_auc"] if system != "B0" else 0.
            stat["delta_tar_b0"] = (stat["operating"]["0.001"]["tar"] - group["B0"]["operating"]["0.001"]["tar"]
                                    if system != "B0" else 0.)
            group[system] = stat
        prior = (historical["overall"] if key == "overall" else historical["by_cell"].get(key)) if historical else None
        if prior and "OLD-P0" not in group:
            old = dict(prior["population"])
            old["delta_auc_b0"] = old["roc_auc"] - group["B0"]["roc_auc"]
            if key == "overall":
                old["delta_tar_b0"] = old["operating"]["0.001"]["tar"] - group["B0"]["operating"]["0.001"]["tar"]
            else:
                old["operating"] = {}
            group["OLD-P0"] = old
        result["groups"][key] = group
    if "NEW-P" in scores:
        result["paired"]["overall"] = {other: paired(y, scores["NEW-P"], scores[other], probes,
                                                       overall["NEW-P"], overall[other])
                                       for other in ("B0", "POP-RES", "EVIDENCE-ONLY")}
        primary = np.asarray([r["primary"] for r in records])
        if primary.any():
            result["paired"]["primary"] = {
                other: paired(y[primary], scores["NEW-P"][primary], scores[other][primary], probes[primary],
                              overall["NEW-P"], overall[other]) for other in ("B0", "POP-RES", "EVIDENCE-ONLY")}
            for i, record in enumerate(records):
                record.update(p=float(scores["NEW-P"][i]), p0=float(scores["NEW-P0"][i]))
            result["k1"] = k1(records, CI)
            result["k1"]["headroom"] = 1 - roc_auc_score(y[primary], scores["B0"][primary])
        actual_gain = scores["NEW-P"] - scores["B0"]
        residual = np.asarray([r["correction"] for r in records])
        result["gain_gap"] = {
            key: paired_interval(probes, gain_gap(y, values), **CI)
            for key, values in (("bounded_unit_gain", residual), ("score_correction", actual_gain))}
        for key in ("genuine", "impostor"):
            mask = y == (key == "genuine")
            result.setdefault("gain_distribution", {})[key] = {
                name: np.quantile(values[mask], [0, .05, .25, .5, .75, .95, 1]).tolist()
                for name, values in (("bounded_unit_gain", residual), ("score_correction", actual_gain))}
        base = decisions(scores["B0"], overall["B0"])
        candidate = decisions(scores["NEW-P"], overall["NEW-P"])
        result["decision_examples"] = {"fixed": [], "harmed": []}
        for idx in np.flatnonzero(base != candidate):
            tag = "fixed" if int(candidate[idx]) == y[idx] else "harmed"
            examples = result["decision_examples"][tag]
            if len(examples) < 10:
                row = records[idx]
                examples.append(dict(trial=row.get("trial", int(idx)), cell=row["cell"], kind=row["kind"],
                                     b0=float(scores["B0"][idx]), new_p=float(scores["NEW-P"][idx]),
                                     label=int(y[idx]), accept_b0=bool(base[idx]), accept_new_p=bool(candidate[idx])))
    return result


def roc_auc_score(y, scores):
    """ROC-AUC dưới dạng float."""
    from sklearn.metrics import roc_auc_score as compute
    return float(compute(y, scores))


def plot_history(root):
    """Vẽ đường loss và gradient theo bước huấn luyện."""
    fig, axes = plt.subplots(3, 1, figsize=(9, 9))

    def trend(ax, steps, values, label):
        ax.plot(steps, values, lw=.55, alpha=.22)
        if len(steps) >= 50:
            ax.plot(steps[49:], np.convolve(values, np.ones(50) / 50, mode="valid"), label=label)
        else:
            ax.plot(steps, values, label=label)

    for stage, ax, components in (
        ("population", axes[1], ("genuine", "impostor", "dictionary", "diversity")),
        ("personal", axes[2], ("verification", "discrimination", "consistency")),
    ):
        path = root / f"{stage}.json"
        if not path.exists():
            ax.set_visible(False)
            continue
        history = json.loads(path.read_text())
        steps = [r["step"] for r in history]
        trend(axes[0], steps, [r["loss"] for r in history], stage)
        for component in components:
            trend(ax, steps, [r[component] for r in history], component)
        ax.set(title=stage, ylabel="Loss component")
        ax.legend()
    axes[0].set(title="ITO-Residual training", ylabel="Total loss")
    axes[0].legend()
    axes[2].set_xlabel("Iteration")
    fig.tight_layout()
    fig.savefig(root / "training_loss.png", dpi=150)
    plt.close(fig)


def plot_metrics(root, payload):
    """Vẽ biểu đồ AUC / TAR tổng hợp cho mỗi giao thức."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, (protocol, report) in enumerate(payload.items()):
        metrics = report["groups"]["overall"]
        systems = list(metrics)
        axes[i].bar(np.arange(len(systems))-.18, [metrics[s]["roc_auc"] for s in systems], .36, label="AUC")
        axes[i].bar(np.arange(len(systems))+.18, [metrics[s]["operating"]["0.001"]["tar"] for s in systems],
                    .36, label="TAR at validation FAR 0.1%")
        axes[i].set(title=protocol, ylim=(0, 1.02), xticks=np.arange(len(systems)), xticklabels=systems)
        axes[i].tick_params(axis="x", rotation=30)
        axes[i].legend()
    fig.tight_layout()
    fig.savefig(root / "validation_auc_tar.png", dpi=150)
    plt.close(fig)


def monitoring_snapshots(root):
    """Đọc các ảnh chụp metric theo dõi trong quá trình huấn luyện personal."""
    return [json.loads(path.read_text()) for path in sorted((root / "monitoring").glob("personal-*/metrics.json"))
            if path.parent.name != "personal-00000"]


def plot_milestones(root):
    """Vẽ metric theo dõi tại các mốc huấn luyện."""
    snapshots = monitoring_snapshots(root)
    if not snapshots:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for col, protocol in enumerate(("ito", "model1")):
        for system in ("B0", "NEW-P", "POP-RES", "EVIDENCE-ONLY"):
            metrics = [report["protocols"][protocol]["groups"]["overall"][system] for report in snapshots]
            steps = [report["step"] for report in snapshots]
            axes[0, col].plot(steps, [m["roc_auc"] for m in metrics], marker="o", label=system)
            axes[1, col].plot(steps, [m["operating"]["0.001"]["tar"] for m in metrics], marker="o", label=system)
        axes[0, col].set_title(protocol)
        axes[1, col].set_xlabel("Personal iteration")
    axes[0, 0].set_ylabel("AUC")
    axes[1, 0].set_ylabel("TAR at validation FAR 0.1%")
    axes[0, 0].legend()
    fig.suptitle("Fixed monitoring validation")
    fig.tight_layout()
    fig.savefig(root / "validation_milestones.png", dpi=150)
    plt.close(fig)


def write_document(root, payload, model, selected, cfg):
    """Ghi báo cáo Markdown tóm tắt ITO-Residual."""
    r01, r02 = (json.loads((root / f"{name}.json").read_text()) for name in ("r01", "r02"))
    checks = ", ".join(f"{key} {'PASS' if passed else 'FAIL'}" for key, passed in r02["checks"].items())
    network = ITOResidual() if model is None else model
    counts = [sum(p.numel() for p in network.parameters())]
    for stage in ("population", "personal"):
        network.set_stage(stage)
        counts.append(sum(p.numel() for p in network.parameters() if p.requires_grad))
    lines = ["# ITO-Residual v0.1 — Pilot Project III ngày 04/12/2026", "",
             "Cache thật với 194 identity train và 49 validation. CPU FP32, seed 42, 6 threads. "
             "Test 552 identity khóa, 126 identity excluded.", "",
             f"R01 cosine AUC 3+1 đạt {r01['raw_auc']:.6f} ở 512 chiều và {r01['projection_auc']:.6f} ở 256 chiều. "
             f"Effective rank từ {r01['raw']['effective_rank']:.2f} thành {r01['projection']['effective_rank']:.2f}.",
             "",
             f"R02 chạy 1.000 iteration. Genuine normalized cost từ {r02['initial']['genuine']:.6f} thành "
             f"{r02['final']['genuine']:.6f}, impostor cuối run {r02['final']['impostor']:.6f}. "
             f"R_G {r02['final']['dictionary']:.6g}, condition max {r02['final']['condition']:.4f}, "
             f"jitter {r02['jitter']:.4%}. {checks}.", "",
             f"Tổng tham số {counts[0]:,}. Trainable R02 {counts[1]:,}, R03 {counts[2]:,}. "
             "Projection và calibration dùng buffer.", "",
             "| Giao thức | Hệ thống | AUC | EER | TAR@FAR 0,1% | FAR thực | TAR@FAR 1% | FAR thực |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for protocol, result in payload.items():
        for system, metrics in result["groups"]["overall"].items():
            lower, upper = (metrics["operating"][far] for far in ("0.001", "0.01"))
            lines.append(f"| {protocol} | {system} | {metrics['roc_auc']:.6f} | {metrics['eer']:.6f} | "
                         f"{lower['tar']:.6f} | {lower['far']:.6f} | {upper['tar']:.6f} | {upper['far']:.6f} |")
    lines += ["", "B0 và NEW-P0 bằng nhau từng trial. OLD-P0 dùng lại số liệu validation từ checkpoint "
              "Phase 1 v2.3 bước 5.000 khi fingerprint cache, split và manifest khớp. "
              "Các nhóm hard, random và từng cell dùng ngưỡng pooled theo hệ thống khi có score theo trial. "
              "Khi chỉ có bảng lịch sử của OLD-P0, dùng AUC/EER theo cell để đối chiếu.", ""]
    personal = root / "personal.json"
    if personal.exists():
        last = json.loads(personal.read_text())[-1]
        scope = "R03 chẩn đoán sau khi cổng R02 FAIL" if (root / "r03_scope.json").exists() else "R03"
        lines += [f"{scope} đã ghi {last['step']:,} iteration. Tại bước cuối, verification loss "
                  f"{last['verification']:.5f}, discrimination {last['discrimination']:.5f}, "
                  f"consistency {last['consistency']:.5f} và gradient norm {last['grad_norm']:.5f}.", ""]
    if selected is not None:
        lines += [f"Alpha train {cfg['alpha']}, alpha chọn trên ITO validation {selected}.", ""]
        ito = payload["ito"]
        delta = ito["paired"]["overall"]["B0"]
        for key in ("k1", "k2", "k3"):
            lines.append(f"- {key.upper()} {ito[key]['status']}")
        lines += ["", f"ΔAUC NEW-P so với B0 trên ITO {delta['auc']['estimate']:+.7f}, "
                  f"CI 95% {delta['auc']['ci95']}. ΔTAR {delta['tar']['estimate']:+.7f}, "
                  f"CI 95% {delta['tar']['ci95']}. K1 headroom {ito['k1']['headroom']:.7f}.", "",
                  f"Tại FAR 0,1%, NEW-P sửa {delta['genuine_fixed']} genuine và {delta['impostor_fixed']} impostor, "
                  f"đồng thời làm sai {delta['genuine_harmed']} genuine và {delta['impostor_harmed']} impostor.", ""]
        if selected == 0:
            lines += ["Alpha 0 tối đa hóa AUC pooled trong grid đã chốt. Pilot chưa tìm thấy giá trị bổ sung "
                      "từ personal correction theo tiêu chí chọn alpha.", ""]
        elif delta["auc"]["ci95"][0] <= 0:
            lines += ["CI ΔAUC pooled chạm hoặc bao gồm 0. Chưa xác định được lợi ích AUC từ personal correction.", ""]
        if ito["k1"]["headroom"] < .005:
            lines += ["AUC headroom trên bốn ô chính thấp hơn ngưỡng ΔAUC 0,005 ngay cả với AUC 1,0. "
                      "Giữ ngưỡng K1 đã chốt.", ""]
        evidence = ito["paired"]["primary"]["EVIDENCE-ONLY"]["auc"]
        lines += [f"ΔAUC so với EVIDENCE-ONLY trên ô chính {evidence['estimate']:+.7f}, "
                  f"CI 95% {evidence['ci95']}.", ""]
        k3 = ito["k3"]
        if k3.get("index"):
            lines += [f"K3 I = {k3['index']['estimate']}, CI 95% {k3['index']['ci95']}, "
                      f"V_within = {k3['within']:.4g}, V_between = {k3['between']:.4g}, "
                      f"{k3['matched']} trial có donor khớp.", ""]
        lines += ["Khoảng tin cậy là mô tả pilot, có điều kiện theo alpha và ngưỡng chọn trên cùng validation. "
                  "Khả năng tổng quát hóa chưa được đo.", ""]
    else:
        lines += ["Bảng chính đang ở mốc B0 và các đối chứng alpha 0. "
                  "Kết quả monitoring dùng manifest riêng và được ghi bên dưới khi đã chạy.", ""]
    controls_only = root / "monitoring/personal-00000/metrics.json"
    if controls_only.exists():
        control_results = json.loads(controls_only.read_text())["protocols"]
        lines += ["| Monitoring | B0 AUC | POP-RES AUC | EVIDENCE-ONLY AUC |", "|---|---:|---:|---:|"]
        for protocol, panel in control_results.items():
            systems = panel["groups"]["overall"]
            aucs = [systems[name]["roc_auc"] for name in ("B0", "POP-RES", "EVIDENCE-ONLY")]
            lines.append(f"| {protocol} | {aucs[0]:.6f} | {aucs[1]:.6f} | {aucs[2]:.6f} |")
        lines.append("")
    snapshots = monitoring_snapshots(root)
    if snapshots:
        lines += ["## Validation tại các mốc monitoring", "",
                  "| Iteration | Alpha | ITO NEW-P AUC | ITO TAR@FAR 0,1% | 3+1 NEW-P AUC | 3+1 TAR@FAR 0,1% |",
                  "|---:|---:|---:|---:|---:|---:|"]
        for snapshot in snapshots:
            a, b = (snapshot["protocols"][protocol]["groups"]["overall"]["NEW-P"]
                    for protocol in ("ito", "model1"))
            lines.append(f"| {snapshot['step']} | {snapshot['alpha']} | {a['roc_auc']:.6f} | "
                         f"{a['operating']['0.001']['tar']:.6f} | {b['roc_auc']:.6f} | "
                         f"{b['operating']['0.001']['tar']:.6f} |")
        lines += ["", "Các mốc dùng cùng trial monitoring và alpha chọn trên ITO monitoring của từng checkpoint.", ""]
    diagnostic = root / "r02_fixed_epsilon.json"
    if diagnostic.exists():
        detail = json.loads(diagnostic.read_text())
        initial, final = detail["initial"], detail["final"]
        lines += ["## Chẩn đoán R02", "",
                  f"Epsilon EMA thay đổi từ {detail['denominators']['initial']:.6f} thành "
                  f"{detail['denominators']['final']:.6f}. Với epsilon cố định ở giá trị cuối và bỏ hạng prior "
                  f"của energy, genuine cost từ {initial['genuine']['fixed_epsilon']:.6f} thành "
                  f"{final['genuine']['fixed_epsilon']:.6f}, impostor từ {initial['impostor']['fixed_epsilon']:.6f} "
                  f"thành {final['impostor']['fixed_epsilon']:.6f}. Condition ζ p95 từ "
                  f"{initial['operator']['condition_p95']:.3f} thành {final['operator']['condition_p95']:.3f}. "
                  "Đây là phép đo bổ sung sau pilot. Kết quả cổng R02 giữ nguyên.", ""]
    tests = root / "pytest.xml"
    if tests.exists():
        suite = ET.parse(tests).getroot().find("testsuite")
        count, failures, errors, skipped = (int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
        lines += [f"Pytest toàn repository. PASS {count-failures-errors-skipped}, FAIL {failures+errors}, SKIP {skipped}.",
                  ""]
    lines += ["Thiết kế và module dùng chung xem `docs/ITO_RESIDUAL_ARCHITECTURE.md`. "
              "Số liệu theo cell, hard/random, CI và thay đổi quyết định nằm trong metrics.json và metrics.csv.", ""]
    (root / "ITO_RESIDUAL_PILOT_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")

@threadpool_limits.wrap(limits=1, user_api="blas")
@torch.inference_mode()
def report(root, data, model=None, cfg=None, controls=None, *, monitoring=False, step=None):
    """Điểm vào: tính toàn bộ metric và hình, ghi results/ito_residual/."""
    manifests = data.light_validation if monitoring else data.validation
    for manifest in manifests:
        validate_protocol(data.cache, manifest, data.split["validation"], split="validation")
    old = read_checkpoint(OLD / "milestone-05000.pt")["fingerprints"]
    expected = dict(dataset=data.cache.fingerprint(), split=fingerprint(data.split), validation=fingerprint(
        [[m["fingerprint"] for m in group] for group in (data.validation, data.light_validation)]))
    historical = (json.loads((OLD / "validation-05000.json").read_text())
                  if not monitoring and all(old.get(k) == v for k, v in expected.items()) else {})
    manifests = sorted(manifests, key=lambda m: m["protocol"])
    payload, grid, selected = {}, {}, None
    full = model is not None and step != 0
    if full and historical:
        old_model = load_model(5000)
        old_rows, old_inverse = take(data.cache, data.split["validation"])
        old_population = population(old_model, data.cache.embeddings[old_rows])
    if full and step is None:
        step = json.loads((root / "personal.json").read_text())[-1]["step"]
    for manifest in manifests:
        protocol = manifest["protocol"]
        records = (collect(model, data.cache, manifest, full=full) if model is not None
                   else static_records(data.cache, manifest))
        scores = scores_for(records, controls, cfg["alpha"] if cfg else None)
        if full:
            y = [r["label"] for r in records]
            gain = np.asarray([r["correction"] for r in records], dtype=np.float32)
            if protocol == "ito":
                grid = {alpha: roc_auc_score(y, scores["B0"] + alpha*gain) for alpha in cfg["alpha_grid"]}
                selected = max(grid, key=lambda alpha: (grid[alpha], -alpha))
            scores["NEW-P"] = scores["B0"] + selected*gain
        old_replay = None
        if full and historical:
            values = legacy_scores(old_model, old_population, old_inverse, manifest)
            measured = roc_auc_score(y, values)
            expected_old = historical[protocol]["overall"]["population"]["roc_auc"]
            matched = abs(measured - expected_old) <= 1e-6
            old_replay = dict(auc=measured, reference_auc=expected_old, matched=matched)
            if matched:
                scores["OLD-P0"] = values
        result = add_metrics(records, scores, manifest, historical.get(protocol))
        if old_replay is not None:
            result["old_p0_replay"] = old_replay
        if full and protocol == "ito":
            model.alpha = selected
            result.update(_controls(data.cache, model, manifest, ci=CI, swap_per_cell=100, duplicate_margin=.001))
        payload[protocol] = result
        print("Reported", protocol, {k: v["roc_auc"] for k, v in result["groups"]["overall"].items()}, flush=True)
    result_dir = root / "monitoring" / f"personal-{step:05d}" if monitoring else root
    result_dir.mkdir(parents=True, exist_ok=True)
    publish(result_dir / "metrics.json", dict(scope="monitoring" if monitoring else "full_validation",
                                             step=step, alpha=selected, alpha_grid=grid, protocols=payload))
    with (result_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("protocol", "group", "system", "auc", "eer", "tar_001", "far_001",
                         "tar_01", "far_01", "delta_auc_b0", "delta_tar_001_b0"))
        for protocol, report_data in payload.items():
            for group, systems in report_data["groups"].items():
                for system, stat in systems.items():
                    a, b = (stat["operating"].get(k, {}) for k in ("0.001", "0.01"))
                    writer.writerow((protocol, group, system, stat["roc_auc"], stat["eer"], a.get("tar"), a.get("far"),
                                     b.get("tar"), b.get("far"), stat["delta_auc_b0"], stat.get("delta_tar_b0")))
    if full:
        original = read_checkpoint(root / "checkpoints" /
                                   f"population-{cfg['population']['steps']:05d}.pt")["model"]
        applied = model.state_dict()
        fixed = [key for key in original if key.startswith(("population.", "evidence_ema."))]
        changed = [key for key in fixed if not torch.equal(original[key], applied[key])]
        publish(result_dir / "freeze_check.json", dict(
            checked_tensors=len(fixed), changed=changed,
            projection_equal=torch.equal(original["population.adapter.weight"], applied["population.adapter.weight"])))
        if changed:
            raise ValueError(f"Frozen R03 tensors changed: {changed}")
    plot_metrics(result_dir, payload)
    plot_milestones(root)
    if not monitoring:
        plot_history(root)
        write_document(root, payload, model, selected, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--controls-only", action="store_true")
    parser.add_argument("--monitoring", action="store_true")
    args = parser.parse_args()
    cfg = load_config(Path("configs/ito_residual.yaml"))
    torch.set_num_threads(cfg["threads"])
    data = authorized_data("data/ito/embeddings.npz", "data/ito/training_manifest.json")
    model = controls = step = None
    root = Path(cfg["output"])
    if args.controls_only:
        if not args.monitoring:
            parser.error("--controls-only requires --monitoring")
        model = ITOResidual(seed=cfg["seed"], alpha=cfg["alpha"]).eval()
        model.load_state_dict(read_checkpoint(root / "checkpoints/population-01000.pt")["model"])
        controls = json.loads((root / "calibration.json").read_text())["controls"]
        step = 0
    if args.checkpoint:
        state = read_checkpoint(args.checkpoint)
        expected = dict(config=fingerprint(cfg), dataset=data.cache.fingerprint(), split=fingerprint(data.split),
                        validation=fingerprint(data.validation), monitoring=fingerprint(data.light_validation))
        if state["stage"] != "personal" or state["keys"] != expected:
            raise ValueError("Expected a personal checkpoint with matching fingerprints")
        step = state["step"]
        model = ITOResidual(seed=cfg["seed"], alpha=cfg["alpha"]).eval()
        model.load_state_dict(state["model"])
        controls = state["controls"]
    if args.monitoring and step is None:
        parser.error("--monitoring requires --checkpoint or --controls-only")
    report(root, data, model, cfg, controls, monitoring=args.monitoring, step=step)
