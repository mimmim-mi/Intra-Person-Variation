"""Kiểm định giả thuyết K1 - K3 của ITO-Net (B0 / P0 / P) trên trial validation cố định.

Thuộc hướng KHẢO SÁT ITO-Net / ITO-Residual (báo cáo mục 3.4.1 - 3.4.2), không thuộc Model 2 cuối cùng (V2).
"""

from collections import defaultdict

import numpy as np
import torch

from model2.eval.bootstrap import auc_difference, gain_gap, paired_interval
from model2.eval.protocols import apply_threshold, b0_centroid_cosine, validate_protocol
from model2.eval.swap import MemoryMatcher, _batch, interventions
from model2.train.validation import _metrics


K1_CELLS = {(3, 2), (3, 3), (5, 2), (5, 3)}


def _primary(row):
    """Trial thuộc các ô chính (nhiều ảnh mỗi bên) dùng cho K1."""
    return (len(row["a"]), len(row["b"])) in K1_CELLS


def _cluster(cache, row):
    """Danh tính probe của trial (đơn vị bootstrap)."""
    return str(cache.identity_ids[row["b"][0]])


def _difference(y, a, b, clusters, ci):
    """CI 95% của hiệu AUC giữa hai bộ điểm, bootstrap theo danh tính probe."""
    if len(np.unique(y)) < 2:
        return None
    return paired_interval(clusters, auc_difference(y, a, b), **ci)


def _groups(rows):
    """Gom trial theo kích thước (n_A, n_B)."""
    cells = defaultdict(list)
    for row in rows:
        cells[len(row["a"]), len(row["b"])].append(row)
    return cells


def _positive_ci(result):
    """True nếu cận dưới của CI 95% lớn hơn 0."""
    return result is not None and result["ci95"][0] is not None and result["ci95"][0] > 0


def _score(cache, model, manifest, batch_size, full):
    """Chấm điểm mọi trial bằng mô hình (và B0) theo lô."""
    records = []
    for (na, nb), trials in _groups(manifest["trials"]).items():
        for start in range(0, len(trials), batch_size):
            rows = trials[start:start + batch_size]
            galleries, probes = ([row[key] for row in rows] for key in ("a", "b"))
            b0 = b0_centroid_cosine(cache.embeddings[galleries], cache.embeddings[probes])
            if model is not None:
                args, _ = _batch(cache, galleries, probes)
                output = model(*args, mode="full" if full else "p0")
            for index, row in enumerate(rows):
                record = dict(cell=f"{na}x{nb}", primary=_primary(row), probe=_cluster(cache, row),
                              kind=row["kind"], label=row["label"], b0=float(b0[index]))
                if model is not None:
                    record["p0"] = float(output.score0[index])
                    if full:
                        record.update(p=float(output.score[index]), within=float(output.within_gain[index]),
                                      cross=float(output.cross_gain[index]), dnn=float(output.nearest_distance[index]))
                records.append(record)
    return records


def _comparison(records, ci):
    """So sánh B0, P0, P trên cùng trial: metric và hiệu có CI."""
    labels = np.array([r["label"] for r in records])
    scores = {key: np.array([r[key] for r in records]) for key in ("b0", "p0", "p") if key in records[0]}
    metrics = {key: _metrics(labels, values) for key, values in scores.items()}
    result = dict(systems=metrics)
    positives = labels == 1
    for a, b in (("p", "p0"), ("p", "b0"), ("p0", "b0")):
        if a not in scores or b not in scores or len(np.unique(labels)) < 2:
            continue
        clusters = np.array([r["probe"] for r in records])
        thresholds = [metrics[k]["operating"]["0.001"]["threshold"] for k in (a, b)]
        changes = (apply_threshold(scores[a], thresholds[0]).astype(float)
                   - apply_threshold(scores[b], thresholds[1]).astype(float))
        def tar(weights):
            w = weights[positives]
            return np.average(changes[positives], weights=w) if w.sum() else np.nan
        result[f"{a}_minus_{b}"] = dict(
            auc=_difference(labels, scores[a], scores[b], clusters, ci),
            tar_at_validation_far_0_001=paired_interval(clusters, tar, **ci))
    return result


def k1(records, ci):
    """K1: trên các ô chính, P phải hơn P0 với CI dương."""
    rows = [row for row in records if row["primary"]]
    if not rows or len({r["label"] for r in rows}) < 2:
        return dict(status="INSUFFICIENT_PRIMARY_TRIALS")
    y, probe, p, p0, gains, distance = (
        np.array([r[key] for r in rows]) for key in ("label", "probe", "p", "p0", "within", "dnn")
    )
    auc = _difference(y, p, p0, probe, ci)
    gap = paired_interval(probe, gain_gap(y, gains), **ci)
    median = np.median(distance)
    strata = {key: dict(trials=int(mask.sum()), gain_gap=paired_interval(
        probe[mask], gain_gap(y[mask], gains[mask]), **ci))
        for key, mask in (("near", distance <= median), ("far", distance > median))}
    return dict(status="PASS" if _positive_ci(auc) and auc["estimate"] >= .005 and _positive_ci(gap)
                else "CRITERIA_NOT_MET", delta_auc=auc, gain_gap=gap, dnn_median=float(median),
                dnn_strata=strata, trials=len(rows))


def _controls(cache, model, manifest, *, ci, swap_per_cell, duplicate_margin):
    """Các đối chứng hoán đổi bộ nhớ (K2/K3): thay bộ nhớ bằng bộ nhớ khớp của danh tính khác."""
    matcher = MemoryMatcher(cache, model, manifest["identities"], seed=ci["seed"])
    attempts, eligible, observations, clusters, labels, evidence = 0, 0, [], [], [], []
    rng = np.random.default_rng(ci["seed"])
    for cell, trials in _groups(manifest["trials"]).items():
        if cell not in K1_CELLS:
            continue
        selected = []
        for label in (0, 1):
            indices = [i for i, row in enumerate(trials) if row["label"] == label]
            selected.extend(rng.permutation(indices)[:swap_per_cell])
        for start in range(0, len(selected), 16):
            rows, donors = [], []
            for i in selected[start:start+16]:
                row = trials[i]
                attempts += 1
                donor = matcher.choose(row["a"], row["b"])
                if donor is not None:
                    rows.append(row)
                    donors.append(donor)
            if not rows:
                continue
            observations.append(interventions(cache, model, rows, donors))
            eligible += len(rows)
            clusters.extend(_cluster(cache, r) for r in rows)
            labels.extend(r["label"] for r in rows)
            evidence.extend(d.effective_images for d in donors)
    eligibility = dict(attempted=attempts, matched=eligible, probe_identities=len(set(clusters)))
    if not observations:
        return dict(k2=dict(status="NO_ELIGIBLE_MATCH", **eligibility),
                    k3=dict(status="NO_ELIGIBLE_MATCH", **eligibility))
    y, probe, ntilde = np.asarray(labels), np.asarray(clusters), np.asarray(evidence)
    values = {k: np.concatenate([part[k] for part in observations]) for k in observations[0]}
    delta = {k: _difference(y, values[k], values["p0"], probe, ci) for k in ("p", "matched", "same", "random")}
    drop = _difference(y, values["p"], values["matched"], probe, ci)
    reference = delta["p"]["estimate"] if delta["p"] else None
    ratios = {key: delta[key]["estimate"] / reference
              if reference is not None and reference > 0 and delta[key] else None for key in ("matched", "same")}
    split = float(np.median(ntilde))
    strata = {name: _difference(y[mask], values["p"][mask], values["p0"][mask], probe[mask], ci)
              for name, mask in (("lower", ntilde <= split), ("upper", ntilde > split))}
    duplicate = paired_interval(probe, lambda w: np.average(values["duplicate_gain"], weights=w), **ci)
    passed = (ratios["matched"] is not None and ratios["matched"] <= .5 and ratios["same"] >= .8
              and _positive_ci(drop) and all(value is not None and value["estimate"] > 0 for value in strata.values())
              and duplicate["ci95"][1] is not None and duplicate["ci95"][1] <= duplicate_margin)
    k2 = dict(status="PASS" if passed else "CRITERIA_NOT_MET", **eligibility, delta_auc=delta,
              retained_fraction=ratios, matched_drop=drop, evidence_median=split, evidence_strata=strata,
              duplicate_gain_change=duplicate, proposed_duplicate_margin=duplicate_margin)
    within, between = values["within"], values["between"]

    def consistency(w):
        denom = np.average(between, weights=w)
        return 1 - np.average(within, weights=w) / denom if denom > 1e-8 else np.nan

    k3_interval = paired_interval(probe, consistency, **ci)
    k3 = dict(status="PASS" if _positive_ci(k3_interval) and k3_interval["estimate"] >= .1
              else ("UNDEFINED" if k3_interval["estimate"] is None else "CRITERIA_NOT_MET"),
              **eligibility, index=k3_interval, within=float(within.mean()), between=float(between.mean()))
    return dict(k2=k2, k3=k3)


@torch.inference_mode()
def research_validation(cache, manifests, identities, *, model=None, batch_size=64,
                        replicates=2000, seed=42, swap_per_cell=100, duplicate_margin=.001, full=True):
    """Chạy toàn bộ đánh giá nghiên cứu cho các manifest và trả về báo cáo."""
    if min(batch_size, replicates) < 1 or swap_per_cell < 0:
        raise ValueError("Invalid research validation configuration")
    ci = dict(replicates=replicates, seed=seed)
    reports = {}
    was_training = model.training if model is not None else None
    if model is not None:
        model.eval()
    try:
        for manifest in manifests:
            validate_protocol(cache, manifest, identities, split="validation")
            records = _score(cache, model, manifest, batch_size, full)
            systems = tuple(k for k in ("b0", "p0", "p") if k in records[0])
            overall = _comparison(records, ci)

            def metrics(rows):
                labels = np.asarray([r["label"] for r in rows])
                report = {}
                for system in systems:
                    scores = [row[system] for row in rows]
                    result = _metrics(labels, scores)
                    result["operating"] = {}
                    for far, op in overall["systems"][system]["operating"].items():
                        decisions = apply_threshold(scores, op["threshold"])
                        result["operating"][far] = dict(
                            threshold=op["threshold"],
                            far=float(decisions[labels == 0].mean()) if (labels == 0).any() else None,
                            tar=float(decisions[labels == 1].mean()) if (labels == 1).any() else None)
                    report[system] = result
                return report

            report = dict(fingerprint=manifest["fingerprint"], trials=len(records),
                          overall=overall, probe_identities=len({r["probe"] for r in records}),
                          by_cell={c: metrics([r for r in records if r["cell"] == c])
                                   for c in sorted({r["cell"] for r in records})})
            for kind in ("hard", "random"):
                subset = [r for r in records if r["kind"] in ("genuine", kind)]
                report[kind] = metrics(subset)
            if manifest["protocol"] == "ito" and model is not None and full:
                report["k1"] = k1(records, ci)
                if swap_per_cell:
                    report.update(_controls(cache, model, manifest, ci=ci, swap_per_cell=swap_per_cell,
                                            duplicate_margin=duplicate_margin))
            reports[manifest["protocol"]] = report
        return reports
    finally:
        if model is not None:
            model.train(was_training)
