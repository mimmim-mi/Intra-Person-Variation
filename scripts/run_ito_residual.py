"""Pilot ITO-Residual trên dữ liệu thật (train + validation đã cấp quyền) - báo cáo mục 3.4.2, 4.8.2.

Hướng KHẢO SÁT, không thuộc pipeline Model 2 cuối cùng (V2).

Các gate đăng ký trước:
  R01: phép chiếu không được làm AUC giảm quá ngưỡng cho phép.
  R02: sau huấn luyện population, lỗi tái tạo genuine phải giảm và thấp hơn
       impostor (gate này THẤT BẠI trong thực nghiệm).
  R03: huấn luyện personal (chỉ chạy dạng khám phá nếu R02 thất bại).
File này cũng cung cấp publish(), batches(), collect() cho các script khác.
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score

from diagnose_ito_population import representation
from model2.data.sampler import EpisodeSampler
from model2.eval.hypotheses import _groups
from model2.eval.protocols import build_protocol, validate_protocol
from model2.eval.swap import _batch
from model2.models import ridge
from model2.models.population import dictionary_regularizer
from model2.models.residual import ITOResidual, variation_loss
from model2.train.checkpoint import CheckpointStore, fingerprint, read_checkpoint, restore_rng, rng_state
from model2.train.config import authorized_data, load_config
from model2.train.monitoring import RidgeMonitor


def publish(path, value):
    """Ghi JSON nguyên tử: ghi file tạm rồi đổi tên, tránh file hỏng khi bị ngắt giữa chừng."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def batches(cache, manifest, size=128):
    """Duyệt manifest theo lô cùng kích thước (n_A, n_B), trả về tensor đầu vào cho mô hình."""
    for cell, trials in _groups(manifest["trials"]).items():
        for start in range(0, len(trials), size):
            rows = trials[start:start+size]
            galleries, probes = ([row[key] for row in rows] for key in ("a", "b"))
            args, _ = _batch(cache, galleries, probes)
            yield cell, rows, args


@torch.no_grad()
def geometry(model, cache, manifest, identities):
    """Gate R02: chi phí tái tạo trung bình của genuine và impostor, độ điều kiện của dictionary."""
    values, labels = [], []
    for _, rows, args in batches(cache, manifest):
        out = model(*args, mode="population").population
        values.extend((out.pair_cost.sum((-2, -1)) / out.mask.sum((-2, -1))).tolist())
        labels.extend(row["label"] for row in rows)
    y, v = np.asarray(labels), np.asarray(values)
    pool = np.flatnonzero(np.isin(cache.identity_ids, identities))
    sample = np.random.default_rng(42).choice(pool, 256, replace=False)
    state = model.population.adapter(torch.from_numpy(cache.embeddings[sample]))
    g = model.population.dictionary(state)
    return dict(genuine=float(v[y == 1].mean()), impostor=float(v[y == 0].mean()),
                dictionary=float(dictionary_regularizer(g)), condition=float(torch.linalg.cond(g).max()))


@torch.no_grad()
def representation_report(model, cache, manifest):
    """Gate R01: AUC của cosine trên embedding gốc và sau phép chiếu."""
    ids = manifest["identities"]
    subset = np.flatnonzero(np.isin(cache.identity_ids, ids))
    x = cache.embeddings[subset]
    projected = model.population.adapter(torch.from_numpy(x))
    y, direct, smaller = [], [], []
    for _, rows, (embeddings, a, b, _, _) in batches(cache, manifest):
        z = model.population.adapter(embeddings)
        direct.extend(F.cosine_similarity(embeddings[a].mean(1), embeddings[b].mean(1)).tolist())
        smaller.extend(F.cosine_similarity(z[a].mean(1), z[b].mean(1)).tolist())
        y.extend(row["label"] for row in rows)
    return dict(raw=representation(x, cache.identity_ids[subset]),
                projection=representation(projected.numpy(), cache.identity_ids[subset]),
                raw_auc=roc_auc_score(y, direct), projection_auc=roc_auc_score(y, smaller))


@torch.no_grad()
def collect(model, cache, manifest, full):
    """Chạy mô hình trên manifest và trả về bản ghi từng trial (B0, correction, evidence, ...)."""
    records = []
    for (na, nb), rows, args in batches(cache, manifest):
        out = model(*args, mode="full" if full else "population")
        pop = out.population
        for i, row in enumerate(rows):
            evidence = sorted((float(pop.evidence_a.effective_images[i]), float(pop.evidence_b.effective_images[i])))
            records.append(dict(cell=f"{na}x{nb}", primary=na in (3, 5) and nb in (2, 3),
                                probe=str(cache.identity_ids[row["b"][0]]), label=row["label"], kind=row["kind"],
                                trial=fingerprint(row), b0=float(out.static[i]), correction=float(out.gain[i].tanh()),
                                population=float(-pop.energy[i]), evidence=[min(na, nb), max(na, nb), *evidence],
                                within=float(out.within_gain[i]), cross=float(out.cross_gain[i]),
                                dnn=float(out.nearest_distance[i])))
    return records


def fit_controls(model, records):
    """Fit hệ số hiệu chỉnh affine cho B0 và các bộ điều khiển trên trial train (LBFGS, BCE)."""
    static = torch.tensor([r["b0"] for r in records])
    labels = torch.tensor([r["label"] for r in records], dtype=torch.float32)
    affine = torch.nn.Parameter(torch.tensor([10., -5.]))
    opt = torch.optim.LBFGS([affine], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(F.softplus(affine[0])*static + affine[1], labels)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        model.calibration_scale.copy_(F.softplus(affine[0]))
        model.calibration_bias.copy_(affine[1])
    controls = {}
    for key in ("population", "evidence"):
        x = feature_tensor(records, key)
        mean, scale = x.mean(0), x.std(0).clamp_min(1e-5)
        x = (x - mean) / scale
        weights = torch.nn.Parameter(torch.zeros(x.shape[1]+1))
        fit = torch.optim.LBFGS([weights], max_iter=100, line_search_fn="strong_wolfe")

        def residual_closure():
            fit.zero_grad()
            correction = (x @ weights[:-1] + weights[-1]).tanh()
            loss = F.binary_cross_entropy_with_logits(model.calibrate(static + model.alpha * correction), labels)
            loss.backward()
            return loss

        fit.step(residual_closure)
        controls[key] = [mean.tolist(), scale.tolist(), weights.detach().tolist()]
    return controls


def feature_tensor(records, key):
    """Lấy một trường của bản ghi trial thành tensor [T, k]."""
    return torch.tensor([r[key] for r in records]).reshape(len(records), -1)


def train_stage(model, data, cfg, stage, store, keys, root, state=None, controls=None):
    """Huấn luyện một giai đoạn (population hoặc personal) bằng AdamW, lưu checkpoint theo mốc."""
    sampler = EpisodeSampler(data.cache, data.split["train"], seed=cfg["seed"], **cfg["sampler"])
    _, identities = np.unique(data.cache.identity_ids, return_inverse=True)
    model.set_stage(stage)
    params = [p for p in model.parameters() if p.requires_grad]
    settings = cfg[stage]
    optimizer = torch.optim.AdamW(params, lr=settings["lr"])
    start, history = 0, []
    if state is not None and state["stage"] == stage:
        start, history = state["step"], state["history"]
        optimizer.load_state_dict(state["optimizer"])
        sampler.load_state_dict(state["sampler"])
        restore_rng(state["rng"])
    model.train()
    log_path = root / f"{stage}.json"
    begun = monotonic()
    milestones = set(settings.get("milestones", [])) | {settings["steps"]}
    for step in range(start + 1, settings["steps"] + 1):
        batch = next(sampler)
        rows = batch.sample_indices
        x = torch.from_numpy(data.cache.embeddings[rows])
        a, b, am, bm, labels = (torch.from_numpy(getattr(batch, name)) for name in
                               ("a_indices", "b_indices", "a_mask", "b_mask", "labels"))
        ids = torch.from_numpy(identities[rows])
        duplicates = torch.from_numpy(data.cache.duplicate_groups[rows])
        optimizer.zero_grad(set_to_none=True)
        monitor = RidgeMonitor(False)
        token = ridge.factor_observer.set(monitor.factor)
        try:
            output = model(x, a, b, am, bm, mode="population" if stage == "population" else "full")
            if stage == "population":
                loss, parts = variation_loss(output, labels, margin=settings["margin"])
            else:
                losses = model.loss_personal(output, labels, ids, duplicates)
                loss = losses.total
                parts = {key: getattr(losses, key) for key in ("verification", "discrimination", "consistency")}
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{stage} nonfinite loss at step {step}")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 5, error_if_nonfinite=True)
            optimizer.step()
        finally:
            ridge.factor_observer.reset(token)
        with torch.no_grad():
            if stage == "population":
                pop = output.population
                sr = pop.cache.sources.state
                i, j = torch.triu_indices(len(ids), len(ids), 1)
                equal = ids[i] == ids[j]
                same = (sr[i[equal]] - sr[j[equal]]).square().sum(-1)
                different = pop.pair_cost[pop.mask & (labels[:, None, None] == 0)]
                model.evidence_ema.update(split="train", training_authorized=True, same_squared=same,
                                          different_population=different.clamp_min(0), relation_squared=same)
            else:
                model.distance_bins.update(output.nearest_distance, labels, output.personal_eligible,
                                           split="train", training_authorized=True)
        history.append(dict(step=step, loss=float(loss.detach()), grad_norm=float(norm),
                            jitter=monitor.jitter, factors=monitor.total, **{k: float(v.detach()) for k, v in parts.items()}))
        if step % 100 == 0 or step in milestones:
            publish(log_path, history)
            name = f"{stage}-{step:05d}" if step in milestones else f"recovery-{stage}"
            store.save(name, dict(keys=keys, stage=stage, step=step, model=model.state_dict(),
                                  optimizer=optimizer.state_dict(), history=history, controls=controls,
                                  sampler=sampler.state_dict(), rng=rng_state()))
            print(f"{stage} {step}/{settings['steps']} loss={history[-1]['loss']:.6f} elapsed={monotonic()-begun:.1f}s",
                  flush=True)
    return history


def main():
    """Chạy R01 -> population + R02 -> hiệu chỉnh -> personal -> báo cáo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ito_residual.yaml"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--diagnostic-after-failed-r02", action="store_true",
                        help="Run the requested exploratory R03 without declaring the R02 gate passed")
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    data = authorized_data("data/ito/embeddings.npz", "data/ito/training_manifest.json")
    for manifest in (*data.validation, *data.light_validation):
        validate_protocol(data.cache, manifest, data.split["validation"], split="validation")
    keys = dict(config=fingerprint(cfg), dataset=data.cache.fingerprint(), split=fingerprint(data.split),
                validation=fingerprint(data.validation), monitoring=fingerprint(data.light_validation))
    fixed = {m["protocol"]: m for m in data.validation}
    light = {m["protocol"]: m for m in data.light_validation}
    monitor = next(m for m in light.values() if m["protocol"] != "ito")
    root = Path(cfg["output"])
    state = read_checkpoint(args.resume) if args.resume else None
    if state is not None and state["keys"] != keys:
        raise ValueError("ITO-Residual resume fingerprints differ")
    store = CheckpointStore(root / "checkpoints", run_id=state["run_id"] if state else None)
    model = ITOResidual(seed=cfg["seed"], alpha=cfg["alpha"])
    if state:
        model.load_state_dict(state["model"])
    else:
        raw = representation_report(model, data.cache, next(m for m in fixed.values() if m["protocol"] != "ito"))
        raw["auc_loss"] = raw["raw_auc"] - raw["projection_auc"]
        raw["pass"] = raw["auc_loss"] <= cfg["representation_max_auc_loss"]
        publish(root / "r01.json", raw)
        print("R01 AUC raw and projection", raw["raw_auc"], raw["projection_auc"], flush=True)
        if not raw["pass"]:
            return
        publish(root / "r02_initial.json", geometry(model, data.cache, monitor, data.split["validation"]))
    if state is None or state["stage"] == "population":
        history = train_stage(model, data, cfg, "population", store, keys, root, state)
        previous = json.loads((root / "r02_initial.json").read_text())
        after = geometry(model.eval(), data.cache, monitor, data.split["validation"])
        settings = cfg["population"]
        jitter = sum(r["jitter"] for r in history) / max(1, sum(r["factors"] for r in history))
        checks = dict(genuine_reduced=after["genuine"] < previous["genuine"],
                      genuine_below_impostor=after["genuine"] < after["impostor"],
                      dictionary=after["dictionary"] <= settings["max_dictionary_regularizer"],
                      condition=after["condition"] <= settings["max_dictionary_condition"],
                      jitter=jitter <= settings["max_jitter_fraction"])
        passed = all(checks.values())
        publish(root / "r02.json", dict(initial=previous, final=after, jitter=jitter, checks=checks, passed=passed))
        print("R02 geometry gate", checks, after, flush=True)
        if not passed and not args.diagnostic_after_failed_r02:
            from report_ito_residual import report
            report(root, data)
            return
        if not passed:
            publish(root / "r03_scope.json", dict(status="EXPLORATORY_AFTER_R02_FAILURE"))
        train_manifest = build_protocol(data.cache, data.split["train"], split="validation", protocol="ito",
                                        genuine_per_cell=100, impostors_per_genuine=10, seed=4242)
        controls = fit_controls(model, collect(model, data.cache, train_manifest, full=False))
        publish(root / "calibration.json", dict(scale=float(model.calibration_scale), bias=float(model.calibration_bias),
                                                controls=controls))
    else:
        controls = state["controls"]
    train_stage(model, data, cfg, "personal", store, keys, root, state, controls)
    from report_ito_residual import report
    report(root, data, model.eval(), cfg, controls, step=cfg["personal"]["steps"])


if __name__ == "__main__":
    main()
