"""Gate S3 của ITO-Net: huấn luyện trên 50 danh tính train, kiểm tra mô hình fit được (AUC > 0,9) và
kiểm tra xáo nhãn trên tập giữ lại (AUC phải về khoảng 0,5).

Hướng KHẢO SÁT, không thuộc pipeline Model 2 cuối cùng (V2).
"""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model2.data.sampler import EpisodeSampler
from model2.eval.hypotheses import research_validation, _score
from model2.eval.protocols import build_protocol
from model2.train.config import authorized_data, load_config
from model2.train.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    start = perf_counter()
    data = authorized_data("data/ito/embeddings.npz", "data/ito/training_manifest.json")
    cfg = load_config("configs/pilot.yaml")
    cfg.pop("pilot_budgets", None)
    cfg["evaluation_interval"] = 500
    cfg["validation"]["light_interval"] = 500
    rng = np.random.default_rng(42)
    selected = sorted(rng.choice(sorted(data.split["train"]), 50, replace=False).tolist())
    fit = build_protocol(data.cache, selected, split="validation", protocol="ito",
                         genuine_per_cell=49, impostors_per_genuine=2, seed=421)
    trainer = Trainer(cfg, data, args.output)
    trainer.sampler = EpisodeSampler(data.cache, selected, seed=42, **cfg["sampler"])
    trainer._save_recovery()
    history = []
    for limit in (50, 100, 200, 300, 400, 500):
        previous = trainer.attempts
        status = trainer.run(max_steps=limit - previous, stop_after="1")
        if status not in ("PAUSED", "COMPLETE"):
            break
        # Training fit diagnostic on the selected IDs. Reported separately from validation.
        result = research_validation(data.cache, [fit], selected, model=trainer.model,
                                     full=False, replicates=1)
        record = trainer.history[-1]
        metrics = result["ito"]["overall"]["systems"]["p0"]
        row = dict(step=trainer.phase_step, auc=metrics["roc_auc"], eer=metrics["eer"],
                   population=record["a"]["population"], verification=record["a"]["verification"],
                   gradients=record["gradients"], collapse=record.get("collapse"))
        history.append(row)
        print(json.dumps(row), flush=True)
        if metrics["roc_auc"] > .9:
            break
    heldout = next(m for m in data.light_validation if m["protocol"] == "ito")
    trainer.model.eval()
    import torch
    with torch.inference_mode():
        held = _score(data.cache, trainer.model, heldout, 64, False)
    y = np.asarray([r["label"] for r in held])
    p0 = np.asarray([r["p0"] for r in held])
    shuffled = [roc_auc_score(rng.permutation(y), p0) for _ in range(200)]
    q = np.quantile(shuffled, [.025, .975]).tolist()
    passed = bool(history and history[-1]["auc"] > .9 and q[0] <= .5 <= q[1]
                  and status in ("PAUSED", "COMPLETE"))
    result = dict(status="PASS" if passed else "FAILED_GATE", seed=42, selected=selected,
                  fit_manifest=fit["fingerprint"], heldout_manifest=heldout["fingerprint"],
                  training_fit=history, heldout_auc=float(roc_auc_score(y, p0)),
                  shuffle_mean=float(np.mean(shuffled)), shuffle_percentiles=q,
                  shuffle_definition="Permute held-out validation trial labels after fixed inference, preserving class count",
                  seconds=perf_counter() - start)
    (args.output / "s3.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "heldout_auc", "shuffle_mean", "seconds")}), flush=True)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
