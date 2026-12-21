"""Chạy liên tục hai pha pilot ITO-Net đã được cấp quyền, sau khi gate S3 đạt.

Hướng KHẢO SÁT, không thuộc pipeline Model 2 cuối cùng (V2).
"""

import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model2.eval.hypotheses import research_validation
from model2.train.config import authorized_data, load_config
from model2.train.trainer import Trainer

ROOT = Path("results/pilot")
MILESTONES = (500, 1000, 3000, 5000)


def write(path, value):
    """Ghi JSON."""
    path.write_text(json.dumps(value, allow_nan=False, indent=2), encoding="utf-8")


def config():
    """Cấu hình pilot với chu kỳ đánh giá 5.000 bước."""
    cfg = load_config("configs/pilot.yaml")
    cfg.pop("pilot_budgets", None)
    cfg["evaluation_interval"] = 5000
    cfg["validation"]["light_interval"] = 5000
    cfg["checkpoint_interval"] = 500
    for phase in cfg["phases"].values():
        phase["iterations"] = 5000
        for group in ("a", "b"):
            if group in phase:
                phase[group]["warmup"] = 250
    return cfg


def advance(trainer, target):
    """Huấn luyện tới bước đích của pha hiện tại; dừng nếu trạng thái bất thường."""
    while trainer.phase_step < target and trainer.status == "RUNNING":
        status = trainer.run(max_steps=target - trainer.phase_step, stop_after=trainer.phase)
        if status not in ("PAUSED", "COMPLETE"):
            raise RuntimeError(f"Phase {trainer.phase}: {status}")
    if trainer.phase_step != target:
        raise RuntimeError(f"Phase {trainer.phase} stopped at {trainer.phase_step}, expected {target}")


def milestones(trainer, summary):
    """Lưu checkpoint và đánh giá tại các mốc bước của pha."""
    phase = trainer.phase
    out = trainer.store.directory
    for target in MILESTONES:
        started = perf_counter()
        advance(trainer, target)
        trainer.save(f"milestone-{target:05d}")
        if target < 5000:
            validation = trainer.light_validator.run(trainer.model, full=phase != "1")
            scope = "monitoring"
        else:
            validation = trainer.history[-1]["validation"]
            scope = "full"
        write(out / f"validation-{target:05d}.json", validation)
        last = trainer.history[-1]
        summary["milestones"].append(dict(phase=phase, step=target, scope=scope,
                                           seconds=perf_counter() - started,
                                           collapse=last.get("collapse")))
        write(ROOT / "pilot_status.json", summary)
        print(f"phase={phase} milestone={target} validation={scope}", flush=True)
    return validation, trainer.history[-1].get("collapse") or {}


def main():
    """Kiểm tra S3 đạt, rồi chạy pha 1 và pha 2."""
    s3 = json.loads((ROOT / "s3/s3.json").read_text(encoding="utf-8"))
    if s3["status"] != "PASS":
        raise RuntimeError("S3 did not pass")
    data = authorized_data("data/ito/embeddings.npz", "data/ito/training_manifest.json")
    cfg = config()
    summary = dict(status="RUNNING", milestones=[], phases={}, fixture=False)
    write(ROOT / "pilot_status.json", summary)
    a = Trainer(cfg, data, ROOT / "phase1")
    start = perf_counter()
    validation, collapse = milestones(a, summary)
    auc = validation["ito"]["overall"]["population"]["roc_auc"]
    checks = dict(rank=collapse.get("effective_rank", 0) >= 64,
                  mean_std=collapse.get("mean_std", 0) >= .9,
                  dictionary=collapse.get("dictionary", np.inf) <= .05,
                  ratio=collapse.get("within_between_ratio", 0) >= .1,
                  auc=auc >= .90)
    summary["phases"]["1"] = dict(seconds=perf_counter()-start, diagnostic_checks=checks, auc=auc)
    if not all(checks.values()):
        summary["status"] = "PHASE_1_DIAGNOSTIC_GATE_NOT_MET"
        write(ROOT / "pilot_status.json", summary)
        return
    summary["status"] = "PHASE_2A_S4"
    write(ROOT / "pilot_status.json", summary)
    b = Trainer(cfg, data, ROOT / "phase2a", phase="2a", initialize=ROOT / "phase1/end-1.pt")
    start = perf_counter()
    advance(b, 300)
    records = [row for row in b.history if "phase_step" in row]
    finite = len(records) == 300 and all(row["finite"] for row in records)
    loss = [row["loss"] for row in records if row["finite"]]
    decrease = len(loss) == 300 and np.mean(loss[-50:]) < np.mean(loss[:50])
    residual_gradient = max((row.get("personal_operator_grad", 0.) for row in records), default=0.)
    s4 = dict(finite=finite, loss_decreased=bool(decrease), personal_operator_grad_max=residual_gradient,
              first50_loss=float(np.mean(loss[:50])) if loss else None,
              last50_loss=float(np.mean(loss[-50:])) if loss else None,
              seconds=perf_counter()-start)
    write(ROOT / "phase2a/s4.json", s4)
    if not (finite and decrease and residual_gradient > 0):
        summary["status"] = "S4_DIAGNOSTIC_GATE_NOT_MET"
        write(ROOT / "pilot_status.json", summary)
        return
    milestones(b, summary)
    summary["phases"]["2a"] = dict(seconds=perf_counter()-start, s4=s4)
    summary["status"] = "RESEARCH_VALIDATION"
    write(ROOT / "pilot_status.json", summary)
    start = perf_counter()
    report = research_validation(data.cache, data.validation, data.split["validation"],
                                 model=b.model, full=True)
    write(ROOT / "research_validation.json", report)
    rows = []
    for protocol, result in report.items():
        for group, systems in {"overall": result["overall"]["systems"], "hard": result["hard"],
                               "random": result["random"], **result["by_cell"]}.items():
            for name, values in systems.items():
                op = values["operating"].get("0.001", {})
                rows.append(dict(protocol=protocol, group=group, system=name, auc=values.get("roc_auc"),
                                 eer=values.get("eer"), tar=op.get("tar"), far=op.get("far")))
    with (ROOT / "comparison.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary["research_validation_seconds"] = perf_counter()-start
    summary["status"] = "COMPLETE"
    write(ROOT / "pilot_status.json", summary)


if __name__ == "__main__":
    main()
