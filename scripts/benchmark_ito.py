"""Đo tốc độ các bước huấn luyện ITO-Net trên CPU với dữ liệu giả lập trong bộ nhớ.

Hướng KHẢO SÁT (đo hiệu năng phần mềm), không dùng dữ liệu thật.
So sánh 4/6/8/10/16 luồng, ghi JSON/CSV.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model2.models import ridge, model as model_module
from model2.eval.protocols import b0_centroid_cosine
from model2.train.checkpoint import read_checkpoint
from model2.train.config import fixture_data, load_config
from model2.train.monitoring import working_set_mib
from model2.train.trainer import Trainer

PHASES = ("1", "2a", "2b")
THREADS = (4, 6, 8, 10, 16)


def timed(obj, name, counters, key):
    """Bọc một phương thức để cộng dồn thời gian chạy vào bộ đếm."""
    original = getattr(obj, name)

    @wraps(original)
    def measured(*args, **kwargs):
        start = perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            counters[key] += perf_counter() - start
    return patch.object(obj, name, measured)


def run_steps(trainer, count):
    """Chạy count bước huấn luyện và trả về thời gian từng bước."""
    times = []
    for _ in range(count):
        start = perf_counter()
        record, rollback = trainer._step()
        times.append(perf_counter() - start)
        if rollback or not record["finite"]:
            raise RuntimeError(f"Fixture step became unstable: {record}")
    return times


def benchmark_b0(cfg, output):
    """Đo thời gian tính điểm B0 trên manifest giả lập."""
    data = fixture_data(cfg)
    grouped = defaultdict(list)
    for manifest in data.validation:
        for trial in manifest["trials"]:
            grouped[len(trial["a"]), len(trial["b"])].append(trial)
    indices = [(np.array([r["a"] for r in rows]), np.array([r["b"] for r in rows]))
               for rows in grouped.values()]

    def score():
        for a, b in indices:
            b0_centroid_cosine(data.cache.embeddings[a], data.cache.embeddings[b])

    times = []
    for iteration in range(35):
        start = perf_counter()
        score()
        if iteration >= 5:
            times.append((perf_counter() - start) * 1e3)
    result = dict(trials=sum(len(a) for a, _ in indices), iterations=len(times),
                  median_ms=statistics.median(times), mean_ms=statistics.mean(times))
    (output / "b0_fixture.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def profile(trainer, checkpoint, count):
    """Đo thời gian từng thành phần (lấy mẫu, forward, backward, ...) từ một checkpoint."""
    trainer._restore(read_checkpoint(checkpoint))
    run_steps(trainer, 3)
    names = ("data_sampling", "forward", "backward", "optimizer", "ridge", "dictionary",
             "memory", "personal_operator", "triplet_construction", "ema_update")
    counters = dict.fromkeys(names, 0.)
    with ExitStack() as stack:
        bindings = [
            (type(trainer.sampler), "__next__", "data_sampling"), (trainer.model, "forward", "forward"),
            (torch.Tensor, "backward", "backward"), (trainer, "_update_statistics", "ema_update"),
            (model_module, "consistency_triplets", "triplet_construction"),
            (trainer.model.population.dictionary, "forward", "dictionary"),
            (trainer.model.memory, "forward", "memory"),
            (trainer.model.personal_operator, "forward", "personal_operator"),
        ]
        bindings.extend((ridge, method, "ridge") for method in (
            "dictionary_gram", "dictionary_rhs_many", "factor_spd", "ridge_cost", "coefficients"
        ))
        bindings.extend((optimizer, "step", "optimizer") for optimizer in trainer.optimizers.values())
        for obj, name, key in bindings:
            stack.enter_context(timed(obj, name, counters, key))
        run_steps(trainer, count)
    return {f"{key}_ms": value * 1000 / count for key, value in counters.items()}


def worker(args):
    """Tiến trình con: đo một tổ hợp (pha, số luồng, số bước)."""
    cfg = load_config(args.config)
    phase, threads, count, stage = args.worker
    threads, count = int(threads), int(count)
    root = args.output
    checkpoint = root / f"initial-{phase}.pt"
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        trainer = Trainer(cfg, fixture_data(cfg), Path(scratch) / "run")
        trainer._restore(read_checkpoint(checkpoint))
        torch.set_num_threads(threads)
        def legacy(dictionary, relations):
            return ridge.dictionary_rhs(dictionary.unsqueeze(-3), relations)
        if stage == "legacy":
            with patch.object(ridge, "dictionary_rhs_many", legacy):
                run_steps(trainer, args.warmup)
                samples = run_steps(trainer, count)
        else:
            run_steps(trainer, args.warmup)
            samples = run_steps(trainer, count)
        peak = working_set_mib(peak=True)
        q = max(1, count // 4)
        row = dict(stage=stage, phase=phase, threads=threads, iterations=count,
                   mean_ms=statistics.mean(samples) * 1e3, median_ms=statistics.median(samples) * 1e3,
                   p95_ms=float(np.quantile(samples, .95)) * 1e3, iterations_per_second=count / sum(samples),
                   peak_ram_mib=peak, first_quartile_ms=statistics.mean(samples[:q]) * 1e3,
                   last_quartile_ms=statistics.mean(samples[-q:]) * 1e3)
        if stage == "confirm":
            row.update(profile(trainer, checkpoint, args.profile_steps))
            start = perf_counter()
            trainer.validator.run(trainer.model, full=phase != "1")
            row["validation_ms"] = (perf_counter() - start) * 1e3
            row["validation_trials"] = sum(len(m["trials"]) for m in trainer.validator.manifests)
            start = perf_counter()
            path = trainer.save("timed")
            row["checkpoint_save_ms"] = (perf_counter() - start) * 1e3
            start = perf_counter()
            trainer._restore(read_checkpoint(path))
            row["checkpoint_load_ms"] = (perf_counter() - start) * 1e3
        print(json.dumps(row, allow_nan=False))


def main():
    """Điểm vào dòng lệnh của benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/benchmark.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results/benchmark")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--preliminary", type=int, default=30)
    parser.add_argument("--confirm", type=int, default=300)
    parser.add_argument("--profile-steps", type=int, default=8)
    parser.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if (cfg["profile"] != "smoke" or cfg["sampler"] != {"identities_per_batch": 32, "images_per_identity": 8}
            or min(args.preliminary, args.confirm, args.profile_steps, args.warmup) < 1):
        parser.error("Use an internal 32 × 8 fixture and positive step counts")
    if args.worker:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / "cpu.json"
    if output.exists():
        parser.error("Choose a new output directory to preserve existing measurements")
    cpu = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    report = dict(environment=dict(cpu=cpu, logical_threads=os.cpu_count(), platform=platform.platform(),
                                  python=platform.python_version(), torch=torch.__version__),
                  fixture=dict(identities=32, images_per_identity=8, episodes=64, a_max=5, b_max=3,
                               warmup=args.warmup, seed=cfg["seed"]), runs=[])
    with tempfile.TemporaryDirectory(dir=args.output) as scratch:
        work = Path(scratch)
        trainer = Trainer(cfg, fixture_data(cfg), work / "setup")
        for phase in PHASES:
            trainer._phase(phase)
            if phase != "1":
                run_steps(trainer, 3)
            staging = trainer.save(f"staging-{phase}").read_bytes()
            report.setdefault("initial_checkpoint_sha256", {})[phase] = hashlib.sha256(staging).hexdigest()
            report["dataset_fingerprint"] = trainer.keys["dataset"]
            (work / f"initial-{phase}.pt").write_bytes(staging)
        del trainer

        def measure(phase, threads, count, stage):
            command = [sys.executable, str(Path(__file__).resolve()), "--config", str(args.config.resolve()),
                       "--output", str(work), "--warmup", str(args.warmup), "--profile-steps",
                       str(args.profile_steps), "--worker", phase, str(threads), str(count), stage]
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            row = json.loads(result.stdout)
            report["runs"].append(row)
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            columns = list(dict.fromkeys(k for entry in report["runs"] for k in entry))
            with (args.output / "cpu.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(report["runs"])
            print(f"{stage:11} phase {phase:2}  {threads:2} threads  {row['mean_ms']:.1f} ms", flush=True)
            return row

        for phase in PHASES:
            preliminary = [measure(phase, t, args.preliminary, "preliminary") for t in THREADS]
            for row in sorted(preliminary, key=lambda value: value["mean_ms"])[:2]:
                measure(phase, row["threads"], args.confirm, "confirm")
        for phase in PHASES:
            measure(phase, 4, args.preliminary, "legacy")
    benchmark_b0(cfg, args.output)


if __name__ == "__main__":
    main()
