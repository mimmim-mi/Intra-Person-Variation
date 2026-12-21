"""Giao diện dòng lệnh huấn luyện ITO-Net trên CPU Windows: python -m model2.train train|smoke|validate.

Chế độ smoke tự tạo dữ liệu giả lập trong bộ nhớ. Thuộc hướng KHẢO SÁT ITO-Net (báo cáo mục 3.4.1), không thuộc Model 2 cuối cùng (V2).
"""

import argparse
import json
from pathlib import Path

from .checkpoint import read_checkpoint
from .config import authorized_data, fixture_data, load_config
from .trainer import Trainer
from .validation import Validation
from model2.models.model import ITONet


def main(argv=None):
    """Phân tích tham số dòng lệnh và chạy train, smoke hoặc validate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "smoke", "validate"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--validation-interval", type=int)
    parser.add_argument("--checkpoint-interval", type=int)
    parser.add_argument("--pilot-iterations", type=int, choices=(500, 1000, 3000, 5000))
    parser.add_argument("--fixture", action="store_true", help="Validate a smoke checkpoint on its internal fixture")
    parser.add_argument("--phase", choices=("1", "2a", "2b"))
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--resume", type=Path)
    choice.add_argument("--initialize-from", type=Path)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    phase = args.phase or cfg.pop("entry_phase", None)
    cfg.pop("entry_phase", None)
    budgets = cfg.pop("pilot_budgets", {})
    if args.pilot_iterations is not None:
        if cfg["profile"] != "pilot":
            parser.error("pilot-iterations requires a pilot config")
        budget = budgets.get(args.pilot_iterations)
        for settings in cfg["phases"].values():
            settings["iterations"] = args.pilot_iterations
        if budget is not None:
            cfg["evaluation_interval"] = budget["validation_interval"]
            cfg["validation"]["light_interval"] = budget["light_interval"]
            for settings in cfg["phases"].values():
                for block in ("a", "b"):
                    if block in settings:
                        settings[block]["warmup"] = budget["warmup"]
    for option, key in (("seed", "seed"), ("threads", "threads"),
                        ("validation_interval", "evaluation_interval"), ("checkpoint_interval", "checkpoint_interval")):
        value = getattr(args, option)
        if value is not None:
            if key != "seed" and value < 1:
                parser.error(f"{option} must be positive")
            cfg[key] = value
    if args.max_iterations is not None and args.max_iterations < 1:
        parser.error("max-iterations must be positive")
    if args.fixture and args.command != "validate":
        parser.error("--fixture is only for validating smoke checkpoints")
    if args.command == "smoke" or args.fixture:
        if cfg["profile"] != "smoke" or args.cache or args.manifest:
            parser.error("Smoke accepts only its internal fixture and smoke config")
        data = fixture_data(cfg)
    else:
        if cfg["profile"] == "smoke" or args.cache is None or args.manifest is None:
            parser.error("Real-data commands require cache, manifest and a real-data config")
        if args.validation_interval is not None and cfg["profile"] == "official":
            parser.error("The official evaluation interval belongs in the reviewed config")
        data = authorized_data(args.cache, args.manifest)
    if args.command == "validate":
        if args.resume is None:
            parser.error("validate requires --resume CHECKPOINT")
        import torch
        from .checkpoint import fingerprint

        torch.set_num_threads(cfg["threads"])
        state = read_checkpoint(args.resume)
        cache, split, manifests = data.cache, data.split, data.validation
        expected = dict(dataset=cache.fingerprint(), split=fingerprint(split), config=fingerprint(cfg),
                        validation=fingerprint([[m["fingerprint"] for m in group]
                                                for group in (manifests, data.light_validation)]))
        if state["fingerprints"] != expected:
            raise ValueError("Validation checkpoint fingerprints do not match")
        model = ITONet()
        model.load_state_dict(state["model"])
        validator = Validation(cache, manifests, split["validation"], batch_size=cfg["validation"]["batch_size"])
        report = validator.run(model, full=state["phase"] != "1")
        print(json.dumps(report, allow_nan=False))
        return 0
    directory = args.output or (args.resume.parent if args.resume else None)
    if directory is None:
        parser.error("A new run requires --output")
    trainer = Trainer(cfg, data, directory, resume=args.resume, initialize=args.initialize_from,
                      phase=phase or "1")
    status = trainer.run(max_steps=args.max_iterations, stop_after=phase or "2b")
    print(json.dumps(dict(status=status, profile=cfg["profile"], phase=trainer.phase,
                          iteration=trainer.iteration, attempts=trainer.attempts, run=str(directory))))
    return 0 if status in ("COMPLETE", "PAUSED") else 2


if __name__ == "__main__":
    raise SystemExit(main())
