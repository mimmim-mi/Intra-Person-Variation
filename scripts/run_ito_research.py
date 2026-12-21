"""Chạy B0 hoặc so sánh các checkpoint ITO-Net đã lưu trên manifest validation đã cấp quyền.

Hướng KHẢO SÁT, không thuộc pipeline Model 2 cuối cùng (V2).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model2.eval.hypotheses import research_validation
from model2.models.model import ITONet
from model2.train.checkpoint import fingerprint, read_checkpoint
from model2.train.config import authorized_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--swap-per-cell", type=int, default=100)
    args = parser.parse_args()
    data = authorized_data(args.cache, args.manifest)
    torch.set_num_threads(args.threads)
    expected = dict(dataset=data.cache.fingerprint(), split=fingerprint(data.split),
                    validation=fingerprint([[m["fingerprint"] for m in group]
                                            for group in (data.validation, data.light_validation)]))
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, path in enumerate(args.checkpoint or [None]):
        model, full = None, False
        if path is not None:
            state = read_checkpoint(path)
            if any(state["fingerprints"].get(key) != value for key, value in expected.items()):
                raise ValueError("Checkpoint dataset, split or validation manifest mismatch")
            model = ITONet()
            model.load_state_dict(state["model"])
            full = state["phase"] != "1"
        report = research_validation(data.cache, data.validation, data.split["validation"],
                                     model=model, full=full, swap_per_cell=args.swap_per_cell)
        (args.output / f"validation-{index}.json").write_text(
            json.dumps(dict(checkpoint=str(path) if path else None, reports=report), indent=2, allow_nan=False),
            encoding="utf-8")
        for protocol, result in report.items():
            groups = {"overall": result["overall"]["systems"], "hard": result["hard"],
                      "random": result["random"], **result["by_cell"]}
            for group, systems in groups.items():
                for name, values in systems.items():
                    op = values["operating"]
                    rows.append(dict(checkpoint=str(path) if path else "", protocol=protocol,
                                     group=group, system=name, auc=values.get("roc_auc"), eer=values.get("eer"),
                                     tar_far_1pct=op.get("0.01", {}).get("tar"),
                                     tar_far_01pct=op.get("0.001", {}).get("tar"),
                                     negatives=values["negatives"],
                                     far_01pct_supported=values.get("far_0.001_supported")))
    with (args.output / "comparison.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
