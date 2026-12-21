"""Đo lỗi tái tạo R02 của ITO-Residual với cùng mẫu số epsilon cho genuine và impostor (sau khi gate R02 thất bại).

Hướng KHẢO SÁT, không thuộc pipeline Model 2 cuối cùng (V2).
"""

from pathlib import Path

import numpy as np
import torch

from run_ito_residual import batches, publish
from model2.models.residual import ITOResidual
from model2.train.checkpoint import read_checkpoint
from model2.train.config import authorized_data


@torch.inference_mode()
def diagnose(root, data):
    torch.manual_seed(42)
    initial = ITOResidual().eval()
    final = ITOResidual().eval()
    final.load_state_dict(read_checkpoint(root / "checkpoints/population-01000.pt")["model"])
    manifest = next(m for m in data.light_validation if m["protocol"] != "ito")
    report = dict(denominators=dict(initial=float(initial.evidence_ema.epsilon_squared),
                                    final=float(final.evidence_ema.epsilon_squared)),
                  monitoring_fingerprint=manifest["fingerprint"])

    def pair_costs(model):
        labels = []
        raw, normalized = [], []
        for _, rows, args in batches(data.cache, manifest):
            output = model(*args, mode="population").population
            for directed in (output.a_to_b, output.b_to_a):
                labels.extend(row["label"] for row in rows)
                raw.extend((directed.cost.sum((-2, -1)) / directed.mask.sum((-2, -1))).tolist())
                norm = directed.relation.square().sum(-1)
                cost = directed.cost / (norm + final.evidence_ema.epsilon_squared)
                normalized.extend((cost.sum((-2, -1)) / directed.mask.sum((-2, -1))).tolist())
        y = np.asarray(labels)
        return {kind: {name: float(np.asarray(values)[y == label].mean())
                       for name, values in (("raw", raw), ("fixed_epsilon", normalized))}
                for kind, label in (("genuine", 1), ("impostor", 0))}

    pool = np.flatnonzero(np.isin(data.cache.identity_ids, data.split["validation"]))
    indices = np.random.default_rng(42).choice(pool, 256, replace=False)
    x = torch.from_numpy(data.cache.embeddings[indices])
    for key, model in (("initial", initial), ("final", final)):
        report[key] = pair_costs(model)
        z = model.population(x).sources.operator
        report[key]["operator"] = dict(frobenius_p95=float(torch.linalg.matrix_norm(z).quantile(.95)),
                                       condition_p95=float(torch.linalg.cond(z).quantile(.95)),
                                       condition_max=float(torch.linalg.cond(z).max()))
    publish(root / "r02_fixed_epsilon.json", report)


if __name__ == "__main__":
    torch.set_num_threads(6)
    data = authorized_data("data/ito/embeddings.npz", "data/ito/training_manifest.json")
    diagnose(Path("results/ito_residual"), data)
