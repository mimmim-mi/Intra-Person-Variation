"""Đo ảnh hưởng cục bộ của một bước giảm BCE trên train lên khoảng cách cosine genuine - impostor trên validation (ITO-Net).

Hướng KHẢO SÁT, không thuộc pipeline Model 2 cuối cùng (V2).
"""

import json

import numpy as np
import torch
from torch.nn import functional as F

from diagnose_ito_population import ROOT, STEPS, load_model
from model2.data.sampler import EpisodeSampler
from model2.train.config import authorized_data


def main():
    torch.set_num_threads(6)
    data = authorized_data("data/ito/embeddings.npz", "data/ito/training_manifest.json")
    batch = next(EpisodeSampler(data.cache, data.split["train"], seed=42))
    x = torch.from_numpy(data.cache.embeddings[batch.sample_indices])
    a, b, am, bm, labels = (torch.from_numpy(getattr(batch, name)) for name in
                            ("a_indices", "b_indices", "a_mask", "b_mask", "labels"))
    manifest = next(m for m in data.light_validation if m["protocol"] == "model1")
    rng = np.random.default_rng(42)
    trials = manifest["trials"]
    selection = []
    for label in (0, 1):
        subset = [row for row in trials if row["label"] == label]
        selection.extend(subset[i] for i in rng.permutation(len(subset))[:200])
    unique = np.unique([q for row in selection for key in ("a", "b") for q in row[key]])
    xv = F.normalize(torch.from_numpy(data.cache.embeddings[unique]))
    va, vb = (torch.from_numpy(np.searchsorted(unique, [row[key] for row in selection])) for key in ("a", "b"))
    yv = torch.tensor([row["label"] for row in selection], dtype=torch.bool)
    result = {}
    for step in STEPS:
        model = load_model(step)
        params = list(model.population.adapter.parameters())
        logits = model(x, a, b, am, bm, mode="population").score0
        g = torch.autograd.grad(F.binary_cross_entropy_with_logits(logits, labels), params)
        state = model.population.adapter(xv)
        scores = F.cosine_similarity(state[va].mean(1), state[vb].mean(1))
        margin = scores[yv].mean() - scores[~yv].mean()
        d = torch.autograd.grad(margin, params)
        descent = -sum((a*b).sum() for a,b in zip(g,d))
        result[str(step)] = dict(mean_genuine_minus_impostor=float(margin.detach()),
                                 margin_change_per_unit_train_bce_lr=float(descent.detach()),
                                 validation_manifest=manifest["fingerprint"], genuine=int(yv.sum()),
                                 impostor=int((~yv).sum()))
    (ROOT / "bce_direction.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
