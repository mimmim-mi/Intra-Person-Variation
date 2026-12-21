"""So sánh các thành phần năng lượng của ITO-Net (khoảng cách, ridge thô, ridge chuẩn hóa, pooling) trên một manifest theo dõi.

Hướng KHẢO SÁT, không thuộc pipeline Model 2 cuối cùng (V2).
"""

import json

import numpy as np
import torch

from diagnose_ito_population import ROOT, _groups, load_model, population, take
from model2.train.config import authorized_data
from model2.train.validation import _metrics


@torch.inference_mode()
def main():
    torch.set_num_threads(6)
    source = authorized_data("data/ito/embeddings.npz", "data/ito/training_manifest.json")
    manifest = next(m for m in source.light_validation if m["protocol"] == "model1")
    rows, inverse = take(source.cache, source.split["validation"])
    model = load_model(5000)
    prepared = population(model, source.cache.embeddings[rows])
    stats = model.evidence_ema.snapshot()
    y, results = [], {}
    for trials in _groups(manifest["trials"]).values():
        for start in range(0, len(trials), 128):
            batch = trials[start:start+128]
            a, b = (torch.from_numpy(inverse[np.asarray([row[key] for row in batch])])
                    for key in ("a", "b"))
            output = model.population_head(prepared, a, b, torch.ones_like(a, dtype=torch.bool),
                                           torch.ones_like(b, dtype=torch.bool), stats)
            sq = output.a_to_b.relation.square().sum(-1)
            raw = .5 * (output.a_to_b.cost + output.b_to_a.cost.mT)
            values = dict(negative_nearest_distance=-sq.amin((-2,-1)).sqrt(),
                          negative_mean_squared_distance=-sq.mean((-2,-1)),
                          negative_mean_raw_ridge=-raw.mean((-2,-1)),
                          negative_mean_normalized_ridge=-output.pair_cost.mean((-2,-1)),
                          negative_energy=-output.energy, population_score=output.score)
            y.extend(row["label"] for row in batch)
            for key, value in values.items():
                results.setdefault(key, []).extend(value.tolist())
    result = {k: _metrics(y, v) for k, v in results.items()}
    (ROOT / "energy_components.json").write_text(
        json.dumps(dict(validation_manifest=manifest["fingerprint"], metrics=result), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
