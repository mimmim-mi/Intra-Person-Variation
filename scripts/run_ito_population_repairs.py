"""Chẩn đoán một yếu tố cho nhánh Population của ITO-Net: R2 đóng băng State Adapter,
R3 tăng trọng số regularizer phương sai từ 1 lên 10; so với checkpoint 500 bước gốc.

Hướng KHẢO SÁT, không thuộc pipeline Model 2 cuối cùng (V2).
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from diagnose_ito_population import (
    ROOT, population, score_trials, take, torch, write,
)
from model2.train.config import authorized_data
from model2.train.trainer import Trainer
from model2.train.validation import _metrics
from run_ito_urgent import config


class DiagnosticTrainer(Trainer):
    def __init__(self, *args, variant, **kwargs):
        self.variant = variant
        super().__init__(*args, **kwargs)

    def _phase(self, phase):
        super()._phase(phase)
        if self.variant == "R2":
            self.model.population.adapter.requires_grad_(False)
        elif self.variant == "R3":
            self.model.population_loss_config = replace(self.model.population_loss_config, variance=10.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("R2", "R3"))
    variant = parser.parse_args().variant
    if not (ROOT / "metrics.json").is_file():
        raise ValueError("Complete the frozen-checkpoint diagnosis before retraining")
    data = authorized_data("data/ito/embeddings.npz", "data/ito/training_manifest.json")
    cfg = config()
    cfg["diagnostic_variant"] = variant
    start = perf_counter()
    trainer = DiagnosticTrainer(cfg, data, ROOT / variant, variant=variant)
    initial = [p.detach().clone() for p in trainer.model.population.adapter.parameters()]
    status = trainer.run(max_steps=500, stop_after="1")
    trainer.save("milestone-00500")
    trainer.model.eval()
    with torch.inference_mode():
        rows, inverse = take(data.cache, data.split["validation"])
        inputs = data.cache.embeddings[rows]
        cached = population(trainer.model, inputs)
        results = {}
        for manifest in data.light_validation:
            y, scores = score_trials(trainer.model, manifest, inverse,
                                     {"b0": inputs, "state_cosine": cached.sources.state.numpy()}, cached)
            results[manifest["protocol"]] = {name: _metrics(y, scores[name])
                                               for name in ("b0", "state_cosine", "D6", "D7")}
    state_changed = any(not torch.equal(x, p) for x, p in zip(initial, trainer.model.population.adapter.parameters()))
    result = dict(variant=variant, only_change="Freeze State Adapter parameters at initialization" if variant == "R2"
                  else "Variance regularizer component weight 1 -> 10", seed=42, steps=trainer.phase_step,
                  status=status, seconds=perf_counter()-start, validation=results,
                  collapse=trainer.history[-1].get("collapse"), adapter_changed=state_changed,
                  manifests=[m["fingerprint"] for m in data.light_validation])
    write(f"{variant}.json", result)
    print(json.dumps(dict(variant=variant, auc=results["ito"]["D7"]["roc_auc"],
                          collapse=result["collapse"], seconds=result["seconds"])), flush=True)


if __name__ == "__main__":
    main()
