"""Tính metric trên manifest cố định và đánh giá ITO-Net trên cùng trial với B0.

_metrics() được pipeline cuối cùng dùng lại để tính AUC, EER, TAR@FAR và ngưỡng.
Lớp Validation chỉ phục vụ hướng khảo sát ITO-Net.
"""

from collections import defaultdict

import numpy as np
import torch

from common.metrics import verification_metrics
from model2.eval.protocols import apply_threshold, validation_far_threshold, validate_protocol


def _metrics(labels, scores):
    """Toàn bộ metric xác thực cho một bộ điểm.

    Trả về AUC, EER, TAR tại FAR 1% và 0,1% (từ đường ROC), và mục "operating":
    với FAR 1% và 0,1%, ngưỡng thực tế (validation_far_threshold trên chính bộ
    điểm này) cùng TAR/FAR đạt được. "operating"["0.001"] là cách tính
    "TAR tại cùng FAR" của báo cáo (mục 4.5.2).
    """
    labels, scores = np.asarray(labels), np.asarray(scores)
    result = verification_metrics(labels, scores)
    result["roc_tar"] = {str(far): result.get(f"tar_at_far_{far:g}") for far in (0.01, 0.001)}
    result["operating"] = {}
    if len(np.unique(labels)) == 2:
        for far in (0.01, 0.001):
            threshold = validation_far_threshold(scores, labels, split="validation", target_far=far)
            decisions = apply_threshold(scores, threshold)
            result["operating"][str(far)] = dict(threshold=threshold, far=float(decisions[labels == 0].mean()),
                                                   tar=float(decisions[labels == 1].mean()))
    return result


class Validation:
    """Đánh giá ITO-Net và B0 trên cùng manifest validation (hướng khảo sát)."""
    def __init__(self, cache, manifests, identities, *, batch_size=64):
        self.cache, self.manifests, self.batch_size = cache, tuple(manifests), batch_size
        if batch_size < 1 or not self.manifests or len({m["protocol"] for m in self.manifests}) != len(self.manifests):
            raise ValueError("Validation needs distinct fixed manifests and a positive batch size")
        for manifest in self.manifests:
            validate_protocol(cache, manifest, identities, split="validation")

    @torch.no_grad()
    def run(self, model, *, full=True):
        was_training = model.training
        model.eval()
        try:
            reports = {manifest["protocol"]: self._score(model, manifest, full) for manifest in self.manifests}
        finally:
            model.train(was_training)
        return reports

    def _score(self, model, manifest, full):
        cells = defaultdict(list)
        for trial in manifest["trials"]:
            cells[len(trial["a"]), len(trial["b"])].append(trial)
        scores, labels, gains, primary = defaultdict(list), [], [], []
        for (na, nb), trials in cells.items():
            for start in range(0, len(trials), self.batch_size):
                rows = trials[start:start + self.batch_size]
                a, b = (torch.tensor([row[key] for row in rows]) for key in ("a", "b"))
                unique, indices = torch.cat((a, b), -1).flatten().unique(return_inverse=True)
                indices = indices.reshape(len(rows), na + nb)
                ai, bi = indices[:, :na], indices[:, na:]
                x = torch.from_numpy(self.cache.embeddings[unique.numpy()])
                out = model(x, ai, bi, torch.ones_like(ai, dtype=torch.bool),
                            torch.ones_like(bi, dtype=torch.bool), mode="full" if full else "population")
                scores["population"].extend(out.score0.tolist())
                if full:
                    scores["full"].extend(out.score.tolist())
                    scores["p0"].extend(out.score0.tolist())  # Exact same-checkpoint gamma=0 logit.
                scores["b0"].extend(torch.nn.functional.cosine_similarity(
                    x[ai].mean(1), x[bi].mean(1)).tolist())
                gains.extend(out.within_gain.tolist())
                labels.extend(row["label"] for row in rows)
                primary.extend([(na, nb)] * len(rows))
        y, g = np.asarray(labels), np.asarray(gains)
        by_cell = {}
        overall = {name: _metrics(y, np.asarray(values)) for name, values in scores.items()}
        for cell in cells:
            mask = np.asarray([value == cell for value in primary])
            by_cell[f"{cell[0]}x{cell[1]}"] = {name: _metrics(y[mask], np.asarray(values)[mask])
                                              for name, values in scores.items()}
        mask = np.asarray([a in (3, 5) and b in (2, 3) for a, b in primary])
        result = dict(overall=overall, by_cell=by_cell, delta_auc=None, gain_gap=None,
                      delta_tar=None, identities=len(manifest["identities"]))
        candidate = "full" if full else "population"
        if all("0.001" in overall[key]["operating"] for key in (candidate, "b0")):
            result["delta_tar"] = overall[candidate]["operating"]["0.001"]["tar"] - overall["b0"]["operating"]["0.001"]["tar"]
        if full and len(np.unique(y[mask])) == 2:
            full_auc, p0_auc = (verification_metrics(y[mask], np.asarray(scores[name])[mask])["roc_auc"]
                                for name in ("full", "p0"))
            result["delta_auc"] = full_auc - p0_auc
            result["gain_gap"] = float(g[mask & (y == 1)].mean() - g[mask & (y == 0)].mean())
        return result
