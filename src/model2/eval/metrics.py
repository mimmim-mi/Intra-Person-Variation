"""Metric xác thực trên một bộ điểm: AUC, EER, TAR@FAR và ngưỡng vận hành.

_metrics() được chuyển NGUYÊN VĂN từ src/model2/train/validation.py (bản đầy đủ ở
tag archive/full-models); T10, T12 và T13 đều dùng hàm này.
"""

import numpy as np

from common.metrics import verification_metrics
from model2.eval.protocols import apply_threshold, validation_far_threshold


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
