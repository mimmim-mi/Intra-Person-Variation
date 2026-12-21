"""Metric xác thực cơ bản: ROC-AUC, EER, TAR tại FAR cố định (báo cáo mục 4.4)."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def verification_metrics(labels, scores):
    """Tính AUC, EER và TAR tại FAR 1% / 0,1% từ nhãn và điểm.

    EER: nội suy tuyến tính giữa hai điểm ROC kề nhau nơi FAR - FRR đổi dấu.
    TAR@FAR: TAR lớn nhất trong các điểm ROC có FAR <= mục tiêu.
    far_resolution = 1 / số impostor: FAR nhỏ nhất có thể phân biệt (mục 4.5.3).
    """
    labels, scores = np.asarray(labels), np.asarray(scores)
    positives, negatives = int((labels == 1).sum()), int((labels == 0).sum())
    if not positives or not negatives:
        return {'status': 'requires both classes', 'positives': positives, 'negatives': negatives}
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite evaluation scores")
    far, tar, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    difference = far - (1 - tar)
    high = int(np.flatnonzero(difference >= 0)[0])
    low = max(0, high - 1)
    denominator = difference[high] - difference[low]
    fraction = -difference[low] / denominator if denominator else 0.
    eer = float(far[low] + fraction * (far[high] - far[low]))
    result = dict(roc_auc=float(roc_auc_score(labels, scores)), eer=eer,
                  positives=positives, negatives=negatives, far_resolution=1 / negatives)
    for target in (1e-2, 1e-3):
        result[f'tar_at_far_{target:g}'] = float(tar[far <= target].max())
        result[f'far_{target:g}_supported'] = negatives >= int(1 / target)
    return result


def validation_threshold(labels, scores):
    """Select empirical EER-nearest operating point using validation only."""
    far, tar, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    finite = np.isfinite(thresholds)
    indices = np.flatnonzero(finite)
    return float(thresholds[indices[np.argmin(np.abs(far[finite] - (1 - tar[finite])))]] )
