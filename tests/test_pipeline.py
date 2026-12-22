"""Kiểm thử metric xác thực (AUC, EER, TAR@FAR) với điểm đã biết."""
from common.metrics import verification_metrics


def test_metrics_known_scores():
    metrics = verification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert metrics['roc_auc'] == 1 and metrics['eer'] == 0
    assert not metrics['far_0.001_supported']
    tied = verification_metrics([0, 1], [1., 1.])
    assert tied['eer'] == .5
