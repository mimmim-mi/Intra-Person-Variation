"""Kiểm thử đọc PKL không thực thi pickle, AUC có trọng số khớp sklearn và paired_interval."""
import io
import pickle

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from model2.data.audited_export import _read_buffers, load_audited_export
from model2.eval.bootstrap import auc_stat, paired_interval


def test_parser_reads_buffer_without_running_reducers(tmp_path):
    matrix = np.eye(512, dtype=np.float32)[:2].copy()
    records = {"id_1": {"image_names": ["1_1.jpg", "1_2.jpg"], "embeddings": matrix}}
    payload = pickle.dumps(records, protocol=5)
    ids, names, vectors = _read_buffers(io.BytesIO(payload), expected_identities=1, expected_images=2)
    assert ids == ["id_1"] * 2 and names == ["1_1.jpg", "1_2.jpg"]
    assert np.array_equal(matrix, vectors)
    wrong = tmp_path / "wrong.pkl"
    wrong.write_bytes(payload)
    with pytest.raises(ValueError, match="SHA-256"):
        load_audited_export(wrong)
    with pytest.raises(ValueError, match="Incomplete"):
        _read_buffers(io.BytesIO(payload + b"extra"), expected_identities=1, expected_images=2)


def test_weighted_auc_matches_sklearn_and_paired_interval():
    labels = np.array([1, 0, 1, 0, 0, 1])
    scores = np.array([.5, .5, .7, .2, .4, .4])
    weights = np.array([2, 3, 2, 4, 3, 4])
    statistic = auc_stat(labels, scores)
    assert statistic(weights) == pytest.approx(roc_auc_score(labels, scores, sample_weight=weights))
    result = paired_interval(["a", "b", "a", "c", "b", "c"], lambda w: statistic(w)-statistic(w),
                             replicates=12)
    assert result["estimate"] == 0 and result["ci95"] == [0, 0]
    assert result["valid_replicates"] == 12
