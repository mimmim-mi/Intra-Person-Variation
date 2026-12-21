"""Kiểm thử đọc PKL không thực thi pickle, AUC có trọng số khớp sklearn, paired_interval, và đánh giá nghiên cứu."""
import io
import json
import pickle

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from model2.data.audited_export import _read_buffers, load_audited_export
from model2.data.cache import EmbeddingCache
from model2.eval.bootstrap import auc_stat, paired_interval
from model2.eval.hypotheses import research_validation
from model2.eval.protocols import build_protocol
from model2.eval.swap import MemoryMatcher
from model2.models.model import ITONet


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


def test_research_validation_and_memory_matching():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        rng = np.random.default_rng(42)
        vectors = rng.normal(size=(64, 512)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1)[:, None]
        ids = ["a", "b", "c", "d"]
        rows = np.arange(64)
        cache = EmbeddingCache(vectors, np.repeat(ids, 16), rows.astype(str), rows, rows, "fixture")
        manifests = [
            build_protocol(cache, ids, split="validation", protocol=name, genuine_per_cell=4,
                           impostors_per_genuine=2) for name in ("ito", "model1")
        ]
        b0 = research_validation(cache, manifests, ids, replicates=5)
        assert set(b0["ito"]["overall"]["systems"]) == {"b0"}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = ITONet()
            with torch.no_grad():
                model.personal_operator.output.weight.normal_(std=.05)
                matcher = MemoryMatcher(cache, model, ids)
                donor = matcher.choose([0, 1, 2], [16, 17])
        assert donor
        assert all(cache.identity_ids[i] == "a" for i in donor.same)
        assert all(cache.identity_ids[i] not in ("a", "b") for i in donor.matched)
        assert not ({0, 1, 2, 16, 17} & (set(donor.same) | set(donor.matched)))
        report = research_validation(cache, manifests, ids, model=model, replicates=10, swap_per_cell=2)
        assert model.training
        assert set(report["model1"]["overall"]["systems"]) == {"b0", "p0", "p"}
        assert report["ito"]["k1"]["trials"] == 48
        assert report["ito"]["k2"]["matched"] > 0
        assert report["ito"]["k3"]["between"] > 0
        assert report["ito"]["overall"]["systems"]["b0"] == b0["ito"]["overall"]["systems"]["b0"]
        threshold = report["ito"]["overall"]["systems"]["b0"]["operating"]["0.001"]["threshold"]
        assert report["ito"]["hard"]["b0"]["operating"]["0.001"]["threshold"] == threshold
        assert report["ito"]["random"]["b0"]["operating"]["0.001"]["threshold"] == threshold
        json.dumps(report, allow_nan=False)
        test = build_protocol(cache, ids, split="test", genuine_per_cell=1, impostors_per_genuine=2)
        with pytest.raises(ValueError, match="membership"):
            research_validation(cache, [test], ids)
    finally:
        torch.set_num_threads(previous)
