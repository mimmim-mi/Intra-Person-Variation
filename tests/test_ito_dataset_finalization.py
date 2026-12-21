"""Kiểm thử chia split phân tầng không phụ thuộc thứ tự và giữ nguyên test; manifest validation rút gọn; kiểm tra quyền trước khi đọc dữ liệu."""
import json

import numpy as np
import pytest

from model2.data.splits import STRATIFIED_RULE, split_membership
from model2.train.config import fixture_data, load_config
from scripts.finalize_ito_dataset import prepare, validation_manifests


def test_stratified_split_is_order_independent_and_preserves_test():
    ids = [f"id_{i:04d}" for i in range(921)]
    counts = {identity: i + 8 for i, identity in enumerate(ids)}
    membership = dict(cleaned=ids[:795], development=ids[:243], test=ids[243:795], excluded=ids[795:])
    split = split_membership(counts, **membership, seed=42, rule=STRATIFIED_RULE)
    repeat = split_membership(dict(reversed(list(counts.items()))), **membership,
                              seed=42, rule=STRATIFIED_RULE)
    assert repeat == split
    assert [len(split[k]) for k in ("train", "validation", "test", "excluded")] == [194, 49, 552, 126]
    assert split["test"] == membership["test"]
    assert split["excluded"] == membership["excluded"]
    assert sum(map(len, split.values())) == len(set().union(*map(set, split.values())))
    assert [sum(identity in split["validation"] for identity in part)
            for part in np.array_split(membership["development"], 5)] == [10, 10, 10, 10, 9]


def test_validation_subsets_are_fixed_matched_bundles():
    cfg = load_config("configs/smoke.yaml")
    fixture = fixture_data(cfg)
    options = {name: dict(full=4, light=1, impostors_per_genuine=2) for name in ("ito", "model1")}
    full, light = validation_manifests(fixture.cache, fixture.split["validation"], options, 42)
    assert (full, light) == validation_manifests(fixture.cache, fixture.split["validation"], options, 42)
    for entire, interim, n in zip(full, light, (12, 1)):
        assert len(entire["trials"]) == 12 * n
        assert len(interim["trials"]) == 3 * n
        for start in range(0, len(interim["trials"]), 3):
            a, b, c = interim["trials"][start:start+3]
            assert [trial["kind"] for trial in (a, b, c)] == ["genuine", "hard", "random"]
            assert a["b"] == b["b"] == c["b"]
            assert all(trial in entire["trials"] for trial in (a, b, c))


def test_prepare_checks_authorization_before_touching_data(tmp_path):
    authorization = tmp_path / "rights.json"
    authorization.write_text(json.dumps({"training_authorized": False}))
    with pytest.raises(PermissionError, match="training_authorized"):
        prepare({}, authorization)
    authorization.write_text(json.dumps(dict(training_authorized=True, source="fixture", terms="fixture",
                                            verified_by="fixture", verified_on="2000-01-01",
                                            source_sha256="fixture")))
    with pytest.raises(PermissionError, match="SHA-256"):
        prepare({}, authorization)
