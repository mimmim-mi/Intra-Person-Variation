"""Kiểm thử phần dữ liệu và giao thức DÙNG CHO PIPELINE CUỐI:
cache (schema, round-trip, fingerprint), split theo danh tính đủ số lượng,
tính toàn vẹn manifest và giao thức 3+1, B0 và ngưỡng FAR
(validation_far_threshold từ chối split="test").
"""
import hashlib
import pickle

import numpy as np
import pytest

from model2.data.cache import load_cache, load_pkl, save_cache
from model2.data.splits import model1_split, validate_split
from model2.eval.protocols import (
    apply_threshold,
    b0_centroid_cosine,
    build_protocol,
    read_protocol,
    seal_protocol,
    validate_protocol,
    validation_far_threshold,
    write_protocol,
)


def from_records(tmp_path, records):
    path = tmp_path / "fixture.pkl"
    payload = pickle.dumps(records, protocol=5)
    path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    return path, digest


@pytest.fixture
def rows():
    def record(index, count=10):
        x = np.zeros((count, 512), dtype=np.float32)
        x[:, index % 500] = 0.8
        x[:, 500:500 + count] = np.eye(count, dtype=np.float32) * 0.6
        return dict(image_names=[f"{index}_{j}.jpg" for j in range(count)], embeddings=x)
    return record


@pytest.fixture
def cache(tmp_path, rows):
    records = {f"id_{i}": rows(i) for i in range(6)}
    records["id_0"]["embeddings"][-1] = records["id_0"]["embeddings"][0]
    path, digest = from_records(tmp_path, records)
    return load_pkl(path, expected_sha256=digest, trusted_source=True)


def test_cache_schema_and_roundtrip(tmp_path, cache):
    assert not cache.e4_available
    assert cache.duplicate_groups[9] == 0
    assert cache.image_names[9] == "0_9.jpg"
    assert cache.original_indices[9] == 9
    path = tmp_path / "derived.npz"
    save_cache(cache, path)
    reopened = load_cache(path)
    assert reopened.fingerprint() == cache.fingerprint()
    with pytest.raises(FileExistsError):
        save_cache(cache, path)
    with pytest.raises(ValueError, match="SHA-256"):
        load_pkl(tmp_path / "fixture.pkl", trusted_source=True)
    with pytest.raises(PermissionError):
        load_pkl(tmp_path / "fixture.pkl")


def test_invalid_schema_and_cache_fingerprint(tmp_path, rows, cache):
    record = rows(0)
    record["image_names"].pop()
    path, digest = from_records(tmp_path, {"id": record})
    with pytest.raises(ValueError, match="image names"):
        load_pkl(path, trusted_source=True, expected_sha256=digest)
    path = tmp_path / "invalid.npz"
    fields = {key: value for key, value in vars(cache).items() if value is not None}
    np.savez(path, **fields, fingerprint="forged")
    with pytest.raises(ValueError, match="fingerprint"):
        load_cache(path)


def test_disjoint_split_full_counts(tmp_path, rows):
    path, digest = from_records(tmp_path, {str(i): rows(i, 8) for i in range(921)})
    cache = load_pkl(path, trusted_source=True, expected_sha256=digest)
    development = [str(i) for i in range(243)]
    test = [str(i) for i in range(243, 795)]
    excluded = [str(i) for i in range(795, 921)]
    args = dict(cleaned=development + test, development=development, test=test, excluded=excluded)
    split = model1_split(cache, **args)
    assert split == model1_split(cache, **args)
    assert list(map(len, split.values())) == [194, 49, 552, 126]
    assert set(split["test"]) == set(test)
    with pytest.raises(ValueError, match="overlaps"):
        validate_split(cache, dict(split, train=split["train"] + split["test"][:1]))
    with pytest.raises(ValueError, match="Incomplete"):
        model1_split(cache, **dict(args, excluded=[]))


def test_protocol_integrity_and_model1_shape(tmp_path, cache):
    ids = ["id_0", "id_1", "id_2"]
    manifest = build_protocol(cache, ids, split="validation", genuine_per_cell=2, impostors_per_genuine=2)
    assert len(manifest["trials"]) == 72
    assert len({(len(row["a"]), len(row["b"])) for row in manifest["trials"]}) == 12
    assert sum(row["kind"] == "hard" for row in manifest["trials"]) == 24
    path = tmp_path / "trials.json"
    write_protocol(path, manifest)
    assert read_protocol(path, cache, ids, split="validation") == manifest
    with pytest.raises(ValueError, match="membership"):
        validate_protocol(cache, manifest, ids, split="test")
    with pytest.raises(ValueError, match="leakage"):
        seal_protocol(cache, [dict(a=[0, 1, 2], b=[30], label=0, kind="impostor")],
                      ids, split="validation", protocol="model1")
    other = build_protocol(cache, ids, split="validation", protocol="model1",
                           genuine_per_cell=1, impostors_per_genuine=2)
    assert all((len(row["a"]), len(row["b"])) == (3, 1) for row in other["trials"])
    manifest["trials"][0]["a"][0] = -1
    with pytest.raises(ValueError, match="fingerprint"):
        validate_protocol(cache, manifest, ids, split="validation")


def test_b0_and_frozen_threshold():
    v = np.array([[1., 0.], [0., 1.]])
    assert b0_centroid_cosine(v, v[:1]) == pytest.approx(2 ** -0.5)
    threshold = validation_far_threshold([0.2, 0.5, 0.5, 0.8], [0, 0, 0, 1],
                                         split="validation", target_far=0.34)
    assert list(apply_threshold([0.5, 0.8], threshold)) == [False, True]
    with pytest.raises(ValueError, match="validation"):
        validation_far_threshold([0.2, 0.8], [0, 1], split="test")
