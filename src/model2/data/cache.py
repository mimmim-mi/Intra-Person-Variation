"""Verified ArcFace PKL import and numeric, non-pickle cache."""

import hashlib
import json
import os
import pickle
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PKL_SHA256 = "ed7e075f0e584b75d8d72ff5036acb4ff39d1aff48c0ea640d82fdf53ef570b1"


class _EmbeddingUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "numpy" and name == "dtype":
            return np.dtype
        if module in ("numpy._core.numeric", "numpy.core.numeric") and name == "_frombuffer":
            return _array_from_buffer
        raise pickle.UnpicklingError(f"Unsupported PKL global: {module}.{name}")


def _array_from_buffer(buffer, dtype, shape, order):
    if dtype != np.dtype("<f4") or order != "C":
        raise pickle.UnpicklingError("Expected C-order little-endian FP32")
    return np.frombuffer(buffer, dtype=dtype).reshape(shape)


def _duplicate_groups(vectors):
    groups = np.empty(len(vectors), dtype=np.int64)
    first = {}
    for i, row in enumerate(vectors):
        groups[i] = first.setdefault(row.tobytes(), i)
    return groups


@dataclass(frozen=True)
class EmbeddingCache:
    embeddings: np.ndarray
    identity_ids: np.ndarray
    image_names: np.ndarray
    original_indices: np.ndarray
    duplicate_groups: np.ndarray
    source_sha256: str
    raw_norm: np.ndarray | None = None

    def __post_init__(self):
        x = self.embeddings
        if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != 512 or len(x) == 0:
            raise ValueError("Expected nonempty float32 embeddings [N,512]")
        if not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-3, rtol=0):
            raise ValueError("Expected finite unit-norm embeddings")
        for keys in (self.identity_ids, self.image_names):
            if keys.shape != (len(x),) or keys.dtype.kind != "U" or np.any(keys == ""):
                raise ValueError("Expected nonempty Unicode metadata [N]")
        if len(set(zip(self.identity_ids, self.image_names))) != len(x):
            raise ValueError("Duplicate original image names within identity")
        if self.original_indices.dtype != np.int64 or not np.array_equal(self.original_indices, np.arange(len(x))):
            raise ValueError("Original indices must track the source ordering")
        if self.duplicate_groups.dtype != np.int64 or not np.array_equal(self.duplicate_groups, _duplicate_groups(x)):
            raise ValueError("Invalid exact-vector duplicate groups")
        if self.raw_norm is not None:
            if (self.raw_norm.shape != (len(x),) or self.raw_norm.dtype != np.float32
                    or not np.isfinite(self.raw_norm).all() or np.any(self.raw_norm <= 0)):
                raise ValueError("Raw norm must be finite positive float32 [N]")

    @property
    def e4_available(self):
        return self.raw_norm is not None

    def fingerprint(self):
        digest = hashlib.sha256(self.source_sha256.encode("ascii"))
        for array in (self.embeddings, self.identity_ids, self.image_names,
                      self.original_indices, self.duplicate_groups, self.raw_norm):
            if array is None:
                digest.update(b"absent")
                continue
            digest.update(json.dumps((array.shape, array.dtype.str)).encode("ascii"))
            digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
        return digest.hexdigest()


def load_pkl(path, *, expected_sha256=PKL_SHA256, trusted_source=False):
    """Import the audited PKL schema after provenance and digest verification."""
    if not trusted_source:
        raise PermissionError("PKL source provenance must be verified before import")
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected_sha256.lower():
            raise ValueError("PKL SHA-256 mismatch")
        stream.seek(0)
        records = _EmbeddingUnpickler(stream).load()
        if stream.read(1):
            raise ValueError("Unexpected data after PKL object")
    if type(records) is not dict or not records:
        raise ValueError("Expected identity-to-record mapping")
    identities, names, arrays = [], [], []
    for identity, record in records.items():
        if (type(identity) is not str or not identity or type(record) is not dict
                or set(record) != {"image_names", "embeddings"}):
            raise ValueError("Invalid identity record")
        x, images = record["embeddings"], record["image_names"]
        if type(x) is not np.ndarray or x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != 512:
            raise ValueError("Invalid embedding matrix in PKL")
        if (type(images) is not list or len(images) != len(x) or not images
                or any(type(name) is not str or not name for name in images)):
            raise ValueError("Invalid image names in PKL")
        identities.extend([identity] * len(images))
        names.extend(images)
        arrays.append(x)
    vectors = np.concatenate(arrays)
    return EmbeddingCache(vectors, np.asarray(identities), np.asarray(names),
                          np.arange(len(vectors)), _duplicate_groups(vectors), digest)


def save_cache(cache, path):
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError("Cache output must be .npz")
    fields = dict(vars(cache))
    if cache.raw_norm is None:
        del fields["raw_norm"]
    fields["fingerprint"] = cache.fingerprint()
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            np.savez(stream, **fields)
        os.link(temp, path)  # Publish atomically; an existing artifact is never replaced.
    finally:
        temp.unlink()


def load_cache(path):
    with np.load(path, allow_pickle=False) as handle:
        cache = EmbeddingCache(**{
            key: handle[key].item() if key == "source_sha256" else handle[key]
            for key in handle.files if key != "fingerprint"
        })
        if cache.fingerprint() != handle["fingerprint"].item():
            raise ValueError("Cache fingerprint mismatch")
    return cache
