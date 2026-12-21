"""Bộ lấy mẫu episode cho huấn luyện ITO-Net và các hàm chọn ảnh dùng chung.

Với Model 2 cuối cùng chỉ cần hai hàm:
  * distinct_rows(): bỏ ảnh trùng vector trong cùng danh tính.
  * unit_centroids(): centroid chuẩn hóa của từng danh tính (để chọn hard impostor).
EpisodeSampler chỉ phục vụ hướng khảo sát ITO-Net / ITO-Residual (mục 3.4).
"""

import copy
from dataclasses import dataclass

import numpy as np

from .splits import rows_by_identity

A_SIZES = (1, 2, 3, 5)
B_SIZES = (1, 2, 3)


@dataclass(frozen=True)
class EpisodeBatch:
    """Một lô episode: chỉ số ảnh, chỉ số enrollment/probe cục bộ, mặt nạ, nhãn và loại impostor."""
    sample_indices: np.ndarray  # [U], indices into cache
    a_indices: np.ndarray  # [E,5], local indices into sample_indices
    b_indices: np.ndarray  # [E,3]
    a_mask: np.ndarray
    b_mask: np.ndarray
    labels: np.ndarray  # float32 [E]
    negative_kinds: tuple[str, ...]


def distinct_rows(cache):
    """Giữ ảnh đầu tiên của mỗi nhóm vector trùng hệt trong từng danh tính.

    Trả về {danh tính: [chỉ số ảnh đại diện]}. Mọi giao thức và fit_transforms
    dùng hàm này, nên ảnh trùng không bao giờ được đếm hai lần.
    """
    by_id = rows_by_identity(cache)
    for identity, rows in by_id.items():
        representatives = {}
        for row in rows:
            representatives.setdefault(int(cache.duplicate_groups[row]), row)
        by_id[identity] = list(representatives.values())
    return by_id


def unit_centroids(cache, rows):
    """Centroid (trung bình) của mỗi nhóm chỉ số ảnh, chuẩn hóa L2. Trả về [số nhóm, 512]."""
    centers = np.stack([cache.embeddings[indices].mean(axis=0) for indices in rows])
    return centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)


class EpisodeSampler:
    """Lấy mẫu episode cân bằng danh tính cho ITO-Net: mỗi probe có một cặp genuine và một impostor (hard hoặc random)."""

    def __init__(self, cache, identities, *, identities_per_batch=32, images_per_identity=8,
                 a_sizes=A_SIZES, b_sizes=B_SIZES, seed=42):
        self.cache = cache
        self.identities = sorted(map(str, identities))
        self.p, self.k = identities_per_batch, images_per_identity
        self.a_sizes, self.b_sizes = tuple(a_sizes), tuple(b_sizes)
        if (self.p < 2 or self.p % 2 or self.p > len(self.identities)
                or len(set(self.identities)) != len(self.identities)):
            raise ValueError("Need an even batch of at least two distinct identities")
        if (not self.a_sizes or not set(self.a_sizes) <= set(A_SIZES)
                or not self.b_sizes or not set(self.b_sizes) <= set(B_SIZES)
                or self.k < max(self.a_sizes) + max(self.b_sizes)):
            raise ValueError("Invalid episode sizes or insufficient images per identity")
        pools = distinct_rows(cache)
        if any(len(pools.get(identity, ())) < self.k for identity in self.identities):
            raise ValueError("Identity absent or has too few distinct vectors")
        self.rows = {identity: pools[identity] for identity in self.identities}
        self.fingerprint = cache.fingerprint()
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(self.identities).tolist()
        self.cursor = 0
        self.queues = {identity: self.rng.permutation(rows).tolist()
                       for identity, rows in self.rows.items()}

    def _images(self, identity):
        queue = self.queues[identity]
        selected = queue[:self.k]
        del queue[:self.k]
        if len(selected) < self.k:
            refill = self.rng.permutation(self.rows[identity]).tolist()
            selected_set = set(selected)
            available = [row for row in refill if row not in selected_set]
            count = self.k - len(selected)
            selected.extend(available[:count])
            consumed = set(available[:count])
            queue.extend(row for row in refill if row not in consumed)
        return selected

    def __iter__(self):
        return self

    def __next__(self):
        if self.cursor + self.p > len(self.order):
            self.order = self.rng.permutation(self.order).tolist()
            self.cursor = 0
        chosen = self.order[self.cursor:self.cursor + self.p]
        self.cursor += self.p
        rows = np.asarray([self._images(identity) for identity in chosen])
        groups = self.cache.duplicate_groups[rows]
        centers = unit_centroids(self.cache, rows)
        similarity = centers @ centers.T
        a = np.zeros((2 * self.p, 5), dtype=np.int64)
        b = np.zeros((2 * self.p, 3), dtype=np.int64)
        a_mask, b_mask = np.zeros_like(a, dtype=bool), np.zeros_like(b, dtype=bool)
        hard = set(self.rng.choice(self.p, self.p // 2, replace=False))
        kinds = []
        for probe in range(self.p):
            na, nb = int(self.rng.choice(self.a_sizes)), int(self.rng.choice(self.b_sizes))
            permutation = self.rng.permutation(self.k)
            b_local = permutation[:nb]
            a_local = permutation[nb:nb + na]
            blocked = groups[probe, b_local]
            candidates = {}
            for gallery in range(self.p):
                if gallery != probe:
                    available = np.flatnonzero(~np.isin(groups[gallery], blocked))
                    if len(available) >= na:
                        candidates[gallery] = available
            if not candidates:
                raise ValueError("No negative gallery with independent evidence")
            ranked = sorted(candidates, key=lambda gallery: (-similarity[probe, gallery], gallery))
            kind = "hard" if probe in hard else "random"
            gallery = int(self.rng.choice(ranked[:5] if kind == "hard" else ranked))
            negative = self.rng.choice(candidates[gallery], na, replace=False)
            pos = 2 * probe
            a[pos, :na] = probe * self.k + a_local
            a[pos + 1, :na] = gallery * self.k + negative
            b[pos:pos + 2, :nb] = probe * self.k + b_local
            a_mask[pos:pos + 2, :na] = True
            b_mask[pos:pos + 2, :nb] = True
            kinds.extend(("genuine", kind))
        return EpisodeBatch(rows.flatten(), a, b, a_mask, b_mask,
                            np.tile(np.array([1, 0], dtype=np.float32), self.p), tuple(kinds))

    def _signature(self):
        return (self.fingerprint, tuple(self.identities), self.p, self.k, self.a_sizes, self.b_sizes)

    def state_dict(self):
        return copy.deepcopy(dict(signature=self._signature(), order=self.order, cursor=self.cursor,
                                  queues=self.queues, rng=self.rng.bit_generator.state))

    def load_state_dict(self, state):
        state = copy.deepcopy(state)
        if state["signature"] != self._signature():
            raise ValueError("Sampler checkpoint does not match data or configuration")
        order, cursor, queues = state["order"], state["cursor"], state["queues"]
        if (sorted(order) != self.identities or cursor not in range(0, len(order) + 1, self.p)
                or queues.keys() != self.rows.keys()
                or any(len(queue) != len(set(queue)) or not set(queue) <= set(self.rows[key])
                       for key, queue in queues.items())):
            raise ValueError("Invalid sampler checkpoint")
        rng = np.random.default_rng()
        rng.bit_generator.state = state["rng"]
        self.order, self.cursor, self.queues, self.rng = order, cursor, queues, rng
