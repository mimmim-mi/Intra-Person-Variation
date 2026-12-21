"""Can thiệp hoán đổi bộ nhớ gallery chỉ trên validation, giữ nguyên evidence gốc.

Thuộc hướng KHẢO SÁT ITO-Net / ITO-Residual (báo cáo mục 3.4.1 - 3.4.2), không thuộc Model 2 cuối cùng (V2).
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.functional import normalize

from model2.data.sampler import distinct_rows
from model2.losses.personal import consistency_matrix


@dataclass(frozen=True)
class Donors:
    """Danh sách donor cùng danh tính và donor khớp của danh tính khác."""
    same: list[int]
    matched: list[int]
    random: list[int]
    effective_images: float


class MemoryMatcher:
    """Match within a fixed, seeded candidate bank, independent of scores and labels."""

    def __init__(self, cache, model, identities, *, tolerance=.5, seed=42, candidates_per_id=8):
        self.cache, self.model = cache, model
        self.tolerance, self.seed, self.candidates_per_id = tolerance, seed, candidates_per_id
        pools = distinct_rows(cache)
        self.pools = {i: np.asarray(pools[i]) for i in sorted(identities)}
        selected = np.sort(np.concatenate(list(self.pools.values())))
        self.lookup = {int(row): i for i, row in enumerate(selected)}
        states = []
        for rows in np.array_split(selected, max(1, (len(selected) + 511) // 512)):
            states.append(model.population.adapter(normalize(torch.from_numpy(cache.embeddings[rows]))))
        self.states = torch.cat(states)
        self.stats = model.evidence_ema.snapshot()
        self.banks = {}

    def _summaries(self, rows):
        positions = [[self.lookup[int(k)] for k in group] for group in rows]
        states = self.states[torch.tensor(positions)]
        mask = torch.ones(states.shape[:2], dtype=torch.bool)
        ntilde = self.model.population_head.evidence(states, mask, self.stats).effective_images.numpy()
        centers = normalize(torch.from_numpy(self.cache.embeddings[rows]).mean(1)).numpy()
        return ntilde, centers

    def _bank(self, size):
        if size not in self.banks:
            candidates, owners = [], []
            rng = np.random.default_rng(self.seed + size)
            for owner, pool in self.pools.items():
                if len(pool) >= size:
                    for _ in range(self.candidates_per_id):
                        candidates.append(rng.choice(pool, size=size, replace=False))
                        owners.append(owner)
            rows = np.asarray(candidates)
            ntilde, centers = self._summaries(rows)
            self.banks[size] = (rows, np.asarray(owners), ntilde, centers)
        return self.banks[size]

    def choose(self, a, b):
        owner = str(self.cache.identity_ids[a[0]])
        groups = self.cache.duplicate_groups
        forbidden = groups[a + b]
        pool = self.pools[owner]
        same = pool[~np.isin(groups[pool], forbidden)]
        if len(same) < len(a):
            return None
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, *a, *b]))
        rows, owners, evidence, centers = self._bank(len(a))
        ntilde, center = self._summaries(np.asarray([a]))
        independent = ~np.isin(groups[rows], forbidden).any(axis=1)
        different = (owners != owner) & (owners != self.cache.identity_ids[b[0]]) & independent
        qualified = np.flatnonzero(different & (np.abs(evidence - ntilde[0]) <= self.tolerance))
        if not len(qualified):
            return None
        nearest = qualified[np.argmax(centers[qualified] @ center[0])]
        unrelated = rng.choice(np.flatnonzero(different))
        return Donors(rng.choice(same, len(a), replace=False).tolist(),
                      rows[nearest].tolist(), rows[unrelated].tolist(), float(ntilde[0]))


def _batch(cache, galleries, probes, extra=()):
    """Gom chỉ số ảnh duy nhất và tạo tensor đầu vào cho mô hình."""
    a, b = torch.tensor(galleries), torch.tensor(probes)
    unique = torch.cat((a.flatten(), b.flatten(), *(torch.tensor(item).flatten() for item in extra))).unique()
    remap = tuple(torch.searchsorted(unique, torch.tensor(item)) for item in extra)
    a, b = torch.searchsorted(unique, a), torch.searchsorted(unique, b)
    x = torch.from_numpy(cache.embeddings[unique.numpy()])
    return (x, a, b, torch.ones_like(a, dtype=torch.bool), torch.ones_like(b, dtype=torch.bool)), remap


def interventions(cache, model, rows, donors):
    """Chấm điểm trial với bộ nhớ gốc và bộ nhớ hoán đổi."""
    galleries, probes = ([row[key] for row in rows] for key in ("a", "b"))
    arguments, mappings = _batch(cache, galleries, probes,
                                 tuple([getattr(donor, kind) for donor in donors]
                                       for kind in ("same", "matched", "random")))
    original = model(*arguments)
    population = original.population.cache
    source = population.sources
    memories = [original.memory_a]
    for indices in mappings:
        mask = torch.ones_like(indices, dtype=torch.bool)
        evidence = model.population_head.evidence(source.state[indices], mask, original.stats)
        _, memory = model._encode_memory(population, indices, mask, evidence, original.stats)
        memories.append(memory)
    swapped = [model(*arguments, memory_a_override=memory) for memory in memories[1:]]
    x, a, b, am, bm = arguments
    duplicate = model(x, torch.cat((a, a[:, :1]), 1), b,
                      torch.cat((am, am[:, :1]), 1), bm)
    query = b[:, 0]
    operators = [model.personal_operator(source.state[query], memory, source.operator[query], original.gamma_a)
                 for memory in memories[:3]]
    q0, q1, q2 = map(consistency_matrix, operators)
    within = (q0 - q1).square().sum((-2, -1))
    between = (q0 - q2).square().sum((-2, -1))
    return dict(p=original.score.numpy(), p0=original.score0.numpy(),
                same=swapped[0].score.numpy(), matched=swapped[1].score.numpy(),
                random=swapped[2].score.numpy(),
                duplicate_gain=(duplicate.within_gain - original.within_gain).numpy(),
                within=within.numpy(), between=between.numpy())
