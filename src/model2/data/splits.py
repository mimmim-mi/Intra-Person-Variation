"""Identity-disjoint split construction from recovered Model 1 membership."""

from collections import defaultdict

import numpy as np


def rows_by_identity(cache):
    rows = defaultdict(list)
    for index, identity in enumerate(cache.identity_ids):
        rows[str(identity)].append(index)
    return rows


def validate_split(cache, split):
    seen = set()
    for name in ("train", "validation", "test", "excluded"):
        ids = set(split[name])
        if seen & ids or len(ids) != len(split[name]):
            raise ValueError("Split membership overlaps or contains repeated IDs")
        seen.update(ids)
    if seen != set(cache.identity_ids):
        raise ValueError("Split membership must match the cache")


STRATIFIED_RULE = "distinct_count_rank_quintiles_v1"


def split_membership(counts, *, cleaned, development, test, excluded, seed=42, rule="legacy"):
    """Use verified membership and per-identity distinct valid embedding counts."""
    lists = [tuple(group) for group in (cleaned, development, test, excluded)]
    clean, dev, test, excluded = map(set, lists)
    if tuple(map(len, lists)) != (795, 243, 552, 126) or tuple(map(len, (clean, dev, test, excluded))) != (795, 243, 552, 126):
        raise ValueError("Incomplete Model 1 membership")
    if clean != dev | test or dev & test or clean & excluded:
        raise ValueError("Inconsistent Model 1 membership")
    if set(counts) != clean | excluded:
        raise ValueError("Embedding counts must cover the original membership")
    rng = np.random.default_rng(seed)
    if rule == STRATIFIED_RULE:
        ordered = sorted(dev, key=lambda identity: (counts[identity], identity))
        strata = np.array_split(ordered, 5)
        quotas = [len(group) * 49 // 243 for group in strata]
        remainder = sorted(range(5), key=lambda i: (-(len(strata[i]) * 49 % 243), i))
        for index in remainder[:49 - sum(quotas)]:
            quotas[index] += 1
        validation = {str(identity) for group, quota in zip(strata, quotas)
                      for identity in rng.permutation(group)[:quota]}
        train, val = sorted(dev - validation), sorted(validation)
    elif rule == "legacy":
        order = rng.permutation(sorted(dev)).tolist()
        train, val = order[:194], order[194:]
    else:
        raise ValueError(f"Unknown split rule: {rule}")
    if any(counts[identity] < 8 for identity in train):
        raise ValueError("Training identities require eight distinct embeddings")
    return dict(train=train, validation=val, test=sorted(test), excluded=sorted(excluded))


def model1_split(cache, **settings):
    """Recompute the exact split against duplicate groups in the verified cache."""
    rows = rows_by_identity(cache)
    counts = {identity: len(set(cache.duplicate_groups[indices])) for identity, indices in rows.items()}
    split = split_membership(counts, **settings)
    validate_split(cache, split)
    return split
