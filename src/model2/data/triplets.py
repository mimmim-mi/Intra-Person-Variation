"""Build consistency triplets from the current training batch's metadata."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class ConsistencyTriplets:
    query: Tensor  # [T], local indices
    enrollment: Tensor  # [T, 3, 2], first two same-ID and third different-ID

    @property
    def count(self) -> int:
        return self.query.numel()


def consistency_triplets(identities: Tensor, duplicate_groups: Tensor, *,
                         split: str | None) -> ConsistencyTriplets:
    """Use distinct representatives and reserve an out-of-enrollment query.

    Metadata aligns with EpisodeBatch.sample_indices. All indices returned are
    local to the unique embedding tensor and never cross into other splits.
    """
    if split != "train":
        raise ValueError("Consistency triplets must come from the training split")
    if identities.ndim != 1 or identities.shape != duplicate_groups.shape:
        raise ValueError("Expected aligned identity and duplicate-group vectors")
    pools = {}
    groups = duplicate_groups.tolist()
    for index, (identity, group) in enumerate(zip(identities.tolist(), groups)):
        pools.setdefault(identity, {}).setdefault(group, index)
    queries, enrollments = [], []
    identities_in_batch = list(pools)
    for offset, identity in enumerate(identities_in_batch):
        same = list(pools[identity].values())
        if len(same) < 4:
            continue
        excluded = {groups[row] for row in same[:5]}
        for other in identities_in_batch[offset + 1:] + identities_in_batch[:offset]:
            negative = [row for group, row in pools[other].items() if group not in excluded]
            if len(negative) >= 2:
                queries.append(same[4] if len(same) > 4 else same[0])
                enrollments.append((same[:2], same[2:4], negative[:2]))
                break
    return ConsistencyTriplets(identities.new_tensor(queries, dtype=torch.long),
                               identities.new_tensor(enrollments, dtype=torch.long).reshape(-1, 3, 2))
