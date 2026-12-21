"""Token quan hệ có hướng từ trạng thái population (đã tách gradient) và nhân tử ridge.

Thuộc hướng KHẢO SÁT ITO-Net / ITO-Residual (báo cáo mục 3.4.1 - 3.4.2), không thuộc Model 2 cuối cùng (V2).
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import ridge
from .contracts import EvidenceStats, SetEvidence
from .population import PopulationCache, PopulationRelations, population_relations
from .verification import normalized_population_cost


@dataclass(frozen=True)
class RelationTokens:
    """Token quan hệ [E, T, 128], đặc trưng thô [E, T, 34] và trọng số."""
    tokens: Tensor  # [E, T, 128]
    features: Tensor  # [E, T, 34]
    weights: Tensor  # [E, T], mean one on valid tokens
    mask: Tensor  # [E, T]
    gamma: Tensor  # [E], zero when there are no usable relations
    pairs: PopulationRelations  # Detached within-set costs and RHS for personal ridge.


class RelationEncoder(nn.Module):
    """MLP 34 -> 128 mã hóa đặc trưng quan hệ thành token."""
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(34, 128)
        self.output = nn.Linear(128, 128)

    def forward(self, features: Tensor) -> Tensor:
        return self.output(F.gelu(self.hidden(features.detach())))

    def encode_set(self, cache: PopulationCache, indices: Tensor, image_mask: Tensor,
                   evidence: SetEvidence, stats: EvidenceStats) -> RelationTokens:
        """Compute all ordered non-self pairs at the source image's dictionary."""
        cache = cache.detached()
        indices = indices.masked_fill(~image_mask, 0)
        count = indices.shape[-1]
        off_diagonal = ~torch.eye(count, dtype=torch.bool, device=indices.device)
        source, target = off_diagonal.nonzero(as_tuple=True)
        pair_mask = image_mask[..., None] & image_mask[:, None] & off_diagonal
        pairs = population_relations(cache, indices, indices, pair_mask)
        mask = pair_mask[:, source, target]
        rhs = pairs.rhs[:, source, target]
        kappa = ridge.coefficients(cache.dictionary_factor[indices[:, source]], rhs, mask)
        epsilon = stats.epsilon_squared.detach()
        direction = kappa / (kappa.square().sum(-1, keepdim=True) + epsilon).sqrt()
        squared = pairs.relation[:, source, target].square().sum(-1)
        distance = (squared + epsilon).log() - stats.mean_log_distance.detach()
        cost = normalized_population_cost(pairs, stats)[:, source, target]
        features = torch.cat((direction, distance[..., None], cost[..., None]), -1)
        features = features.masked_fill(~mask[..., None], 0)
        if not torch.isfinite(features).all():
            raise ValueError("Nonfinite relation features")
        tokens = self(features).masked_fill(~mask[..., None], 0)
        if not torch.isfinite(tokens).all():
            raise ValueError("Nonfinite relation tokens")
        weight = evidence.image_weights.detach()
        weights = (weight[:, source] * weight[:, target]).masked_fill(~mask, 0)
        mass = weights.sum(-1, keepdim=True)
        weights = weights * mask.sum(-1, keepdim=True) / torch.where(mass > 0, mass, 1)
        gamma = evidence.gamma.detach().masked_fill(~(mass.squeeze(-1) > 0), 0)
        return RelationTokens(tokens, features, weights, mask, gamma, pairs)
