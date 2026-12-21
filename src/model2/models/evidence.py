"""Trọng số evidence (tách khỏi gradient) và thống kê EMA chỉ cập nhật trên train của ITO-Net.

Ý tưởng giống effective evidence của V2 (ảnh càng giống nhau càng ít "bằng chứng"),
nhưng tính trong không gian trạng thái học được và có bandwidth cập nhật theo EMA.
Thuộc hướng KHẢO SÁT ITO-Net / ITO-Residual (báo cáo mục 3.4.1 - 3.4.2), không thuộc Model 2 cuối cùng (V2).
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .contracts import EvidenceStats, SetEvidence


@dataclass(frozen=True)
class EvidenceConfig:
    """Proposed values except the specified bandwidth decay and epsilon scale."""

    epsilon_decay: float = 0.99
    population_decay: float = 0.99
    log_distance_decay: float = 0.99
    initial_bandwidth: float = 1.0
    initial_epsilon_squared: float = 1.0
    initial_population_cost: float = 0.5
    initial_log_distance: float = 1.0
    positive_floor: float = 1e-8


class EvidenceEMA(nn.Module):
    """Trainer owns this module. Forward consumers use an independent snapshot."""

    def __init__(self, config: EvidenceConfig = EvidenceConfig()):
        super().__init__()
        self.config = config
        for name in ("bandwidth", "epsilon_squared", "population_cost", "log_distance"):
            value = getattr(config, f"initial_{name}")
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Initial EMA values must be finite and positive")
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))
        for decay in (config.epsilon_decay, config.population_decay, config.log_distance_decay):
            if not 0 <= decay < 1:
                raise ValueError("EMA decay must be in [0, 1)")
        if not math.isfinite(config.positive_floor) or config.positive_floor <= 0:
            raise ValueError("EMA floor must be finite and positive")

    def snapshot(self) -> EvidenceStats:
        return EvidenceStats(*(value.detach().clone() for value in (
            self.bandwidth, self.epsilon_squared, self.population_cost, self.log_distance
        )))

    @torch.no_grad()
    def update(self, *, split: str, training_authorized: bool, same_squared: Tensor,
               different_population: Tensor, relation_squared: Tensor) -> None:
        """Use valid pairs only and population costs computed from the previous snapshot.

        relation_squared contains valid same-identity distances used by the encoder.
        Empty inputs leave their corresponding statistics unchanged.
        """
        if not self.training or split != "train" or not training_authorized:
            raise PermissionError("Evidence EMA updates require authorized training data and training mode")
        for value in (same_squared, different_population, relation_squared):
            if value.dtype != torch.float32 or not torch.isfinite(value).all() or (value < 0).any():
                raise ValueError("Expected finite nonnegative FP32 EMA observations")
        config = self.config
        floor = config.positive_floor
        if same_squared.numel():
            bandwidth = torch.quantile(same_squared.sqrt().flatten(), 0.1)
            self.bandwidth.lerp_(bandwidth.clamp_min(floor), 0.01)
            self.epsilon_squared.lerp_((0.1 * same_squared.mean()).clamp_min(floor),
                                       1 - config.epsilon_decay)
        if different_population.numel():
            self.population_cost.lerp_(different_population.mean().clamp_min(floor),
                                       1 - config.population_decay)
        if relation_squared.numel():
            log_distance = (relation_squared + self.epsilon_squared).log().mean()
            self.log_distance.lerp_(log_distance, 1 - config.log_distance_decay)


def evidence_scale(effective: Tensor) -> Tensor:
    """Hệ số co theo evidence: e / (e + 2), tiến về 1 khi tập có nhiều bằng chứng."""
    return effective / (effective + 2)


@torch.no_grad()
def relation_weight(squared: Tensor, stats: EvidenceStats) -> Tensor:
    """Trọng số của một quan hệ theo độ lớn: r^2 / (r^2 + epsilon^2)."""
    return squared / (squared + stats.epsilon_squared)


@torch.no_grad()
def joint_evidence(a: SetEvidence, b: SetEvidence) -> Tensor:
    """Evidence chung của hai tập (kết hợp số quan hệ hiệu dụng của A và B)."""
    x, y = a.effective_relations, b.effective_relations
    larger = torch.maximum(x, y)
    smaller = torch.minimum(x, y)
    safe_larger = torch.where(larger > 0, larger, 1)
    return smaller / (1 + smaller / safe_larger)


class EffectiveEvidence(nn.Module):
    """Tính trọng số ảnh và số ảnh / quan hệ hiệu dụng của một tập (không lan truyền gradient)."""
    @torch.no_grad()
    def forward(self, states: Tensor, mask: Tensor, stats: EvidenceStats) -> SetEvidence:
        states = states.masked_fill(~mask[..., None], 0)
        if not torch.isfinite(states).all():
            raise ValueError("Valid evidence states must be finite")
        difference = states.unsqueeze(-2) - states.unsqueeze(-3)
        squared = difference.square().sum(-1)
        # Scaling before squaring avoids underflow of h² at very small bandwidths.
        similarity = (-0.5 * (squared.sqrt() / stats.bandwidth).square()).exp()
        valid = mask.unsqueeze(-1) & mask.unsqueeze(-2)
        density = similarity.masked_fill(~valid, 0).sum(-1)
        weights = density.clamp_min(1).reciprocal().masked_fill(~mask, 0)
        effective_images = weights.sum(-1)
        count = mask.sum(-1)
        effective_images = torch.where(count > 0, effective_images.clamp_min(1), 0)
        effective_images = torch.minimum(effective_images, count)
        # The exact mathematical value for duplicate-only sets is one.
        distinct = ((squared > 0) & valid).any(dim=(-2, -1))
        effective_images = torch.where((count > 0) & ~distinct, 1, effective_images)
        effective_relations = (effective_images - 1).clamp_min(0)
        return SetEvidence(weights, effective_images, effective_relations, evidence_scale(effective_relations))
