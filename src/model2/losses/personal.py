"""Loss pha cá nhân của ITO-Net: BCE xác thực, cân bằng theo khoảng cách và nhất quán operator.

Thuộc hướng KHẢO SÁT ITO-Net / ITO-Residual (báo cáo mục 3.4.1 - 3.4.2), không thuộc Model 2 cuối cùng (V2).
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from model2.models import ridge


@dataclass(frozen=True)
class BinConfig:
    """Proposed EMA decay, probability floor and effective bin support."""

    decay: float = 0.99
    probability_floor: float = 0.05
    min_count: float = 2.0


class DistanceBins(nn.Module):
    """Fit quantile edges once on training data, then track EMA label counts."""

    def __init__(self, config: BinConfig = BinConfig()):
        super().__init__()
        if (not 0 <= config.decay < 1 or not 0 < config.probability_floor < 0.5
                or not math.isfinite(config.min_count) or config.min_count <= 0):
            raise ValueError("Invalid distance-bin configuration")
        self.config = config
        self.register_buffer("edges", torch.zeros(15, dtype=torch.float32))
        self.register_buffer("counts", torch.zeros(16, 2, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def update(self, distance: Tensor, labels: Tensor, eligible: Tensor, *,
               split: str, training_authorized: bool) -> None:
        if not self.training or split != "train" or not training_authorized:
            raise PermissionError("Distance bins require authorized training data and training mode")
        distance, labels = distance[eligible], labels[eligible]
        if not distance.numel():
            return
        if (not torch.isfinite(distance).all() or (distance < 0).any()
                or not ((labels == 0) | (labels == 1)).all()):
            raise ValueError("Invalid distance-bin observations")
        if not self.initialized:
            if distance.numel() < 16:
                return
            self.edges.copy_(torch.quantile(distance, torch.arange(1, 16, device=distance.device) / 16))
        index = torch.bucketize(distance, self.edges)
        counts = torch.bincount(2 * index + labels.long(), minlength=32).reshape(16, 2)
        if self.initialized:
            self.counts.lerp_(counts.to(self.counts), 1 - self.config.decay)
        else:
            self.counts.copy_(counts)
            self.initialized.fill_(True)

    @torch.no_grad()
    def example_weights(self, distance: Tensor, labels: Tensor) -> Tensor:
        if not self.initialized:
            return torch.ones_like(distance)
        index = torch.bucketize(distance, self.edges)
        local = self.counts[index]
        global_counts = self.counts.sum(0)
        global_prob = (global_counts + 1) / (global_counts.sum() + 2)
        mass = local.sum(-1, keepdim=True)
        supported = (mass >= self.config.min_count) & (local > 0).all(-1, keepdim=True)
        probabilities = torch.where(supported, local / mass.clamp_min(1e-8), global_prob)
        probability = probabilities.gather(-1, labels.long().unsqueeze(-1)).squeeze(-1)
        floor = self.config.probability_floor
        return 0.5 / probability.clamp(floor, 1 - floor)


@torch.no_grad()
def nearest_distance(relation: Tensor, mask: Tensor) -> Tensor:
    """Khoảng cách quan hệ nhỏ nhất giữa hai tập (bỏ vị trí bị che)."""
    return relation.norm(dim=-1).masked_fill(~mask, torch.inf).amin(dim=(-2, -1))


def consistency_matrix(operator: Tensor) -> Tensor:
    """The 32D ridge operator Q(Z), using the shared FP32 Cholesky solver."""
    dimension = operator.shape[-1]
    eye = torch.eye(dimension, dtype=operator.dtype, device=operator.device)
    factor = ridge.factor_spd(operator.mT @ operator + ridge.MU * eye)
    return operator @ torch.cholesky_solve(operator.mT, factor)


def operator_consistency(operators: Tensor) -> Tensor:
    """Phạt sự khác nhau giữa các operator của cùng danh tính (loss nhất quán)."""
    if not len(operators):
        return operators.sum()
    q1, q2, q3 = consistency_matrix(operators).unbind(dim=1)
    positive = (q1 - q2).square().sum(dim=(-2, -1))
    negative = (q1 - q3).square().sum(dim=(-2, -1))
    return (positive - negative + 0.5).relu().mean()


@dataclass(frozen=True)
class PersonalLosses:
    """Các thành phần loss pha cá nhân: tổng, xác thực, phân biệt, nhất quán."""
    total: Tensor
    verification: Tensor
    discrimination: Tensor
    consistency: Tensor
    eligible_count: int
    triplet_count: int


def personal_loss(full_logit: Tensor, auxiliary_logit: Tensor, labels: Tensor,
                  distance: Tensor, eligible: Tensor, bins: DistanceBins,
                  operators: Tensor) -> PersonalLosses:
    """Tổng loss pha cá nhân từ logit đầy đủ, logit phụ, trọng số bin khoảng cách và operator."""
    verification = F.binary_cross_entropy_with_logits(full_logit, labels)
    weights = bins.example_weights(distance[eligible], labels[eligible])
    discrimination = F.binary_cross_entropy_with_logits(
        auxiliary_logit[eligible], labels[eligible], reduction="none"
    )
    discrimination = (discrimination * weights).sum() / eligible.sum().clamp_min(1)
    consistency = operator_consistency(operators)
    total = verification + 0.5 * discrimination + 0.2 * consistency
    return PersonalLosses(total, verification, discrimination, consistency,
                          int(eligible.sum()), len(operators))
