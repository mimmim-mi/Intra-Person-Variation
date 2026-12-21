"""Điểm xác thực population và các đại lượng trung gian dùng lại cho nhánh cá nhân của ITO-Net.

Thuộc hướng KHẢO SÁT ITO-Net / ITO-Residual (báo cáo mục 3.4.1 - 3.4.2), không thuộc Model 2 cuối cùng (V2).
"""

import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import ridge
from .contracts import EvidenceStats, SetEvidence, VerificationScores
from .evidence import EffectiveEvidence, evidence_scale, relation_weight
from .population import PopulationCache, PopulationRelations, population_relations


def normalized_population_cost(pairs: PopulationRelations, stats: EvidenceStats) -> Tensor:
    """Chi phí ridge chia cho (||r||^2 + epsilon^2) để không phụ thuộc độ lớn quan hệ."""
    epsilon = stats.epsilon_squared.detach()
    squared = pairs.relation.square().sum(-1)
    normalized = (pairs.cost + epsilon * stats.mean_population_cost.detach()) / (squared + epsilon)
    return normalized.masked_fill(~pairs.mask, 0)


@dataclass(frozen=True)
class PopulationHeadConfig:
    """Proposed pseudo-pair weight and initial energy EMA until calibrated."""

    pseudo_weight: float = 1e-3
    initial_mean_energy: float = 0.5


@dataclass(frozen=True)
class PopulationScore:
    """Năng lượng, điểm population và các trọng số cặp."""
    energy: Tensor
    score: Tensor
    pair_cost: Tensor  # Symmetric normalized cost [E, A, B]
    pair_weight: Tensor  # Detached d_ab
    a_to_b: PopulationRelations
    b_to_a: PopulationRelations  # Native [E, B, A] order
    evidence_a: SetEvidence
    evidence_b: SetEvidence
    cache: PopulationCache

    @property
    def mask(self) -> Tensor:
        return self.a_to_b.mask


def population_energy(cache, a, b, a_mask, b_mask, stats, evidence, temperature, pseudo_weight):
    """Shared evidence, normalized ridge costs and stable population energy."""
    if not (a_mask.any(-1) & b_mask.any(-1)).all():
        raise ValueError("Each episode must have at least one valid image per side")
    a = a.masked_fill(~a_mask, 0)
    b = b.masked_fill(~b_mask, 0)
    state = cache.sources.state
    ea = evidence(state[a], a_mask, stats)
    eb = evidence(state[b], b_mask, stats)
    mask = a_mask[..., None] & b_mask[:, None]
    ab = population_relations(cache, a, b, mask)
    ba = population_relations(cache, b, a, mask.mT)
    pair_cost = 0.5 * (normalized_population_cost(ab, stats)
                       + normalized_population_cost(ba, stats).mT)
    weight = (ea.image_weights[..., None] * eb.image_weights[:, None]
              * relation_weight(ab.relation.detach().square().sum(-1), stats))
    tau = temperature
    log_epsilon = math.log(pseudo_weight)
    positive = weight > 0
    log_weight = torch.where(positive, weight, 1).log().masked_fill(~positive, -torch.inf)
    reference = stats.mean_population_cost.detach()
    log_weight = log_weight.flatten(1)
    pseudo_log_weight = pair_cost.new_full((len(a), 1), log_epsilon)
    pseudo_logit = pseudo_log_weight - reference / tau
    log_total = torch.logsumexp(
        torch.cat((log_weight - pair_cost.flatten(1) / tau, pseudo_logit), dim=-1), dim=-1
    )
    log_mass = torch.logsumexp(torch.cat((log_weight, pseudo_log_weight), dim=-1), dim=-1)
    energy = -tau * (log_total - log_mass)
    energy = torch.where(positive.any(dim=(-2, -1)), energy, reference)
    return PopulationScore(energy, -energy, pair_cost, weight, ab, ba, ea, eb, cache)


class PopulationHead(nn.Module):
    """Biến năng lượng population thành logit với nhiệt độ và hệ số chệch học được."""
    def __init__(self, config: PopulationHeadConfig = PopulationHeadConfig()):
        super().__init__()
        if not math.isfinite(config.pseudo_weight) or config.pseudo_weight <= 0:
            raise ValueError("Pseudo-pair weight must be finite and positive")
        if not math.isfinite(config.initial_mean_energy) or config.initial_mean_energy < 0:
            raise ValueError("Initial mean energy must be finite and nonnegative")
        self.config = config
        self.raw_weight = nn.Parameter(torch.tensor(math.log(math.expm1(8))))
        self.raw_temperature = nn.Parameter(torch.tensor(math.log(0.08 / 0.4)))
        self.bias = nn.Parameter(torch.tensor(8 * config.initial_mean_energy, dtype=torch.float32))
        self.register_buffer("bias_calibrated", torch.tensor(False))
        self.size_correction = nn.Sequential(nn.Linear(2, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.size_correction[-1].weight)
        nn.init.zeros_(self.size_correction[-1].bias)
        self.evidence = EffectiveEvidence()

    @property
    def weight(self) -> Tensor:
        return F.softplus(self.raw_weight)

    @property
    def temperature(self) -> Tensor:
        return 0.02 + 0.48 * self.raw_temperature.sigmoid()

    @torch.no_grad()
    def calibrate_bias(self, mean_energy: Tensor) -> None:
        """Initialize once from a warmup EMA of authorized training energies."""
        if not self.training or self.bias_calibrated:
            raise RuntimeError("Bias calibration is allowed once in training mode")
        if mean_energy.ndim != 0 or not torch.isfinite(mean_energy) or mean_energy < 0:
            raise ValueError("Expected a finite nonnegative scalar energy")
        self.bias.copy_(self.weight * mean_energy)
        self.bias_calibrated.fill_(True)

    def forward(self, cache: PopulationCache, a: Tensor, b: Tensor, a_mask: Tensor,
                b_mask: Tensor, stats: EvidenceStats) -> PopulationScore:
        result = population_energy(cache, a, b, a_mask, b_mask, stats, self.evidence,
                                   self.temperature, self.config.pseudo_weight)
        energy, ea, eb = result.energy, result.evidence_a, result.evidence_b
        log_a, log_b = ea.effective_images.log(), eb.effective_images.log()
        size = torch.stack((log_a + log_b, (log_a - log_b).abs()), dim=-1)
        score = -self.weight * energy + self.bias + self.size_correction(size).squeeze(-1)
        return replace(result, score=score)


@dataclass(frozen=True)
class GainTerms:
    """Hai thành phần gain cá nhân: chéo (cross) và nội tập (within)."""
    cross: Tensor
    within: Tensor
    cross_ab: Tensor  # Tcr(A -> B), before gamma
    cross_ba: Tensor
    within_ab: Tensor  # Tin(A -> B), using A memory on B relations
    within_ba: Tensor
    internal_cross_ab: Tensor
    internal_cross_ba: Tensor
    internal_within_ab: Tensor
    internal_within_ba: Tensor
    cross_weights: Tensor
    within_a_weights: Tensor
    within_b_weights: Tensor


def internal_gain(pairs: PopulationRelations, gram: Tensor, operator: Tensor,
                  stats: EvidenceStats) -> Tensor:
    """Mức giảm chi phí khi dùng operator cá nhân thay operator population."""
    relation, rhs = pairs.relation.detach(), pairs.rhs.detach()
    factor = ridge.operator_factor(gram.detach(), operator)
    personal = ridge.ridge_cost(factor.unsqueeze(-3), operator.unsqueeze(-3),
                               rhs, relation, pairs.mask)
    return (pairs.cost.detach() - personal) / (relation.square().sum(-1) + stats.epsilon_squared.detach())


@torch.no_grad()
def cross_weights(population: PopulationScore, temperature: Tensor) -> Tensor:
    """Trọng số cho các cặp chéo A-B theo điểm population."""
    weight = population.pair_weight
    positive = (weight > 0) & population.mask
    logits = torch.where(positive, weight, 1).log() - population.pair_cost / temperature
    logits = logits.masked_fill(~positive, -torch.inf).flatten(1)
    valid = positive.flatten(1).any(-1, keepdim=True)
    logits = torch.where(valid, logits, 0)
    return logits.softmax(-1).masked_fill(~positive.flatten(1), 0).reshape_as(weight)


@torch.no_grad()
def within_weights(pairs: PopulationRelations, evidence: SetEvidence,
                   stats: EvidenceStats) -> Tensor:
    """Trọng số cho các cặp trong cùng tập theo evidence."""
    u = evidence.image_weights
    weight = u[..., None] * u[:, None] * relation_weight(pairs.relation.square().sum(-1), stats)
    weight = weight.masked_fill(~pairs.mask, 0)
    mass = weight.sum(dim=(-2, -1), keepdim=True)
    return weight / torch.where(mass > 0, mass, 1)


@dataclass(frozen=True)
class VerificationConfig:
    """Proposed initial values for the two auxiliary scalars."""

    personal_scale: float = 1.0
    personal_bias: float = 0.0


class VerificationHead(nn.Module):
    """Kết hợp logit population với gain cá nhân thành logit cuối."""
    def __init__(self, config: VerificationConfig = VerificationConfig()):
        super().__init__()
        if not all(map(math.isfinite, (config.personal_scale, config.personal_bias))):
            raise ValueError("Auxiliary head initial values must be finite")
        initial = math.log(math.expm1(1))
        self.raw_cross_weight = nn.Parameter(torch.tensor(initial, dtype=torch.float32))
        self.raw_within_weight = nn.Parameter(torch.tensor(initial, dtype=torch.float32))
        self.personal_scale = nn.Parameter(torch.tensor(config.personal_scale, dtype=torch.float32))
        self.personal_bias = nn.Parameter(torch.tensor(config.personal_bias, dtype=torch.float32))

    def forward(self, population_logit: Tensor, cross_gain: Tensor,
                within_gain: Tensor, joint_evidence: Tensor) -> VerificationScores:
        gain = (F.softplus(self.raw_cross_weight) * cross_gain
                + F.softplus(self.raw_within_weight) * evidence_scale(joint_evidence.detach()) * within_gain)
        return VerificationScores(population_logit.detach(), population_logit.detach() + gain,
                                  cross_gain, within_gain)

    def personal_logit(self, within_gain: Tensor, joint: Tensor) -> Tensor:
        return self.personal_scale * evidence_scale(joint.detach()) * within_gain + self.personal_bias
