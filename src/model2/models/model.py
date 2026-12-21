"""ITO-Net v2.3: forward và loss cho ba pha huấn luyện (1, 2a, 2b) - báo cáo mục 3.4.1.

Pha 1 (A): học nhánh Population (State Adapter, dictionary, operator, energy).
Pha 2a/2b (B): học bộ nhớ cá nhân (Set Transformer) và personal operator,
cộng một "gain" vào logit population.
Thuộc hướng KHẢO SÁT ITO-Net / ITO-Residual (báo cáo mục 3.4.1 - 3.4.2), không thuộc Model 2 cuối cùng (V2).
"""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from model2.data.triplets import consistency_triplets
from model2.losses.personal import BinConfig, DistanceBins, PersonalLosses, nearest_distance, personal_loss
from model2.losses.population import PopulationLossConfig, PopulationLosses, population_loss

from .contracts import EvidenceStats, SetEvidence
from .evidence import EvidenceConfig, EvidenceEMA, joint_evidence
from .personal import PersonalMemory, PersonalOperator
from .population import PopulationCache, PopulationEncoder, population_relations
from .relation import RelationEncoder, RelationTokens
from .verification import (
    GainTerms,
    PopulationHead,
    PopulationHeadConfig,
    PopulationScore,
    VerificationConfig,
    VerificationHead,
    cross_weights,
    internal_gain,
    normalized_population_cost,
    within_weights,
)

ForwardMode = Literal["population", "full", "p0"]
Phase = Literal["1", "2a", "2b"]


@dataclass(frozen=True)
class ConditionedOperators:
    """Bốn operator cá nhân hóa: A theo A, B theo B, và hai chiều chéo."""
    a_with_a: Tensor
    b_with_b: Tensor
    b_with_a: Tensor
    a_with_b: Tensor


@dataclass(frozen=True)
class ITOOutput:
    """Toàn bộ đầu ra một lượt forward: điểm population, evidence, gain và điểm cuối."""
    population: PopulationScore
    stats: EvidenceStats
    score: Tensor
    sigmoid_score: Tensor
    memory_a: Tensor | None
    memory_b: Tensor | None
    gamma_a: Tensor
    gamma_b: Tensor
    joint: Tensor
    nearest_distance: Tensor
    personal_eligible: Tensor
    gains: GainTerms | None
    operators: ConditionedOperators | None

    @property
    def score0(self) -> Tensor:
        return self.population.score

    @property
    def energy(self) -> Tensor:
        return self.population.energy

    @property
    def evidence_a(self) -> SetEvidence:
        return self.population.evidence_a

    @property
    def evidence_b(self) -> SetEvidence:
        return self.population.evidence_b

    @property
    def cross_gain(self) -> Tensor:
        return self.gains.cross if self.gains is not None else torch.zeros_like(self.score)

    @property
    def within_gain(self) -> Tensor:
        return self.gains.within if self.gains is not None else torch.zeros_like(self.score)


class ITONet(nn.Module):
    """Mạng ITO-Net đầy đủ; set_phase() quyết định khối nào được huấn luyện."""
    def __init__(self, *, evidence_config: EvidenceConfig = EvidenceConfig(),
                 population_head_config: PopulationHeadConfig = PopulationHeadConfig(),
                 verification_config: VerificationConfig = VerificationConfig(),
                 bin_config: BinConfig = BinConfig(),
                 population_loss_config: PopulationLossConfig = PopulationLossConfig()):
        super().__init__()
        self.population = PopulationEncoder()
        self.population_head = PopulationHead(population_head_config)
        self.relation = RelationEncoder()
        self.memory = PersonalMemory()
        self.personal_operator = PersonalOperator()
        self.verification_head = VerificationHead(verification_config)
        self.evidence_ema = EvidenceEMA(evidence_config)
        self.distance_bins = DistanceBins(bin_config)
        self.population_loss_config = population_loss_config
        self.phase: Phase = "2b"

    def blocks(self) -> tuple[tuple[nn.Module, ...], tuple[nn.Module, ...]]:
        return ((self.population, self.population_head),
                (self.relation, self.memory, self.personal_operator, self.verification_head))

    def set_phase(self, phase: Phase) -> None:
        if phase not in ("1", "2a", "2b"):
            raise ValueError("Expected phase 1, 2a or 2b")
        self.phase = phase
        a, b = self.blocks()
        for modules, enabled in ((a, phase != "2a"), (b, phase != "1")):
            for module in modules:
                module.requires_grad_(enabled)
                for parameter in module.parameters():
                    if not enabled:
                        parameter.grad = None
        self.train(self.training)

    def train(self, mode: bool = True) -> "ITONet":
        super().train(mode)
        a, b = self.blocks()
        if mode and self.phase in ("1", "2a"):
            for module in (a if self.phase == "2a" else b):
                module.eval()
        return self

    def _encode_memory(self, cache: PopulationCache, indices: Tensor, mask: Tensor,
                       evidence: SetEvidence, stats: EvidenceStats) -> tuple[RelationTokens, Tensor]:
        relations = self.relation.encode_set(cache, indices, mask, evidence, stats)
        memory = self.memory(relations.tokens, relations.weights, relations.mask, gamma=relations.gamma)
        return relations, memory

    @staticmethod
    def _override(memory: Tensor, override: Tensor | None) -> Tensor:
        if override is None:
            return memory
        if (override.shape != memory.shape or override.dtype != memory.dtype
                or override.device != memory.device or not torch.isfinite(override).all()):
            raise ValueError("Memory override must match the finite [E, 4, 128] memory")
        return override.detach()

    def forward(self, embeddings: Tensor, a: Tensor, b: Tensor, a_mask: Tensor, b_mask: Tensor,
                *, mode: ForwardMode | None = None, cached_state: Tensor | None = None,
                memory_a_override: Tensor | None = None,
                memory_b_override: Tensor | None = None) -> ITOOutput:
        """Forward cho lô episode: embedding [U,512], chỉ số A [E,5], B [E,3] và mặt nạ; mode population / p0 / full."""
        if mode is None:
            mode = "population" if self.phase == "1" else "full"
        if mode not in ("population", "full", "p0"):
            raise ValueError("Invalid forward mode")
        if mode != "full" and (memory_a_override is not None or memory_b_override is not None):
            raise ValueError("Memory override requires full personalization")
        if embeddings.ndim != 2 or embeddings.shape[-1] != 512 or not len(embeddings):
            raise ValueError("Expected nonempty embeddings [U, 512]")
        if embeddings.dtype != torch.float32:
            raise TypeError("Embeddings must be FP32")
        norms = embeddings.norm(dim=-1, keepdim=True)
        if not torch.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("Embeddings must have finite nonzero norms")
        for indices, mask in ((a, a_mask), (b, b_mask)):
            if (indices.ndim != 2 or indices.shape != mask.shape or indices.dtype != torch.long
                    or mask.dtype != torch.bool or indices.device != embeddings.device
                    or mask.device != embeddings.device):
                raise ValueError("Expected aligned int64 indices and bool masks [E, N]")
            if ((indices[mask] < 0) | (indices[mask] >= len(embeddings))).any():
                raise ValueError("Valid episode index outside embedding batch")
        if len(a) != len(b) or not len(a):
            raise ValueError("Expected aligned, nonempty episode batches")
        a, b = a.masked_fill(~a_mask, 0), b.masked_fill(~b_mask, 0)
        if cached_state is None:
            cache = self.population(embeddings / norms)
        else:
            if (self.phase != "2a" or cached_state.shape != (len(embeddings), 256)
                    or cached_state.dtype != torch.float32 or cached_state.device != embeddings.device
                    or cached_state.requires_grad or not torch.isfinite(cached_state).all()):
                raise ValueError("Cached adapter states require frozen phase 2a and finite FP32 rows")
            cache = self.population.from_state(cached_state)
        stats = self.evidence_ema.snapshot()
        population = self.population_head(cache, a, b, a_mask, b_mask, stats)
        distance = nearest_distance(population.a_to_b.relation, population.mask)
        eligible = (a_mask.sum(-1) >= 2) & (b_mask.sum(-1) >= 2)
        joint = joint_evidence(population.evidence_a, population.evidence_b)
        if mode != "full":
            zero = torch.zeros_like(population.score)
            # P0 is the exact gamma=0 shortcut at this checkpoint.
            return ITOOutput(population, stats, population.score, population.score.sigmoid(),
                             None, None, zero, zero, joint, distance, eligible, None, None)

        gains, ma, mb, gamma_a, gamma_b, operators = self._personal_gains(
            population, a, b, a_mask, b_mask, stats, memory_a_override, memory_b_override
        )
        scores = self.verification_head(population.score, gains.cross, gains.within, joint)
        return ITOOutput(population, stats, scores.logit, scores.logit.sigmoid(), ma, mb,
                         gamma_a, gamma_b, joint, distance, eligible, gains, operators)

    def _personal_gains(self, population, a, b, a_mask, b_mask, stats,
                        memory_a_override, memory_b_override):
        cache = population.cache
        ta, ma = self._encode_memory(cache, a, a_mask, population.evidence_a, stats)
        tb, mb = self._encode_memory(cache, b, b_mask, population.evidence_b, stats)
        ma, mb = self._override(ma, memory_a_override), self._override(mb, memory_b_override)
        source = cache.sources.detached()
        state_a, state_b = source.state[a], source.state[b]
        zeta_a, zeta_b = source.operator[a], source.operator[b]
        gram_a, gram_b = source.gram[a], source.gram[b]
        op = self.personal_operator
        operators = ConditionedOperators(
            op(state_a, ma, zeta_a, ta.gamma), op(state_b, mb, zeta_b, tb.gamma),
            op(state_b, ma, zeta_b, ta.gamma), op(state_a, mb, zeta_a, tb.gamma),
        )
        ab = internal_gain(population.a_to_b, gram_a, operators.a_with_a, stats)
        ba = internal_gain(population.b_to_a, gram_b, operators.b_with_b, stats)
        within_ab = internal_gain(tb.pairs, gram_b, operators.b_with_a, stats)
        within_ba = internal_gain(ta.pairs, gram_a, operators.a_with_b, stats)
        p = cross_weights(population, self.population_head.temperature)
        wa = within_weights(ta.pairs, population.evidence_a, stats)
        wb = within_weights(tb.pairs, population.evidence_b, stats)
        t_ab, t_ba = (p * ab).sum((-2, -1)), (p.mT * ba).sum((-2, -1))
        t_in_ab, t_in_ba = (wb * within_ab).sum((-2, -1)), (wa * within_ba).sum((-2, -1))
        cross = ta.gamma * t_ab + tb.gamma * t_ba
        within = 0.5 * (t_in_ab + t_in_ba)
        gains = GainTerms(cross, within, t_ab, t_ba, t_in_ab, t_in_ba, ab, ba,
                          within_ab, within_ba, p, wa, wb)
        return gains, ma, mb, ta.gamma, tb.gamma, operators

    def loss_a(self, output: ITOOutput, labels: Tensor, identities: Tensor) -> PopulationLosses:
        """Loss pha 1 (population): BCE trên điểm population + các regularizer chống sụp biểu diễn."""
        cache = output.population.cache
        if identities.shape != cache.sources.state.shape[:1]:
            raise ValueError("Identity metadata must align with unique images")
        pools = {}
        for index, identity in enumerate(identities.tolist()):
            pools.setdefault(identity, []).append(index)
        rows = [identities.new_tensor(indices, dtype=torch.long) for indices in pools.values()]
        group = pad_sequence(rows, batch_first=True, padding_value=-1)
        valid = group >= 0
        mask = valid[..., None] & valid[:, None] & ~torch.eye(group.shape[-1], dtype=torch.bool, device=group.device)
        group = group.masked_fill(~valid, 0)
        pairs = population_relations(cache, group, group, mask)
        return population_loss(cache.sources, identities, output.score0, labels,
                               normalized_population_cost(pairs, output.stats), mask,
                               self.population_loss_config)

    def consistency_operators(self, output: ITOOutput, identities: Tensor,
                              duplicate_groups: Tensor, *, split: str | None) -> Tensor:
        cache = output.population.cache.detached()
        source = cache.sources
        if not self.training:
            raise ValueError("Consistency operators require training mode")
        if identities.shape != source.state.shape[:1]:
            raise ValueError("Identity metadata must align with unique images")
        triplets = consistency_triplets(identities, duplicate_groups, split=split)
        if not triplets.count:
            return source.state.new_empty((0, 3, 32, 8))
        indices = triplets.enrollment.flatten(0, 1)
        mask = torch.ones_like(indices, dtype=torch.bool)
        evidence = self.population_head.evidence(source.state[indices], mask, output.stats)
        encoded, memory = self._encode_memory(cache, indices, mask, evidence, output.stats)
        usable = (encoded.gamma.reshape(-1, 3) > 0).all(-1)
        # All three memory conditions for a triplet see exactly this same query.
        query = triplets.query[usable, None].expand(-1, 3)
        memory = memory.reshape(-1, 3, 4, 128)[usable]
        gamma = encoded.gamma.reshape(-1, 3)[usable]
        return self.personal_operator(source.state[query], memory, source.operator[query], gamma)

    def loss_b(self, output: ITOOutput, labels: Tensor, *,
               identities: Tensor | None = None, duplicate_groups: Tensor | None = None,
               split: str | None = None) -> PersonalLosses:
        """Loss pha 2 (personal): BCE có cân bằng theo khoảng cách + loss nhất quán operator."""
        if output.gains is None:
            raise ValueError("Personal loss requires full personalization")
        if (identities is None) != (duplicate_groups is None):
            raise ValueError("Consistency loss requires both identity and duplicate-group metadata")
        operators = output.score.new_empty((0, 3, 32, 8))
        if identities is not None:
            operators = self.consistency_operators(output, identities, duplicate_groups, split=split)
        auxiliary = self.verification_head.personal_logit(output.within_gain, output.joint)
        return personal_loss(output.score, auxiliary, labels, output.nearest_distance,
                             output.personal_eligible, self.distance_bins, operators)
