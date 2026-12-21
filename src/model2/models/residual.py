"""ITO-Residual v0.1: giữ nguyên cosine ArcFace và chỉ cộng một hiệu chỉnh bị chặn - báo cáo mục 3.4.2.

Điểm = B0 + alpha * tanh(gain), alpha = 0,05. Phép chiếu cố định (không học) thay cho
State Adapter để không làm hỏng biểu diễn ArcFace.
Thuộc hướng KHẢO SÁT ITO-Net / ITO-Residual (báo cáo mục 3.4.1 - 3.4.2), không thuộc Model 2 cuối cùng (V2).
"""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .evidence import EffectiveEvidence, EvidenceEMA, joint_evidence
from .model import ITOOutput, ITONet
from .personal import PersonalMemory, PersonalOperator
from .population import PopulationEncoder, PopulationDictionary, PopulationOperator, dictionary_regularizer
from .relation import RelationEncoder
from .verification import population_energy
from model2.losses.personal import DistanceBins, nearest_distance, personal_loss


@torch.no_grad()
def static_cosine(embeddings, a, b, am, bm):
    """Cosine giữa centroid A và centroid B có mặt nạ - chính là điểm B0."""
    def centroid(indices, mask):
        """Trung bình các embedding hợp lệ theo mặt nạ."""
        return (embeddings[indices.masked_fill(~mask, 0)] * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
    return F.cosine_similarity(centroid(a, am), centroid(b, bm), dim=-1)


class FrozenProjection(nn.Module):
    """Phép chiếu ngẫu nhiên cố định (seed 42), không có tham số học."""
    def __init__(self, seed=42):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        q, r = torch.linalg.qr(torch.randn(512, 256, generator=generator), mode="reduced")
        self.register_buffer("weight", q * torch.sign(r.diagonal()))

    def forward(self, x):
        return x.detach() @ self.weight


class VariationEncoder(PopulationEncoder):
    """PopulationEncoder dùng phép chiếu cố định thay cho State Adapter."""
    def __init__(self, seed):
        nn.Module.__init__(self)
        self.adapter = FrozenProjection(seed)
        self.dictionary = PopulationDictionary()
        self.operator = PopulationOperator()


class VariationEnergy(nn.Module):
    """Năng lượng biến thiên giữa hai tập dựa trên chi phí ridge và evidence."""
    def __init__(self):
        super().__init__()
        self.evidence = EffectiveEvidence()
        self.register_buffer("temperature", torch.tensor(.1))
        self.pseudo_weight = .001

    def forward(self, cache, a, b, am, bm, stats):
        return population_energy(cache, a, b, am, bm, stats, self.evidence, self.temperature, self.pseudo_weight)


@dataclass(frozen=True)
class ResidualOutput(ITOOutput):
    """Đầu ra ITO-Residual: thêm điểm tĩnh B0 và gain."""
    static: torch.Tensor
    gain: torch.Tensor
    correction: torch.Tensor
    logits: torch.Tensor

    @property
    def score0(self):
        return self.static


class ITOResidual(nn.Module):
    """Mô hình ITO-Residual; set_stage() chọn giai đoạn population hoặc personal."""
    _encode_memory = ITONet._encode_memory
    _override = staticmethod(ITONet._override)
    _personal_gains = ITONet._personal_gains
    consistency_operators = ITONet.consistency_operators

    def __init__(self, *, seed=42, alpha=.05):
        super().__init__()
        self.alpha = alpha
        self.population = VariationEncoder(seed)
        self.population_head = VariationEnergy()
        self.evidence_ema = EvidenceEMA()
        self.relation = RelationEncoder()
        self.memory = PersonalMemory()
        self.personal_operator = PersonalOperator()
        initial = math.log(math.expm1(1.))
        self.raw_cross = nn.Parameter(torch.tensor(initial))
        self.raw_within = nn.Parameter(torch.tensor(initial))
        self.personal_scale = nn.Parameter(torch.tensor(1.))
        self.personal_bias = nn.Parameter(torch.tensor(0.))
        self.register_buffer("calibration_scale", torch.tensor(1.))
        self.register_buffer("calibration_bias", torch.tensor(0.))
        self.distance_bins = DistanceBins()

    def set_stage(self, stage):
        if stage not in ("population", "personal"):
            raise ValueError("Unknown residual training stage")
        self.requires_grad_(stage == "personal")
        self.population.requires_grad_(stage == "population")
        for parameter in self.parameters():
            if not parameter.requires_grad:
                parameter.grad = None

    def calibrate(self, static):
        return self.calibration_scale * static + self.calibration_bias

    def forward(self, x, a, b, am, bm, *, mode="full", alpha=None,
                memory_a_override=None, memory_b_override=None):
        if mode not in ("population", "p0", "full"):
            raise ValueError("Invalid residual forward mode")
        if x.dtype != torch.float32 or x.ndim != 2 or x.shape[-1] != 512 or not torch.isfinite(x).all():
            raise ValueError("Expected finite FP32 embeddings [U, 512]")
        if not len(x) or not len(a) or len(a) != len(b):
            raise ValueError("Expected nonempty embeddings and aligned episode batches")
        for ids, mask in ((a, am), (b, bm)):
            if (ids.ndim != 2 or ids.shape != mask.shape or ids.dtype != torch.long
                    or mask.dtype != torch.bool or ids.device != x.device or mask.device != x.device):
                raise ValueError("Expected aligned int64 indices and bool masks [E, N]")
            if not mask.any(-1).all() or ((ids[mask] < 0) | (ids[mask] >= len(x))).any():
                raise ValueError("Invalid valid-image indices")
        static = static_cosine(x, a, b, am, bm)
        a, b = a.masked_fill(~am, 0), b.masked_fill(~bm, 0)
        stats = self.evidence_ema.snapshot()
        population = self.population_head(self.population(x), a, b, am, bm, stats)
        joint = joint_evidence(population.evidence_a, population.evidence_b)
        distance = nearest_distance(population.a_to_b.relation, population.mask)
        eligible = (am.sum(-1) >= 2) & (bm.sum(-1) >= 2)
        ma = mb = gains = operators = None
        ga = gb = gain = torch.zeros_like(static)
        if mode == "full":
            gains, ma, mb, ga, gb, operators = self._personal_gains(
                population, a, b, am, bm, stats, memory_a_override, memory_b_override)
            gain = F.softplus(self.raw_cross) * gains.cross + F.softplus(self.raw_within) * joint * gains.within
        elif memory_a_override is not None or memory_b_override is not None:
            raise ValueError("Memory override requires full mode")
        alpha = self.alpha if alpha is None else alpha
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        correction = alpha * gain.tanh()
        score = static + correction
        logits = self.calibrate(score)
        return ResidualOutput(population, stats, score, logits.sigmoid(), ma, mb, ga, gb, joint,
                              distance, eligible, gains, operators, static, gain, correction, logits)

    def loss_personal(self, output, labels, identities, duplicates):
        operators = self.consistency_operators(output, identities, duplicates, split="train")
        auxiliary = self.personal_scale * output.joint * output.within_gain + self.personal_bias
        return personal_loss(output.logits, auxiliary, labels, output.nearest_distance,
                             output.personal_eligible, self.distance_bins, operators)


def variation_loss(output, labels, *, margin=.02):
    """Loss giai đoạn population: margin giữa chi phí tái tạo genuine và impostor (margin 0,02) + regularizer."""
    population = output.population
    pairs = population.pair_cost.mean(dim=(-2, -1))  # Masked pair costs are zero.
    counts = population.mask.sum(dim=(-2, -1))
    pairs = pairs * (population.mask.shape[-2] * population.mask.shape[-1]) / counts
    same, different = pairs[labels == 1].mean(), pairs[labels == 0].mean()
    dictionary = dictionary_regularizer(population.cache.sources.dictionary)
    operator = population.cache.sources.operator
    eye = torch.eye(8, device=operator.device, dtype=operator.dtype)
    diversity = (operator.mT @ operator - eye).square().sum((-1, -2)).mean() / 8
    separation = (same - different + margin).relu()
    total = same + .25 * separation + .5 * dictionary + .05 * diversity
    return total, dict(genuine=same, impostor=different, margin=separation,
                       dictionary=dictionary, diversity=diversity)
