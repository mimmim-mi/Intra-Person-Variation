"""Giao diện tensor FP32 dùng chung giữa các mô-đun ITO-Net.

Ký hiệu shape: U = số ảnh khác nhau trong batch, E = số episode (trial), T = số token.
Thuộc hướng KHẢO SÁT ITO-Net / ITO-Residual (báo cáo mục 3.4.1 - 3.4.2), không thuộc Model 2 cuối cùng (V2).
"""

from dataclasses import dataclass
from typing import Protocol

from torch import Tensor


@dataclass(frozen=True)
class SourceStates:
    """A-owned population tensors, gathered by source index before pairing."""

    state: Tensor  # [U, 256]
    dictionary: Tensor  # [U, 256, 32]
    operator: Tensor  # [U, 32, 8]
    gram: Tensor  # [U, 32, 32]

    def detached(self) -> "SourceStates":
        return SourceStates(*(x.detach() for x in (
            self.state, self.dictionary, self.operator, self.gram
        )))


@dataclass(frozen=True)
class EvidenceStats:
    """Trainer-owned, train-only EMA snapshot, frozen during evaluation."""

    bandwidth: Tensor
    epsilon_squared: Tensor
    mean_population_cost: Tensor
    mean_log_distance: Tensor


@dataclass(frozen=True)
class SetEvidence:
    """Detached weighting statistics over valid images."""

    image_weights: Tensor  # [E, N], zero at padding
    effective_images: Tensor  # [E]
    effective_relations: Tensor  # [E]
    gamma: Tensor  # [E]


@dataclass(frozen=True)
class VerificationScores:
    """Điểm đầu ra của nhánh xác thực: logit population và logit cuối cùng [E]."""
    population_logit: Tensor  # [E]
    logit: Tensor  # [E]
    cross_gain: Tensor  # [E]
    within_gain: Tensor  # [E]


class StateAdapter(Protocol):
    def __call__(self, embedding: Tensor) -> Tensor: ...  # [U,512] -> [U,256]


class PopulationDictionary(Protocol):
    def __call__(self, state: Tensor) -> Tensor: ...  # [...,256,32]


class PopulationOperator(Protocol):
    def __call__(self, state: Tensor) -> Tensor: ...  # [...,32,8]


class EffectiveEvidence(Protocol):
    def __call__(self, states: Tensor, mask: Tensor, stats: EvidenceStats) -> SetEvidence: ...


class RelationEncoder(Protocol):
    def __call__(self, features: Tensor) -> Tensor: ...  # [...,34] -> [...,128]


class PersonalMemory(Protocol):
    def __call__(self, tokens: Tensor, weights: Tensor, mask: Tensor,
                 *, gamma: Tensor | None = None) -> Tensor: ...  # [E,4,128]


class PersonalOperator(Protocol):
    def __call__(self, state: Tensor, memory: Tensor, population: Tensor,
                 gamma: Tensor) -> Tensor: ...  # [...,32,8]


class VerificationHead(Protocol):
    """B consumes detached population logit and detached evidence weights."""

    def __call__(self, population_logit: Tensor, cross_gain: Tensor,
                 within_gain: Tensor, joint_evidence: Tensor) -> VerificationScores: ...


class RidgeSolver(Protocol):
    """Use ordinary broadcasting, inserting axes for relation dimensions.

    Inputs share a FP32 device. Masks are bool with broadcastable leading shape.
    Cache factors only while the associated dictionary/operator is unchanged.
    """

    def dictionary_gram(self, dictionary: Tensor) -> Tensor: ...
    def dictionary_rhs(self, dictionary: Tensor, relation: Tensor) -> Tensor: ...
    def factor_spd(self, matrix: Tensor) -> Tensor: ...
    def operator_factor(self, gram: Tensor, operator: Tensor) -> Tensor: ...
    def coefficients(self, factor: Tensor, rhs: Tensor, mask: Tensor | None = None) -> Tensor: ...
    def ridge_cost(self, factor: Tensor, operator: Tensor, rhs: Tensor,
                   relation: Tensor, mask: Tensor | None = None) -> Tensor: ...
