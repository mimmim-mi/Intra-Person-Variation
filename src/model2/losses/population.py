"""Loss pha population của ITO-Net và chỉ số phát hiện sụp biểu diễn (collapse).

Thuộc hướng KHẢO SÁT ITO-Net / ITO-Residual (báo cáo mục 3.4.1 - 3.4.2), không thuộc Model 2 cuối cùng (V2).
"""

from dataclasses import dataclass
from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from model2.models.contracts import SourceStates
from model2.models.population import dictionary_regularizer


@dataclass(frozen=True)
class PopulationLossConfig:
    """Proposed weights and floors for the PDF regularizer."""

    variance: float = 1.0
    covariance: float = 1.0
    dictionary: float = 1.0
    variance_ratio: float = 1.0
    column_norm: float = 1.0
    standard_deviation_target: float = 1.0
    variance_epsilon: float = 1e-4
    distance_floor: float = 1e-8


@dataclass(frozen=True)
class PopulationLosses:
    """Các thành phần loss population: tổng, BCE, và các regularizer."""
    total: Tensor
    population: Tensor
    verification: Tensor
    regularizer: Tensor
    variance: Tensor
    covariance: Tensor
    dictionary: Tensor
    variance_ratio_penalty: Tensor
    column_norm: Tensor
    within_between_ratio: Tensor


def _mean_valid(values: Tensor, mask: Tensor) -> Tensor:
    """Trung bình trên các vị trí hợp lệ."""
    return values.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def _variance_statistics(state: Tensor, identities: Tensor, config: PopulationLossConfig):
    """Covariance của trạng thái và tỷ lệ phương sai within / total theo danh tính."""
    centered = state - state.mean(0)
    covariance = centered.T @ centered / max(len(state) - 1, 1)
    pairs = torch.triu_indices(len(state), len(state), offset=1, device=state.device)
    same = identities[pairs[0]] == identities[pairs[1]]
    squared = torch.pdist(state).square()
    ratio = _mean_valid(squared, same) / _mean_valid(squared, ~same).clamp_min(config.distance_floor)
    return covariance, ratio


def population_loss(sources: SourceStates, identities: Tensor, score: Tensor, labels: Tensor,
                    same_cost: Tensor, same_mask: Tensor,
                    config: PopulationLossConfig = PopulationLossConfig()) -> PopulationLosses:
    """BCE trên điểm population + regularizer phương sai, hiệp phương sai và chi phí cùng danh tính."""
    covariance, ratio = _variance_statistics(sources.state, identities, config)
    diagonal = covariance.diagonal()
    std = (diagonal + config.variance_epsilon).sqrt()
    variance = (config.standard_deviation_target - std).relu().mean()
    decorrelation = (covariance - diagonal.diag()).square().sum() / covariance.shape[0]
    dictionary = dictionary_regularizer(sources.dictionary)
    ratio_penalty = (0.1 - ratio).relu()
    columns = (sources.operator.norm(dim=-2) - 1).square().mean()
    regularizer = (config.variance * variance + config.covariance * decorrelation
                   + config.dictionary * dictionary + config.variance_ratio * ratio_penalty
                   + config.column_norm * columns)
    population = _mean_valid(same_cost, same_mask)
    verification = F.binary_cross_entropy_with_logits(score, labels)
    total = population + verification + 0.1 * regularizer
    return PopulationLosses(total, population, verification, regularizer, variance,
                            decorrelation, dictionary, ratio_penalty, columns, ratio)


@torch.no_grad()
def collapse_diagnostics(sources: SourceStates, identities: Tensor,
                         config: PopulationLossConfig = PopulationLossConfig()) -> dict[str, Tensor]:
    """Các chỉ số cảnh báo biểu diễn bị sụp (phương sai quá nhỏ, tỷ lệ within quá lớn)."""
    covariance, ratio = _variance_statistics(sources.state, identities, config)
    spectrum = torch.linalg.eigvalsh(covariance).clamp_min(0)
    mass = spectrum.sum()
    probabilities = spectrum / torch.where(mass > 0, mass, 1)
    entropy = -torch.special.xlogy(probabilities, probabilities).sum()
    return dict(effective_rank=torch.where(mass > 0, entropy.exp(), 0),
                mean_std=covariance.diagonal().clamp_min(0).sqrt().mean(),
                within_between_ratio=ratio, dictionary=dictionary_regularizer(sources.dictionary))


@torch.no_grad()
def gradient_norm(parameters: Iterable[nn.Parameter]) -> Tensor:
    """Chuẩn L2 của toàn bộ gradient của một nhóm tham số."""
    norms = [parameter.grad.norm() for parameter in parameters if parameter.grad is not None]
    return torch.stack(norms).norm() if norms else torch.zeros(())
