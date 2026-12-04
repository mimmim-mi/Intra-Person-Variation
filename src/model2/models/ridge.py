"""Differentiable FP32 Cholesky solves shared by population and personal ridge."""

import logging
from contextvars import ContextVar

import torch
from torch import Tensor

LAMBDA = MU = 0.05
JITTER = 1e-6
logger = logging.getLogger(__name__)
factor_observer = ContextVar("ridge_factor_observer", default=None)


def _check(name: str, value: Tensor) -> None:
    if value.dtype != torch.float32:
        raise TypeError(f"{name} must be float32")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} contains NaN or Inf")


def _eye(value: Tensor) -> Tensor:
    return torch.eye(value.shape[-1], dtype=value.dtype, device=value.device)


def dictionary_gram(dictionary: Tensor) -> Tensor:
    _check("dictionary", dictionary)
    gram = dictionary.mT @ dictionary
    return gram + LAMBDA * _eye(gram)


def dictionary_rhs(dictionary: Tensor, relation: Tensor) -> Tensor:
    _check("dictionary", dictionary)
    _check("relation", relation)
    return (dictionary.mT @ relation.unsqueeze(-1)).squeeze(-1)


def dictionary_rhs_many(dictionary: Tensor, relations: Tensor) -> Tensor:
    """Project all target relations together without expanding the dictionary."""
    _check("dictionary", dictionary)
    _check("relation", relations)
    return (dictionary.mT @ relations.mT).mT


def factor_spd(matrix: Tensor, *, kind: str = "generic") -> Tensor:
    _check("matrix", matrix)
    factor, info = torch.linalg.cholesky_ex(matrix)
    failures = info != 0
    if (info != 0).any():
        failed = info != 0
        logger.warning("Retrying Cholesky with jitter %g for %d matrices", JITTER, failed.sum().item())
        # Re-factor as one batch so backward never traverses a failed factor.
        factor, info = torch.linalg.cholesky_ex(matrix + failed[..., None, None] * JITTER * _eye(matrix))
        if (info != 0).any():
            raise RuntimeError("Cholesky failed after jitter")
    _check("Cholesky factor", factor)
    if (observer := factor_observer.get()) is not None:
        observer(factor.detach(), failures, kind)
    return factor


def operator_factor(gram: Tensor, operator: Tensor) -> Tensor:
    _check("gram", gram)
    _check("operator", operator)
    normal = operator.mT @ gram @ operator
    return factor_spd((normal + normal.mT) * 0.5 + MU * _eye(normal), kind="operator")


def _masked(value: Tensor, mask: Tensor | None) -> Tensor:
    if mask is None:
        return value
    if mask.dtype != torch.bool:
        raise TypeError("mask must be bool")
    return value.masked_fill(~mask.unsqueeze(-1), 0)


def coefficients(factor: Tensor, rhs: Tensor, mask: Tensor | None = None) -> Tensor:
    _check("factor", factor)
    _check("rhs", rhs)
    result = torch.cholesky_solve(_masked(rhs, mask).unsqueeze(-1), factor).squeeze(-1)
    _check("coefficients", result)
    return result


def ridge_cost(factor: Tensor, operator: Tensor, rhs: Tensor,
               relation: Tensor, mask: Tensor | None = None) -> Tensor:
    _check("operator", operator)
    _check("rhs", rhs)
    _check("relation", relation)
    projected = (operator.mT @ _masked(rhs, mask).unsqueeze(-1)).squeeze(-1)
    delta = coefficients(factor, projected)
    norm_squared = _masked(relation, mask).square().sum(-1)
    cost = norm_squared - (projected * delta).sum(-1)
    _check("cost", cost)
    tolerance = 1e-5 * norm_squared + 1e-7
    if ((cost < -tolerance) | (cost > norm_squared + tolerance)).any():
        raise RuntimeError("Ridge cost violates its mathematical bounds")
    return cost
