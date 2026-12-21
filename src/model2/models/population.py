"""Nhánh Population của ITO-Net: State Adapter, dictionary, operator và hệ số ridge theo từng ảnh.

Thuộc hướng KHẢO SÁT ITO-Net / ITO-Residual (báo cáo mục 3.4.1 - 3.4.2), không thuộc Model 2 cuối cùng (V2).
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import ridge
from .contracts import SourceStates


class StateAdapter(nn.Module):
    """Ánh xạ embedding 512 chiều sang trạng thái 256 chiều."""
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(512, 256)
        self.norm = nn.LayerNorm(256)
        nn.init.orthogonal_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, embedding: Tensor) -> Tensor:
        if embedding.ndim == 0 or embedding.shape[-1] != 512:
            raise ValueError("Expected embeddings [..., 512]")
        if embedding.dtype != torch.float32:
            raise TypeError("Embeddings must be FP32")
        if not torch.isfinite(embedding).all():
            raise ValueError("Embeddings must be finite")
        return self.norm(self.linear(embedding))


class PopulationDictionary(nn.Module):
    """Dictionary [256, 32] phụ thuộc trạng thái: phần chung V cộng phần điều chỉnh."""
    def __init__(self):
        super().__init__()
        self.v = nn.Parameter(torch.empty(256, 32))
        self.p = nn.Parameter(torch.empty(256, 64))
        self.hidden = nn.Linear(256, 512)
        self.output = nn.Linear(512, 2048)
        nn.init.orthogonal_(self.v)
        nn.init.xavier_uniform_(self.p)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, state: Tensor) -> Tensor:
        coefficients = self.output(F.gelu(self.hidden(state))).unflatten(-1, (64, 32))
        return self.v + self.p @ coefficients


def dictionary_regularizer(dictionary: Tensor) -> Tensor:
    """Phạt dictionary lệch khỏi trực chuẩn: ||D^T D - I||_F^2 / 32."""
    identity = torch.eye(32, device=dictionary.device, dtype=dictionary.dtype)
    return (dictionary.mT @ dictionary - identity).square().sum(dim=(-2, -1)).mean() / 32


class PopulationOperator(nn.Module):
    """Operator [32, 8] phụ thuộc trạng thái, các cột được chuẩn hóa."""
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(256, 256)
        self.output = nn.Linear(256, 256)

    def forward(self, state: Tensor) -> Tensor:
        columns = self.output(F.gelu(self.hidden(state))).unflatten(-1, (32, 8))
        return F.normalize(columns, dim=-2)


@dataclass(frozen=True)
class PopulationCache:
    """Per-image factors stay valid for the lifetime of this forward pass."""

    sources: SourceStates
    dictionary_factor: Tensor  # [U, 32, 32]
    operator_factor: Tensor  # [U, 8, 8]

    def detached(self) -> "PopulationCache":
        return PopulationCache(self.sources.detached(), self.dictionary_factor.detach(),
                               self.operator_factor.detach())


class PopulationEncoder(nn.Module):
    """Gộp State Adapter, dictionary và operator, tính sẵn các nhân tử Cholesky cho từng ảnh."""
    def __init__(self):
        super().__init__()
        self.adapter = StateAdapter()
        self.dictionary = PopulationDictionary()
        self.operator = PopulationOperator()

    def forward(self, embedding: Tensor) -> PopulationCache:
        return self.from_state(self.adapter(embedding))

    def from_state(self, state: Tensor) -> PopulationCache:
        dictionary = self.dictionary(state)
        operator = self.operator(state)
        gram = ridge.dictionary_gram(dictionary)
        return PopulationCache(SourceStates(state, dictionary, operator, gram),
                               ridge.factor_spd(gram), ridge.operator_factor(gram, operator))


@dataclass(frozen=True)
class PopulationRelations:
    """Quan hệ có hướng nguồn -> đích: vector quan hệ, vế phải ridge, chi phí và mặt nạ."""
    relation: Tensor  # [E, N, M, 256]
    rhs: Tensor  # [E, N, M, 32]
    cost: Tensor  # [E, N, M]
    mask: Tensor  # [E, N, M], bool


def population_relations(cache: PopulationCache, source: Tensor, target: Tensor,
                         mask: Tensor) -> PopulationRelations:
    """Compute directed source-to-target costs, with factors reused per source."""
    states = cache.sources
    relation = states.state[target][:, None] - states.state[source][:, :, None]
    relation = relation.masked_fill(~mask[..., None], 0)
    rhs = ridge.dictionary_rhs_many(states.dictionary[source], relation)
    cost = ridge.ridge_cost(cache.operator_factor[source][:, :, None],
                            states.operator[source][:, :, None], rhs, relation, mask)
    return PopulationRelations(relation, rhs, cost, mask)
