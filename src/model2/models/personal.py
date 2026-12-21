"""Bộ nhớ cá nhân (Set Transformer có trọng số) và personal operator có chặn biên.

Thuộc hướng KHẢO SÁT ITO-Net / ITO-Residual (báo cáo mục 3.4.1 - 3.4.2), không thuộc Model 2 cuối cùng (V2).
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _key_bias(weights: Tensor, mask: Tensor, queries: int) -> Tensor:
    """Bias attention từ log trọng số ảnh; vị trí bị che nhận -vô cực."""
    log_weight = torch.where(mask, weights, 1).log().masked_fill(~mask, -torch.inf)
    return log_weight.repeat_interleave(4, dim=0)[:, None].expand(-1, queries, -1)


def _feedforward() -> nn.Sequential:
    """Khối MLP 128 -> 256 -> 128 với GELU."""
    return nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128))


class SelfAttentionBlock(nn.Module):
    """Khối self-attention tiền chuẩn hóa có bias theo trọng số evidence."""
    def __init__(self):
        super().__init__()
        self.attention_norm = nn.LayerNorm(128)
        self.attention = nn.MultiheadAttention(128, 4, batch_first=True)
        self.ffn_norm = nn.LayerNorm(128)
        self.ffn = _feedforward()

    def forward(self, token: Tensor, bias: Tensor) -> Tensor:
        normalized = self.attention_norm(token)
        update, _ = self.attention(normalized, normalized, normalized,
                                   attn_mask=bias, need_weights=False)
        token = token + update
        return token + self.ffn(self.ffn_norm(token))


class PoolingAttention(nn.Module):
    """Gộp tập token thành 4 vector bằng attention với 4 seed học được."""
    def __init__(self):
        super().__init__()
        self.seeds = nn.Parameter(torch.empty(4, 128))
        nn.init.xavier_uniform_(self.seeds)
        self.token_norm = nn.LayerNorm(128)
        self.attention = nn.MultiheadAttention(128, 4, batch_first=True)
        self.ffn_norm = nn.LayerNorm(128)
        self.ffn = _feedforward()
        self.output_norm = nn.LayerNorm(128)

    def forward(self, token: Tensor, bias: Tensor) -> Tensor:
        seed = self.seeds.expand(len(token), -1, -1)
        normalized = self.token_norm(token)
        update, _ = self.attention(seed, normalized, normalized, attn_mask=bias, need_weights=False)
        pooled = seed + update
        return self.output_norm(pooled + self.ffn(self.ffn_norm(pooled)))


class PersonalMemory(nn.Module):
    """Bộ nhớ cá nhân: 2 khối self-attention rồi pooling, đầu ra [E, 4, 128]."""
    def __init__(self):
        super().__init__()
        self.sab1 = SelfAttentionBlock()
        self.sab2 = SelfAttentionBlock()
        self.pma = PoolingAttention()

    def forward(self, tokens: Tensor, weights: Tensor, mask: Tensor,
                *, gamma: Tensor | None = None) -> Tensor:
        weights = weights.detach()
        if not torch.isfinite(weights[mask]).all() or (weights[mask] < 0).any():
            raise ValueError("Valid token weights must be finite and nonnegative")
        mask = mask & (weights > 0)
        active = mask.any(-1)
        if gamma is not None:
            active = active & (gamma.detach() > 0)
        result = tokens.new_zeros((len(tokens), 4, 128))
        if not active.any():
            # Keep a zero-gradient path for an all-empty training batch.
            return result + tokens[:, :0].sum()
        token, mask, weights = tokens[active], mask[active], weights[active]
        token = token.masked_fill(~mask[..., None], 0)
        if not torch.isfinite(token).all():
            raise ValueError("Valid tokens must be finite")
        weights = weights.masked_fill(~mask, 0)
        weights = weights * mask.sum(-1, keepdim=True) / weights.sum(-1, keepdim=True)
        bias = _key_bias(weights, mask, token.shape[1])
        token = self.sab1(token, bias)
        token = self.sab2(token, bias)
        result[active] = self.pma(token, _key_bias(weights, mask, 4))
        return result


def bounded_residual(raw: Tensor) -> Tensor:
    # Scale before taking the norm so large finite FP32 inputs retain direction.
    """Chặn độ lớn của phần dư operator để operator cá nhân không đi quá xa operator population."""
    magnitude = raw.detach().abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1)
    scaled = raw / magnitude
    direction_norm = torch.linalg.vector_norm(scaled, dim=(-2, -1), keepdim=True)
    norm = direction_norm * magnitude
    # tanh(norm) / norm rounds to one here in FP32, including at zero.
    small = norm < 1e-4
    denominator = torch.where(small, 1, direction_norm)
    bounded = scaled * (norm.tanh() / denominator)
    return torch.where(small, raw, bounded)


class PersonalOperator(nn.Module):
    """Sinh operator cá nhân [.., 32, 8] từ trạng thái, bộ nhớ và operator population."""
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(768, 512)
        self.output = nn.Linear(512, 256)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, state: Tensor, memory: Tensor, population: Tensor, gamma: Tensor) -> Tensor:
        state, population, gamma = state.detach(), population.detach(), gamma.detach()
        memory = memory.flatten(-2)
        # Set-level memory/gamma broadcast over any additional source axes.
        while memory.ndim < state.ndim:
            memory = memory.unsqueeze(-2)
        while gamma.ndim < state.ndim - 1:
            gamma = gamma.unsqueeze(-1)
        prefix = torch.broadcast_shapes(state.shape[:-1], memory.shape[:-1])
        context = torch.cat((state.expand(*prefix, 256), memory.expand(*prefix, 512)), dim=-1)
        raw = self.output(F.gelu(self.hidden(context))).unflatten(-1, (32, 8))
        return population + gamma[..., None, None] * bounded_residual(raw)
