"""Mô hình M2-Learned: cosine gốc + cosine danh tính + hiệu chỉnh tương thích biến thiên.

Thuộc pipeline M2-Learned CŨ (trước ITO-Net), chỉ chạy trên dữ liệu tổng hợp; không thuộc Model 2 cuối cùng (V2) và không có trong báo cáo.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .identity import IdentityEncoder
from .shrinkage import LearnedShrinkage, enrollment_features
from .covariance import sample_covariance, shrink_covariance
from .matching import relative_compatibility


VARIANTS = ('B0', 'B1', 'M2-stat', 'M2-learned', 'M2-no-variation', 'M2-no-identity-MLP')


class M2Learned(nn.Module):
    """Mô hình M2-Learned với các biến thể và siêu tham số kappa, lambda_v, gamma."""
    def __init__(self, preprocessor, variant='M2-learned', kappa=5., lambda_v=1., gamma=0.1):
        super().__init__()
        if variant not in VARIANTS or min(kappa, lambda_v, gamma) <= 0:
            raise ValueError("Invalid variant or positive hyperparameters")
        self.preprocessor = preprocessor
        self.variant, self.kappa, self.lambda_v = variant, kappa, lambda_v
        self.identity = IdentityEncoder()
        self.shrinkage = LearnedShrinkage()
        self.alpha0 = nn.Parameter(torch.tensor(0.))
        self.alpha_i = nn.Parameter(torch.tensor(0.))
        self.bias = nn.Parameter(torch.tensor(0.))
        self.raw_gamma = nn.Parameter(torch.log(torch.expm1(torch.tensor(gamma))))

    def forward(self, enrollment, probe, weight_override=None):
        if enrollment.ndim not in (2, 3) or enrollment.shape[-1] != 512 or probe.shape != enrollment.shape[:-2] + (512,):
            raise ValueError("Expected [N,512]/[512] or [B,N,512]/[B,512]")
        n = enrollment.shape[-2]
        if n < 1:
            raise ValueError("N must be >=1")
        s0 = F.cosine_similarity(probe, enrollment.mean(-2), dim=-1)
        si = F.cosine_similarity(self.identity(probe), self.identity(enrollment).mean(-2), dim=-1)
        y, yp = self.preprocessor(enrollment), self.preprocessor(probe)
        sample = sample_covariance(y)
        prior = self.preprocessor.prior
        features = enrollment_features(y, sample, prior)
        w = self.shrinkage(features, n)
        if self.variant == 'M2-stat':
            w = torch.full_like(w, (n - 1) / (n - 1 + self.kappa))
        if weight_override is not None:
            if not 0 <= weight_override <= 1:
                raise ValueError("weight_override must be in [0,1]")
            w = torch.full_like(w, weight_override)
        if n == 1:
            w = torch.zeros_like(w)
        personal = shrink_covariance(sample, prior, w, self.preprocessor.epsilon)
        raw = relative_compatibility(yp - y.mean(-2), personal, prior, n)
        delta = self.lambda_v * torch.tanh(F.softplus(self.raw_gamma) * raw)
        if self.variant in ('B0', 'B1', 'M2-no-variation'):
            delta = torch.zeros_like(delta)
        identity_term = torch.zeros_like(si) if self.variant == 'M2-no-identity-MLP' else F.softplus(self.alpha_i) * si
        logit = F.softplus(self.alpha0) * s0 + identity_term + self.bias + delta
        if self.variant == 'B0':
            # B0 evaluation must rank by raw centroid cosine, not a trained fusion.
            logit = s0
        return dict(s0=s0, s_I=si, w_A=w, delta_raw=raw, delta_V=delta,
                    logit=logit, score=torch.sigmoid(logit))
