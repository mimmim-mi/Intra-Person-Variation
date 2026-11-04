import torch
from torch import nn


def enrollment_features(y, sample, prior):
    """Five dimensionless features; enrollment only, never probe or image quality.

    log(1+N), log(1+trace(S)/trace(prior)), spectral concentration,
    log(1+max eigenvalue / mean prior variance), mean-centroid SE proxy.
    trace(S)/N estimates centroid MSE under independent enrollment assumptions.
    """
    n, dim = y.shape[-2:]
    eigen = torch.linalg.eigvalsh(sample).clamp_min(0)
    trace = eigen.sum(-1)
    scale = prior.diagonal().sum().clamp_min(1e-12)
    concentration = eigen.square().sum(-1) / trace.square().clamp_min(1e-12)
    return torch.stack((torch.full_like(trace, float(n)).log1p(),
                        (trace / scale).log1p(), concentration,
                        (eigen[..., -1] / (scale / dim)).log1p(),
                        (trace / (n * scale)).log1p()), -1)


class LearnedShrinkage(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, features, n):
        value = self.network(features).squeeze(-1)
        return value * 0 if n == 1 else value
