import torch
from torch import nn

from .covariance import pooled_within_covariance


class Preprocessor(nn.Module):
    def __init__(self, dim=64, epsilon=1e-4):
        super().__init__()
        if not 1 <= dim <= 512 or epsilon <= 0:
            raise ValueError("Invalid projection dimension or epsilon")
        self.dim, self.epsilon = dim, epsilon
        self.register_buffer('mean', torch.zeros(512))
        self.register_buffer('projection', torch.zeros(512, dim))
        self.register_buffer('prior', torch.eye(dim))
        self.register_buffer('fitted', torch.tensor(False))
        self.fit_identity_ids = []

    @torch.no_grad()
    def fit(self, data, split):
        from common.dataset import validate_split
        validate_split(data, split)
        rows = [i for i, k in enumerate(data.identities) if k in set(split['train'])]
        x = torch.tensor(data.x[rows], dtype=torch.float64)
        if min(len(x) - 1, x.shape[1]) < self.dim:
            raise ValueError("Insufficient train samples for requested PCA dimension")
        mean = x.mean(0)
        _, _, vh = torch.linalg.svd(x - mean, full_matrices=False)
        projection = vh[:self.dim].T
        y = (x - mean) @ projection
        covariance = pooled_within_covariance(y, data.identities[rows].tolist())
        covariance = (covariance + covariance.T) * 0.5 + self.epsilon * torch.eye(self.dim, dtype=x.dtype)
        self.mean.copy_(mean)
        self.projection.copy_(projection)
        self.prior.copy_(covariance)
        self.fitted.fill_(True)
        self.fit_identity_ids = sorted(split['train'])
        return self

    def forward(self, x):
        if not self.fitted:
            raise RuntimeError("Preprocessor must be fit on train identities")
        return (x - self.mean) @ self.projection
