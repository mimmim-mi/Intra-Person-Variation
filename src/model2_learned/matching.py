import torch


def gaussian_compatibility(d, covariance):
    """Gaussian log density up to a shared constant, using Cholesky solves."""
    chol = torch.linalg.cholesky(covariance)
    solution = torch.cholesky_solve(d.unsqueeze(-1), chol).squeeze(-1)
    quadratic = (d * solution).sum(-1)
    logdet = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    return -0.5 * (quadratic + logdet)


def relative_compatibility(d, personal, prior, n):
    factor = 1 + 1 / n
    return gaussian_compatibility(d, personal * factor) - gaussian_compatibility(d, prior * factor)
