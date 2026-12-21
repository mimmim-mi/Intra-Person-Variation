"""Điểm tương thích Gaussian (tuyệt đối và tương đối) cho M2-Learned.

Thuộc pipeline M2-Learned CŨ (trước ITO-Net), chỉ chạy trên dữ liệu tổng hợp; không thuộc Model 2 cuối cùng (V2) và không có trong báo cáo.
"""
import torch


def gaussian_compatibility(d, covariance):
    """Gaussian log density up to a shared constant, using Cholesky solves."""
    chol = torch.linalg.cholesky(covariance)
    solution = torch.cholesky_solve(d.unsqueeze(-1), chol).squeeze(-1)
    quadratic = (d * solution).sum(-1)
    logdet = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    return -0.5 * (quadratic + logdet)


def relative_compatibility(d, personal, prior, n):
    """Log-density dưới covariance cá nhân trừ log-density dưới covariance prior."""
    factor = 1 + 1 / n
    return gaussian_compatibility(d, personal * factor) - gaussian_compatibility(d, prior * factor)
