"""Covariance mẫu, pooled within-identity và shrinkage cho M2-Learned.

Thuộc pipeline M2-Learned CŨ (trước ITO-Net), chỉ chạy trên dữ liệu tổng hợp; không thuộc Model 2 cuối cùng (V2) và không có trong báo cáo.
"""
import torch


def sample_covariance(y):
    """Covariance mẫu của tập [n, d] (chia cho max(n - 1, 1))."""
    n, dim = y.shape[-2:]
    if n < 1:
        raise ValueError("Empty enrollment")
    centered = y - y.mean(-2, keepdim=True)
    return centered.transpose(-1, -2) @ centered / max(n - 1, 1)


def pooled_within_covariance(y, labels):
    """Sum of within-identity scatter / sum_k(n_k-1), not equal identity weighting."""
    total = y.new_zeros(y.shape[-1], y.shape[-1])
    dof = 0
    for identity in sorted(set(labels)):
        group = y[[i for i, label in enumerate(labels) if label == identity]]
        centered = group - group.mean(0)
        total += centered.T @ centered
        dof += len(group) - 1
    if dof <= 0:
        raise ValueError("No within-identity degrees of freedom")
    return total / dof


def shrink_covariance(sample, prior, weight, epsilon):
    # Prior already has epsilon I. Applying epsilon to sample as well ensures
    # exact equality with prior when weight=0, without double regularization.
    """Trộn covariance mẫu với prior theo trọng số weight (đối xứng hóa trước)."""
    sample = (sample + sample.transpose(-1, -2)) * 0.5
    regularized = sample + epsilon * torch.eye(sample.shape[-1], device=sample.device, dtype=sample.dtype)
    return prior + weight[..., None, None] * (regularized - prior)
