"""Kiểm thử bộ giải ridge Cholesky: khớp tham chiếu FP64, mặt nạ, gradient, jitter và kiểm tra kiểu."""
import numpy as np
import pytest
import torch

from model2.models import ridge


def inputs():
    rng = torch.Generator().manual_seed(23)
    g = torch.randn(2, 256, 32, generator=rng) * 0.1
    g[0, :, 1] = g[0, :, 0]  # Rank deficient.
    z = torch.randn(2, 32, 8, generator=rng) * 0.1
    r = torch.randn(2, 3, 256, generator=rng)
    return g, z, r


def direct(g, z, r):
    g, z, r = (x.double() for x in (g, z, r))
    target = torch.cat((r, r.new_zeros(2, 3, 40)), dim=-1)
    design = torch.cat((g @ z, ridge.LAMBDA ** 0.5 * z,
                        ridge.MU ** 0.5 * torch.eye(8, dtype=r.dtype).expand(2, 8, 8)), dim=1)
    solution = torch.linalg.lstsq(design[:, None], target.unsqueeze(-1)).solution
    residual = target.unsqueeze(-1) - design[:, None] @ solution
    return residual.square().sum((-1, -2))


def solve(g, z, r, mask=None):
    gram = ridge.dictionary_gram(g)
    rhs = ridge.dictionary_rhs(g[:, None], r)
    kappa = ridge.coefficients(ridge.factor_spd(gram)[:, None], rhs, mask)
    factor = ridge.operator_factor(gram, z)
    cost = ridge.ridge_cost(factor[:, None], z[:, None], rhs, r, mask)
    return kappa, cost


def test_ridge_batched_reference_and_bounds():
    g, z, r = inputs()
    kappa, cost = solve(g, z, r)
    b = g.double().mT @ g.double() + ridge.LAMBDA * torch.eye(32, dtype=torch.float64)
    expected_k = torch.linalg.solve(b[:, None], g.double()[:, None].mT @ r.double().unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(kappa.double(), expected_k, atol=3e-6, rtol=3e-6)
    expected = direct(g, z, r)
    torch.testing.assert_close(cost.double(), expected, atol=4e-5, rtol=3e-7)
    print("ridge max absolute cost error FP32/FP64:", (cost - expected).abs().max().item())
    print("ridge max absolute kappa error FP32/FP64:", (kappa - expected_k).abs().max().item())
    assert ((0 <= cost) & (cost <= r.square().sum(-1))).all()


def test_zero_and_mask():
    g, z, r = inputs()
    r[0, 0] = 0
    mask = torch.tensor([[True, False, True], [False, True, True]])
    r.requires_grad_()
    k, c = solve(g, z, r, mask)
    assert c[0, 0] == 0 and k[0, 0].count_nonzero() == 0
    assert c[~mask].count_nonzero() == k[~mask].count_nonzero() == 0
    c.sum().backward()
    assert r.grad[~mask].count_nonzero() == 0


def test_gradients_match_fp64_reference():
    g, z, r = (x.requires_grad_() for x in inputs())
    actual = torch.autograd.grad(solve(g, z, r)[1].sum(), (g, z, r))
    expected = torch.autograd.grad(direct(g, z, r).sum(), (g, z, r))
    for a, e in zip(actual, expected):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, e, atol=2e-5, rtol=2e-5)


def test_jitter_and_failures(caplog):
    matrix = torch.stack((torch.zeros(8, 8), torch.eye(8)))
    result = ridge.factor_spd(matrix)
    assert "jitter" in caplog.text
    torch.testing.assert_close(result[0], torch.eye(8) * np.sqrt(ridge.JITTER))
    torch.testing.assert_close(result[1], torch.eye(8))
    with pytest.raises(RuntimeError, match="after jitter"):
        ridge.factor_spd(-torch.eye(8))
    matrix[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        ridge.factor_spd(matrix)


def test_refuses_invalid_precision_and_cost():
    with pytest.raises(TypeError, match="float32"):
        ridge.factor_spd(torch.eye(8, dtype=torch.float64))
    with pytest.raises(RuntimeError, match="bounds"):
        ridge.ridge_cost(torch.eye(8), torch.ones(32, 8), torch.ones(32), torch.zeros(256))
