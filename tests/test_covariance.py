"""Kiểm thử covariance, shrinkage, likelihood và phép chiếu của M2-Learned (pipeline cũ, dữ liệu tổng hợp)."""
import numpy as np
import pytest
import torch

from model2_learned.covariance import sample_covariance, pooled_within_covariance, shrink_covariance
from model2_learned.matching import gaussian_compatibility
from model2_learned.projection import Preprocessor


def test_sample_covariance():
    y = torch.tensor([[1., 2.], [2., 4.], [3., 8.]])
    np.testing.assert_allclose(sample_covariance(y), np.cov(y.numpy(), rowvar=False), rtol=1e-6)
    assert torch.equal(sample_covariance(y[:1]), torch.zeros(2, 2))


def test_pooled_normalization():
    y = torch.tensor([[1.], [3.], [10.], [14.], [18.]])
    # Scatter 2 + 32; degrees of freedom 1 + 2.
    torch.testing.assert_close(pooled_within_covariance(y, ['a', 'a', 'b', 'b', 'b']), torch.tensor([[34/3]]))


@pytest.mark.parametrize('weight', [0., .5, 1.])
def test_shrinkage_spd(pre, weight):
    sample = sample_covariance(torch.randn(2, 64))
    covariance = shrink_covariance(sample, pre.prior, torch.tensor(weight), pre.epsilon)
    assert torch.linalg.eigvalsh(covariance).min() > 0
    if weight == 0:
        assert torch.equal(covariance, pre.prior)


def test_likelihood_and_gradient():
    d = torch.randn(4, dtype=torch.double, requires_grad=True)
    matrix = torch.randn(4, 4, dtype=torch.double, requires_grad=True)
    covariance = matrix @ matrix.T + torch.eye(4, dtype=torch.double)
    score = gaussian_compatibility(d, covariance)
    expected = torch.distributions.MultivariateNormal(torch.zeros(4, dtype=torch.double), covariance).log_prob(d)
    torch.testing.assert_close(score, expected + 2 * np.log(2 * np.pi))
    score.backward()
    assert torch.isfinite(matrix.grad).all() and torch.isfinite(d.grad).all()


def test_projection_dimensions_and_train_mean(data, split, pre):
    x = torch.tensor(data.x)
    assert pre(x).shape == (144, 64)
    train = np.isin(data.identities, split['train'])
    np.testing.assert_allclose(pre.mean.numpy(), data.x[train].mean(0), atol=1e-7)
    assert list(pre.parameters()) == []


def test_no_preprocessing_leakage(data, split, pre):
    from common.dataset import Embeddings
    changed = data.x.copy()
    held_out = ~np.isin(data.identities, split['train'])
    changed[held_out] = np.roll(changed[held_out], 27, axis=1)
    other = Preprocessor().fit(Embeddings(changed, data.identities, data.samples), split)
    for key in ('mean', 'projection', 'prior'):
        assert torch.equal(getattr(pre, key), getattr(other, key))
    assert set(pre.fit_identity_ids) == set(split['train'])
