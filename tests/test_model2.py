"""Kiểm thử mô hình M2-Learned (pipeline cũ): kích thước, shrinkage, logit cuối và các ablation."""
import pytest
import torch
from torch.nn import functional as F

from model2_learned.identity import IdentityEncoder
from model2_learned.model import M2Learned, VARIANTS
from model2_learned.shrinkage import LearnedShrinkage


def test_identity_dimensions():
    encoder = IdentityEncoder()
    assert encoder(torch.randn(3, 5, 512)).shape == (3, 5, 128)
    assert encoder[0].weight.shape == (256, 512)
    assert encoder[2].weight.shape == (128, 256)


def test_shrinkage_range():
    network = LearnedShrinkage()
    w = network(torch.randn(10, 5), 5)
    assert ((0 < w) & (w < 1)).all()
    assert (network(torch.randn(10, 5), 1) == 0).all()


@pytest.mark.parametrize('n', [1, 2, 3, 5, 10])
def test_zero_weight_zero_variation(pre, data, n):
    model = M2Learned(pre)
    out = model(torch.tensor(data.x[:n]), torch.tensor(data.x[11]), weight_override=0.)
    assert out['delta_raw'].item() == 0
    assert out['delta_V'].item() == 0
    if n == 1:
        ordinary = model(torch.tensor(data.x[:1]), torch.tensor(data.x[11]))
        assert ordinary['w_A'].item() == ordinary['delta_V'].item() == 0


def test_final_logit_and_backward(pre, data):
    model = M2Learned(pre)
    enrollment = torch.tensor(data.x[:5])[None].repeat(2, 1, 1)
    probe = torch.tensor(data.x[[6, 30]])
    out = model(enrollment, probe)
    expected = F.softplus(model.alpha0) * out['s0'] + F.softplus(model.alpha_i) * out['s_I'] + model.bias + out['delta_V']
    torch.testing.assert_close(out['logit'], expected)
    torch.testing.assert_close(out['score'], out['logit'].sigmoid())
    F.binary_cross_entropy_with_logits(out['logit'], torch.tensor([1., 0.])).backward()
    for module in (model.identity, model.shrinkage):
        grads = [p.grad for p in module.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert sum(float(g.square().sum()) for g in grads) > 0
    for p in (model.alpha0, model.alpha_i, model.bias, model.raw_gamma):
        assert p.grad is not None and torch.isfinite(p.grad)
    assert all(not t.requires_grad for t in model.preprocessor.buffers())


@pytest.mark.parametrize('variant', VARIANTS)
def test_ablation_behavior(pre, data, variant):
    model = M2Learned(pre, variant)
    out = model(torch.tensor(data.x[:5]), torch.tensor(data.x[6]))
    assert all(torch.isfinite(v).all() for v in out.values())
    if variant in ('B0', 'B1', 'M2-no-variation'):
        assert out['delta_V'] == 0
    if variant == 'B0':
        torch.testing.assert_close(out['logit'], out['s0'])
    if variant == 'M2-stat':
        torch.testing.assert_close(out['w_A'], torch.tensor(4/9))
    if variant == 'M2-no-identity-MLP':
        torch.testing.assert_close(out['logit'], F.softplus(model.alpha0) * out['s0'] + model.bias + out['delta_V'])
