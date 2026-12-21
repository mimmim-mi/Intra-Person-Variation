"""Kiểm thử T06 của ITO-Net: vế phải ridge, cá nhân hóa trên nhiều ô, và B0 với probe 1 ảnh khớp mô hình cũ."""

import pytest
import torch

from model2.models import ridge
from model2.models.model import ITONet
from model2.eval.protocols import b0_centroid_cosine
from model2_learned.model import M2Learned


def error(a, b):
    absolute = (a - b).abs().max().item()
    relative = (a - b).norm().item() / max(b.norm().item(), 1e-12)
    return absolute, relative


def test_rhs_without_broadcast_matches_value_and_gradient():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        g = torch.randn(2, 4, 256, 32, requires_grad=True)
        r = torch.randn(2, 4, 6, 256, requires_grad=True)
    prior = ridge.dictionary_rhs(g.unsqueeze(-3), r)
    current = ridge.dictionary_rhs_many(g, r)
    torch.testing.assert_close(current, prior, atol=5e-5, rtol=2e-5)
    upstream = torch.linspace(-1., 1., current.numel()).reshape_as(current)
    gradients = torch.autograd.grad(current, (g, r), upstream, retain_graph=True)
    previous = torch.autograd.grad(prior, (g, r), upstream)
    print("RHS value / G gradient / relation gradient (max abs, relative L2):",
          error(current, prior), *(error(a, b) for a, b in zip(gradients, previous)))
    for actual, expected in zip(gradients, previous):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_mixed_cells_active_personalization_and_numerical_edges():
    original_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)
            _stress()
    finally:
        torch.set_num_threads(original_threads)


def _stress():
    model = ITONet().eval()
    with torch.no_grad():
        model.population.dictionary.v[:, 1].copy_(model.population.dictionary.v[:, 0] + 1e-7)
        model.population.adapter.norm.weight.fill_(12)
        model.personal_operator.output.weight.normal_(std=.045)
    x = torch.randn(10, 512)
    x[1] = x[0]
    x[3] = x[2] + 1e-6
    a = torch.full((12, 5), -42, dtype=torch.long)
    b = torch.full((12, 3), 99, dtype=torch.long)
    for i, (na, nb) in enumerate((na, nb) for na in (1, 2, 3, 5) for nb in (1, 2, 3)):
        a[i, :na] = torch.arange(na)
        b[i, :nb] = torch.arange(2, 2 + nb) if i % 2 else torch.arange(5, 5 + nb)
    am, bm = a >= 0, b != 99
    result = model(x, a, b, am, bm)
    states = result.population.cache.sources.state
    assert 0 < (states[2] - states[3]).norm() < 1e-3
    assert result.gains.internal_cross_ab.abs().max() > 1e-5
    assert result.gains.internal_within_ab.abs().max() > 1e-5
    assert result.operators.a_with_a[10].sub(result.population.cache.sources.operator[a[10]]).norm() > 1e-4
    assert result.gamma_a[:6].count_nonzero() == 0  # Singleton and duplicate-only A.
    assert result.gamma_b[::3].count_nonzero() == 0
    assert result.joint[::3].count_nonzero() == 0
    for pairs in (result.population.a_to_b, result.population.b_to_a):
        squared = pairs.relation.square().sum(-1)
        assert torch.isfinite(pairs.cost).all()
        assert ((pairs.cost >= -1e-7) & (pairs.cost <= squared * 1.00001 + 1e-7)).all()
    indices = (torch.tensor([0, 4, 2, 1, 3]), torch.tensor([2, 0, 1]))
    pa, pb = indices
    with torch.no_grad():
        flip = model(x, b, a, bm, am)
        permutation = model(x, a[:, pa], b[:, pb], am[:, pa], bm[:, pb])
        padding = model(x, a.masked_fill(~am, 10_000), b.masked_fill(~bm, -10_000), am, bm)
        p0 = model(x, a, b, am, bm, mode="p0")
        swap = model(x, a, b, am, bm, memory_a_override=result.memory_a.flip(0))
    comparisons = {"AB": error(flip.score, result.score), "permutation": error(permutation.score, result.score),
                   "padding": error(padding.score, result.score), "P0": error(p0.score, result.score0)}
    print("active-score parity max abs / relative L2:", comparisons)
    assert all(absolute <= 3e-6 and relative <= 2e-6 for absolute, relative in comparisons.values())
    change = (swap.cross_gain - result.cross_gain).abs().max().item()
    print(f"memory intervention max cross-gain change: {change:.8g}")
    assert change > 1e-5
    assert torch.equal(swap.gamma_a, result.gamma_a) and torch.equal(swap.score0, result.score0)
    loss = model.loss_b(result, torch.tensor([0., 1.] * 6))
    assert loss.triplet_count == 0 and loss.consistency == 0
    loss.total.backward()
    assert all(p.grad is None for p in model.population.parameters())
    assert model.personal_operator.output.weight.grad.norm() > 0
    assert model.memory.pma.seeds.grad.norm() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_b0_single_probe_matches_legacy_model():
    from model2_learned.projection import Preprocessor

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        a, b = torch.randn(12, 3, 512), torch.randn(12, 512)
        pre = Preprocessor()
        pre.fitted.fill_(True)
        legacy = M2Learned(pre, variant="B0")
        with torch.no_grad():
            expected = legacy(a, b)["logit"]
    new = b0_centroid_cosine(a.numpy(), b[:, None].numpy())
    print("legacy B0 max abs / relative L2:", error(torch.from_numpy(new), expected))
    torch.testing.assert_close(torch.from_numpy(new), expected, atol=5e-8, rtol=3e-6)
