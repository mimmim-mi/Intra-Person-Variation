"""Kiểm thử tích hợp ITO-Net: các chế độ forward, gain, tính đối xứng / hoán vị / padding, cô lập gradient, batch chuẩn."""
import copy
from time import perf_counter

import pytest
import torch
from torch.nn import functional as F

from model2.data.triplets import consistency_triplets
from model2.losses.personal import BinConfig, DistanceBins, consistency_matrix, operator_consistency
from model2.models.model import ITONet


@pytest.fixture(autouse=True)
def cpu_fixture():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(53)
        yield
    torch.set_num_threads(previous)


def batch(identities):
    x = torch.randn(8 * identities, 512)
    images = torch.arange(len(x)).view(-1, 8)
    a = torch.stack((images[:, :5], images[:, :5].roll(1, 0)), 1).flatten(0, 1)
    b = images[:, 5:].repeat_interleave(2, 0)
    labels = torch.tensor([1., 0.]).repeat(identities)
    ids = torch.arange(identities).repeat_interleave(8)
    return (x, a, b, a >= 0, b >= 0), labels, ids, torch.arange(len(x))


def activate(model):
    with torch.no_grad():
        model.personal_operator.output.weight.normal_(std=0.02)


def max_error(a, b):
    return (a - b).abs().max().item()


def test_full_modes_and_parameters():
    model = ITONet()
    args, _, _, _ = batch(2)
    assert sum(p.numel() for p in model.parameters()) == 2414536
    assert sum(p.numel() for m in (model.population_head, model.verification_head) for p in m.parameters()) == 72
    full = model(*args)
    assert full.score.shape == (4,)
    torch.testing.assert_close(full.score, full.score0, atol=2e-6, rtol=0)
    assert torch.equal(full.sigmoid_score, full.score.sigmoid())
    activate(model)
    assert not torch.equal(model(*args).score, full.score0)
    p0 = model(*args, mode="p0")
    base = model(*args, mode="population")
    assert torch.equal(p0.score, p0.score0)
    assert torch.equal(base.score, p0.score)
    assert not p0.gamma_a.count_nonzero() and not p0.gamma_b.count_nonzero()
    print(f"P0 max error {max_error(p0.score, p0.score0):.3g}")
    model.set_phase("1")
    assert model(*args).gains is None


def test_internal_gain_and_directions_against_direct_ridge():
    model = ITONet()
    activate(model)
    (x, a, b, am, bm), _, _, _ = batch(2)
    result = model(x, a, b, am, bm)
    states = result.population.cache.sources
    g = result.gains
    epsilon = result.stats.epsilon_squared
    ma, mb = result.memory_a, result.memory_b
    directions = (
        (a, b, ma, result.gamma_a, g.internal_cross_ab),
        (b, a, mb, result.gamma_b, g.internal_cross_ba),
        (b, b, ma, result.gamma_a, g.internal_within_ab),
        (a, a, mb, result.gamma_b, g.internal_within_ba),
    )
    for source, target, memory, gamma, actual in directions:
        i, j = source[0, 0], target[0, 1]
        relation = (states.state[j] - states.state[i]).double()
        dictionary = states.dictionary[i].double()
        zeta = states.operator[i]
        operator = model.personal_operator(states.state[i], memory[0], zeta, gamma[0])
        def direct(z):
            z = z.double()
            design = torch.cat((dictionary @ z, 0.05 ** 0.5 * z,
                                0.05 ** 0.5 * torch.eye(8, dtype=torch.float64)))
            target = F.pad(relation, (0, 40))
            fitted = torch.linalg.lstsq(design, target).solution
            return (design @ fitted - target).square().sum()
        expected = (direct(zeta) - direct(operator)) / (relation.square().sum() + epsilon)
        torch.testing.assert_close(actual[0, 0, 1].double(), expected, atol=3e-7, rtol=2e-5)
    assert (g.internal_cross_ab < 0).any()
    weights = result.population.pair_weight * (-result.population.pair_cost / model.population_head.temperature).exp()
    weights = weights / weights.sum((-2, -1), keepdim=True)
    torch.testing.assert_close(g.cross_weights, weights)
    torch.testing.assert_close(g.cross_ab, (weights * g.internal_cross_ab).sum((-2, -1)))
    torch.testing.assert_close(g.cross_ba, (weights.mT * g.internal_cross_ba).sum((-2, -1)))
    torch.testing.assert_close(g.cross, result.gamma_a * g.cross_ab + result.gamma_b * g.cross_ba)
    for indices, evidence, actual in ((a, result.population.evidence_a, g.within_a_weights),
                                      (b, result.population.evidence_b, g.within_b_weights)):
        s = states.state[indices]
        square = (s[:, None] - s[:, :, None]).square().sum(-1)
        raw = evidence.image_weights[:, :, None] * evidence.image_weights[:, None] * square / (square + epsilon)
        torch.testing.assert_close(actual, raw / raw.sum((-2, -1), keepdim=True))
    torch.testing.assert_close(g.within_ab, (g.within_b_weights * g.internal_within_ab).sum((-2, -1)))
    torch.testing.assert_close(g.within_ba, (g.within_a_weights * g.internal_within_ba).sum((-2, -1)))
    torch.testing.assert_close(g.within, (g.within_ab + g.within_ba) / 2)
    torch.testing.assert_close(result.score, result.score0 + g.cross + result.joint / (result.joint + 2) * g.within)
    assert not g.cross_weights.requires_grad and not g.within_a_weights.requires_grad


def test_symmetry_permutation_padding_and_swap():
    model = ITONet().eval()
    activate(model)
    (x, a, b, am, bm), _, _, _ = batch(2)
    am[0, -1] = False
    bm[1, -1] = False
    with torch.no_grad():
        baseline = model(x, a, b, am, bm)
        flip = model(x, b, a, bm, am)
        pa, pb = torch.tensor([2, 0, 4, 3, 1]), torch.tensor([1, 2, 0])
        reordered = model(x, a[:, pa], b[:, pb], am[:, pa], bm[:, pb])
        padded = model(x, a.masked_fill(~am, -100), b.masked_fill(~bm, 1000), am, bm)
        replacement = baseline.memory_a.roll(1, 0)
        changed = model(x, a, b, am, bm, memory_a_override=replacement)
    torch.testing.assert_close(baseline.score, flip.score, atol=2e-6, rtol=0)
    torch.testing.assert_close(baseline.score, reordered.score, atol=2e-6, rtol=0)
    print(f"A/B max error {max_error(baseline.score, flip.score):.3g}; "
          f"permutation max error {max_error(baseline.score, reordered.score):.3g}")
    assert torch.equal(baseline.score, padded.score)
    assert torch.equal(changed.memory_a, replacement)
    assert torch.equal(changed.memory_b, baseline.memory_b)
    assert torch.equal(changed.score0, baseline.score0)
    assert torch.equal(changed.gamma_a, baseline.gamma_a)
    assert torch.equal(changed.gamma_b, baseline.gamma_b)
    assert torch.equal(changed.joint, baseline.joint)
    assert torch.equal(changed.gains.cross_weights, baseline.gains.cross_weights)
    assert torch.equal(changed.operators.a_with_b, baseline.operators.a_with_b)
    assert not torch.equal(changed.operators.b_with_a, baseline.operators.b_with_a)
    assert not torch.equal(changed.score, baseline.score)


def test_singletons_duplicates_nearest_distance_and_personal_mask():
    model = ITONet()
    activate(model)
    x = torch.randn(5, 512)
    a = torch.tensor([[0, -1, -1], [0, 1, 2], [2, 2, 2], [0, 1, -1]])
    b = torch.tensor([[1, -1], [3, -1], [2, 2], [3, 4]])
    output = model(x, a, b, a >= 0, b >= 0)
    assert torch.equal(output.score[[0, 2]], output.score0[[0, 2]])
    assert output.joint[:3].count_nonzero() == 0
    assert output.gamma_b[:3].count_nonzero() == 0
    assert output.cross_gain[1] != 0
    assert output.gains.cross_weights[2].count_nonzero() == 0
    assert output.gains.within_a_weights[2].count_nonzero() == 0
    assert output.memory_a[2].count_nonzero() == 0
    state = output.population.cache.sources.state
    for row, (ai, bi) in enumerate(zip(a, b)):
        expected = torch.cdist(state[ai[ai >= 0]], state[bi[bi >= 0]]).min()
        torch.testing.assert_close(output.nearest_distance[row], expected)
    assert not output.nearest_distance.requires_grad
    labels = torch.tensor([0., 0., 1., 1.])
    loss = model.loss_b(output, labels)
    assert loss.eligible_count == 2 and loss.triplet_count == 0
    auxiliary = model.verification_head.personal_logit(output.within_gain, output.joint)
    torch.testing.assert_close(loss.discrimination, F.binary_cross_entropy_with_logits(auxiliary[2:], labels[2:]))
    single_a, single_b = a[:1, :1], b[:1, :1]
    empty = model.loss_b(model(x, single_a, single_b, single_a >= 0, single_b >= 0), labels[:1])
    assert empty.eligible_count == 0 and empty.discrimination == 0 and empty.consistency == 0


def test_bin_ema_weights_and_eval_are_frozen():
    bins = DistanceBins(BinConfig(decay=0.5))
    distance = torch.arange(64, dtype=torch.float32, requires_grad=True)
    labels = torch.tensor([0., 0., 0., 1.]).repeat(16)
    mask = torch.ones(64, dtype=torch.bool)
    update = dict(split="train", training_authorized=True)
    assert torch.equal(bins.example_weights(distance, labels), torch.ones(64))
    bins.update(distance, labels, mask, **update)
    old_edges, old_counts = bins.edges.clone(), bins.counts.clone()
    torch.testing.assert_close(bins.example_weights(distance, labels)[:4], torch.tensor([2/3, 2/3, 2/3, 2.]))
    bins.update(distance, 1 - labels, mask, **update)
    assert torch.equal(old_edges, bins.edges) and not torch.equal(old_counts, bins.counts)
    assert not bins.example_weights(distance, labels).requires_grad
    restored = DistanceBins(BinConfig(decay=0.5)).eval()
    restored.load_state_dict(copy.deepcopy(bins.state_dict()))
    torch.testing.assert_close(restored.example_weights(distance, labels), bins.example_weights(distance, labels))
    with pytest.raises(PermissionError):
        restored.update(distance, labels, mask, **update)
    with pytest.raises(PermissionError):
        bins.update(distance, labels, mask, split="test", training_authorized=True)
    with pytest.raises(PermissionError):
        bins.update(distance, labels, mask, split="train", training_authorized=False)


def test_triplet_disjointness_and_consistency_reference():
    model = ITONet()
    activate(model)
    args, labels, ids, groups = batch(3)
    groups[1] = groups[0]
    groups[8] = groups[0]
    triplets = consistency_triplets(ids, groups, split="train")
    assert triplets.count == 3
    for query, enrollment in zip(triplets.query, triplets.enrollment):
        assert len(set(groups[enrollment.flatten()].tolist())) == 6
        assert groups[query] not in groups[enrollment]
        assert (ids[enrollment[:2]] == ids[query]).all()
        assert (ids[enrollment[2]] != ids[query]).all()
    with pytest.raises(ValueError, match="training split"):
        consistency_triplets(ids, groups, split="test")
    assert not consistency_triplets(ids[:3], groups[:3], split="train").count
    output = model(*args)
    captured = []
    handle = model.personal_operator.register_forward_pre_hook(lambda _, args: captured.append(args))
    operators = model.consistency_operators(output, ids, groups, split="train")
    handle.remove()
    queries = output.population.cache.sources.state[triplets.query, None].expand(-1, 3, -1)
    torch.testing.assert_close(captured[0][0], queries)
    assert operators.shape == (3, 3, 32, 8)
    q = operators @ torch.linalg.solve(operators.mT @ operators + 0.05 * torch.eye(8), operators.mT)
    torch.testing.assert_close(consistency_matrix(operators), q, atol=3e-6, rtol=2e-5)
    q1, q2, q3 = q.unbind(1)
    reference = ((q1-q2).square().sum((-2, -1)) - (q1-q3).square().sum((-2, -1)) + 0.5).relu().mean()
    torch.testing.assert_close(operator_consistency(operators), reference)
    loss = model.loss_b(output, labels, identities=ids, duplicate_groups=groups, split="train")
    assert loss.triplet_count == 3
    torch.testing.assert_close(loss.consistency, reference)
    torch.testing.assert_close(loss.total, loss.verification + 0.5 * loss.discrimination + 0.2 * reference)


def test_gradient_isolation_and_optimizer_steps():
    model = ITONet()
    args, labels, ids, groups = batch(3)
    a, b = [[p for module in block for p in module.parameters()] for block in model.blocks()]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
    initial_weights = model.personal_operator.output.weight.detach().clone()
    output = model(*args)
    loss = model.loss_b(output, labels, identities=ids, duplicate_groups=groups, split="train")
    loss.total.backward()
    assert all(p.grad is None for p in a)
    assert model.personal_operator.output.weight.grad.count_nonzero() > 0
    assert model.relation.hidden.weight.grad.count_nonzero() == 0
    before_a = [p.detach().clone() for p in a]
    optimizer.step()
    assert all(torch.equal(p, old) for p, old in zip(a, before_a))
    assert not torch.equal(model.personal_operator.output.weight, initial_weights)

    optimizer.zero_grad(set_to_none=True)
    output = model(*args)
    la = model.loss_a(output, labels, ids).total
    lb = model.loss_b(output, labels, identities=ids, duplicate_groups=groups, split="train").total
    a_only = torch.autograd.grad(la, a + b, allow_unused=True, retain_graph=True)
    b_only = torch.autograd.grad(lb, a + b, allow_unused=True, retain_graph=True)
    assert all(g is None for g in a_only[len(a):]) and all(g is None for g in b_only[:len(a)])
    assert any(g is not None and g.count_nonzero() > 0 for g in b_only[len(a):])
    (la + lb).backward()
    for p, expected in zip(a + b, a_only[:len(a)] + b_only[len(a):]):
        if expected is None:
            assert p.grad is None
        else:
            torch.testing.assert_close(p.grad, expected)
    assert model.relation.hidden.weight.grad.count_nonzero() > 0
    assert model.memory.pma.seeds.grad.count_nonzero() > 0

    model.set_phase("1")
    before_b = [p.detach().clone() for p in b]
    optimizer.zero_grad(set_to_none=True)
    model.loss_a(model(*args), labels, ids).total.backward()
    optimizer.step()
    assert all(torch.equal(p, old) for p, old in zip(b, before_b))
    assert any(not torch.equal(p, old) for p, old in zip(a, before_a))

    model.set_phase("2a")
    assert not model.population.training and model.memory.training
    before_a = [p.detach().clone() for p in a]
    buffers = {name: value.clone() for name, value in model.named_buffers()}
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        model.loss_b(model(*args), labels, identities=ids, duplicate_groups=groups, split="train").total.backward()
        optimizer.step()
    assert all(p.grad is None and torch.equal(p, old) for p, old in zip(a, before_a))
    assert any(not torch.equal(p, old) for p, old in zip(b, before_b))
    assert all(not value.requires_grad and torch.equal(value, buffers[name])
               for name, value in model.named_buffers())
    model.eval()
    model(*args)
    assert all(torch.equal(value, buffers[name]) for name, value in model.named_buffers())


def test_full_standard_batch_forward_and_backward():
    model = ITONet()
    activate(model)
    args, labels, ids, groups = batch(32)
    start = perf_counter()
    output = model(*args)
    model.loss_a(output, labels, ids).total.add(
        model.loss_b(output, labels, identities=ids, duplicate_groups=groups, split="train").total
    ).backward()
    print(f"CPU fixture forward + losses + backward: {perf_counter() - start:.3f} s")
    assert output.score.shape == output.score0.shape == (64,)
    assert output.memory_a.shape == output.memory_b.shape == (64, 4, 128)
    assert output.gains.internal_cross_ab.shape == (64, 5, 3)
    assert output.gains.internal_cross_ba.shape == (64, 3, 5)
    assert output.gains.internal_within_ab.shape == (64, 3, 3)
    assert output.gains.internal_within_ba.shape == (64, 5, 5)
    assert output.operators.a_with_a.shape == output.operators.a_with_b.shape == (64, 5, 32, 8)
    assert output.operators.b_with_b.shape == output.operators.b_with_a.shape == (64, 3, 32, 8)
    assert torch.isfinite(output.score).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
