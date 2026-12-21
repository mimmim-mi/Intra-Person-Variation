"""Kiểm thử lõi ITO-Net: khởi tạo, công thức evidence, EMA, population head, token quan hệ, bộ nhớ, residual có chặn."""
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from model2.losses.population import collapse_diagnostics, gradient_norm, population_loss
from model2.models import ridge
from model2.models.evidence import EffectiveEvidence, EvidenceConfig, EvidenceEMA, joint_evidence
from model2.models.personal import PersonalMemory, PersonalOperator, _key_bias, bounded_residual
from model2.models.population import PopulationEncoder, dictionary_regularizer, population_relations
from model2.models.relation import RelationEncoder
from model2.models.verification import PopulationHead, normalized_population_cost


@pytest.fixture(autouse=True)
def cpu_fixture():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        yield
    torch.set_num_threads(previous)


def parameters(module: nn.Module):
    return sum(value.numel() for value in module.parameters())


def test_initialization_and_counts():
    population = PopulationEncoder()
    head, encoder, memory, personal = PopulationHead(), RelationEncoder(), PersonalMemory(), PersonalOperator()
    modules = (population.adapter, population.dictionary, population.operator,
               head, encoder, memory, personal)
    expected = (131840, 1206784, 131584, 68, 20992, 398208, 525056)
    assert tuple(map(parameters, modules)) == expected
    assert sum(map(parameters, modules)) == 2414532
    assert parameters(EffectiveEvidence()) == parameters(EvidenceEMA()) == 0
    assert tuple(map(parameters, (memory.sab1, memory.sab2, memory.pma))) == (132480, 132480, 133248)
    weight = population.adapter.linear.weight
    torch.testing.assert_close(weight @ weight.T, torch.eye(256), atol=1e-6, rtol=1e-5)
    assert population.adapter.linear.bias.count_nonzero() == 0
    states = population.adapter(torch.randn(2, 3, 512))
    assert states.shape == (2, 3, 256) and states.dtype == torch.float32
    g = population.dictionary(states)
    assert torch.equal(g, population.dictionary.v.expand_as(g))
    assert dictionary_regularizer(g) < 1e-10
    assert dictionary_regularizer(2 * g).item() == pytest.approx(9)
    zeta = population.operator(states)
    torch.testing.assert_close(zeta.norm(dim=-2), torch.ones(2, 3, 8))
    with torch.no_grad():
        population.operator.output.weight.zero_()
        population.operator.output.bias.zero_()
    assert not population.operator(states).count_nonzero()
    with pytest.raises(TypeError, match="FP32"):
        population.adapter(torch.randn(512, dtype=torch.float64))
    with pytest.raises(ValueError, match="finite"):
        population.adapter(torch.full((512,), torch.inf))
    assert head.weight.item() == pytest.approx(8)
    assert head.temperature.item() == pytest.approx(0.1)


def test_evidence_formula_and_degenerate_sets():
    stats = EvidenceEMA().snapshot()
    states = torch.zeros(4, 3, 256).requires_grad_()
    with torch.no_grad():
        states[0, 1, 0] = 2
        states[:, 2] = torch.nan  # Padding must not enter the kernel.
    mask = torch.tensor([[1, 1, 0], [1, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=torch.bool)
    evidence = EffectiveEvidence()(states, mask, stats)
    expected = 2 / (1 + torch.exp(torch.tensor(-2.)))
    torch.testing.assert_close(evidence.effective_images, torch.tensor([expected, 1, 1, 0]))
    torch.testing.assert_close(evidence.effective_relations, torch.tensor([expected - 1, 0, 0, 0]))
    assert evidence.gamma[0] > 0 and evidence.gamma[1:].count_nonzero() == 0
    assert evidence.image_weights[:, 2].count_nonzero() == 0
    assert not evidence.gamma.requires_grad
    torch.testing.assert_close(joint_evidence(evidence, evidence), evidence.effective_relations / 2)


def test_explicit_ema_and_restore():
    defaults = EvidenceConfig(epsilon_decay=0.5, population_decay=0.5, log_distance_decay=0.5)
    ema = EvidenceEMA(defaults)
    old = ema.snapshot()
    options = dict(split="train", training_authorized=True, same_squared=torch.tensor([1., 9.]),
                   different_population=torch.tensor([0.7]), relation_squared=torch.tensor([1., 9.]))
    ema.update(**options)
    now = ema.snapshot()
    assert now.bandwidth.item() == pytest.approx(1.002)
    assert now.epsilon_squared.item() == pytest.approx(0.75)
    assert now.mean_population_cost.item() == pytest.approx(0.6)
    assert now.mean_log_distance.item() == pytest.approx((1 + torch.tensor([1.75, 9.75]).log().mean().item()) / 2)
    assert old.epsilon_squared.item() == 1
    restored = EvidenceEMA(defaults).eval()
    restored.load_state_dict(ema.state_dict())
    with pytest.raises(PermissionError):
        restored.update(**options)
    with pytest.raises(PermissionError):
        ema.update(**dict(options, split="validation"))
    with pytest.raises(PermissionError):
        ema.update(**dict(options, training_authorized=False))
    assert restored.snapshot() == now
    ema.update(**dict(options, same_squared=torch.empty(0), different_population=torch.empty(0),
                      relation_squared=torch.empty(0)))
    assert ema.snapshot() == now


def test_population_head_reference_symmetry_and_fallback():
    cache = PopulationEncoder()(torch.randn(7, 512))
    stats = EvidenceEMA().snapshot()
    head = PopulationHead()
    a, b = torch.tensor([[0, 1, 2], [3, -1, -1]]), torch.tensor([[4, 5], [3, -1]])
    result = head(cache, a, b, a >= 0, b >= 0, stats)
    swapped = head(cache, b, a, b >= 0, a >= 0, stats)
    torch.testing.assert_close(result.score, swapped.score)
    torch.testing.assert_close(result.pair_cost, swapped.pair_cost.mT)
    tau = head.temperature
    epsilon = head.config.pseudo_weight
    reference = stats.mean_population_cost
    expected = -tau * ((result.pair_weight * (-result.pair_cost / tau).exp()).sum((-2, -1))
                       .add(epsilon * (-reference / tau).exp())
                       .div(result.pair_weight.sum((-2, -1)) + epsilon)).log()
    torch.testing.assert_close(result.energy, expected)
    assert result.energy[1] == reference
    assert not result.pair_weight.requires_grad
    head.calibrate_bias(torch.tensor(0.4))
    assert head.bias.item() == pytest.approx(3.2)
    with pytest.raises(RuntimeError, match="once"):
        head.calibrate_bias(torch.tensor(0.8))


def test_relation_source_direction_and_formula():
    population = PopulationEncoder()
    with torch.no_grad():
        # Break the initial G(s)=V symmetry so a swapped dictionary is detectable.
        population.dictionary.output.weight.normal_(std=0.01)
    cache = population(torch.randn(3, 512))
    stats = EvidenceEMA().snapshot()
    indices = torch.tensor([[1, 0, -1], [2, -1, -1]])
    mask = indices >= 0
    evidence = EffectiveEvidence()(cache.sources.state[indices], mask, stats)
    encoded = RelationEncoder().encode_set(cache, indices, mask, evidence, stats)
    assert encoded.tokens.shape == (2, 6, 128)
    assert encoded.mask.sum(-1).tolist() == [2, 0]
    source, target = cache.sources.state[1], cache.sources.state[0]
    delta = (target - source).detach()
    g = cache.sources.dictionary[1].detach()
    kappa = torch.linalg.solve(cache.sources.gram[1].detach(), g.T @ delta)
    expected = kappa / (kappa.square().sum() + stats.epsilon_squared).sqrt()
    torch.testing.assert_close(encoded.features[0, 0, :32], expected, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(encoded.features[0, 0, 32],
                               (delta.square().sum() + stats.epsilon_squared).log() - stats.mean_log_distance)
    assert not encoded.features.requires_grad
    assert encoded.tokens[~encoded.mask].count_nonzero() == 0
    torch.testing.assert_close(encoded.weights.sum(-1), encoded.mask.sum(-1).float())


def test_memory_attention_and_permutation():
    memory = PersonalMemory().eval()
    token = torch.randn(3, 6, 128)
    mask = torch.tensor([[1, 1, 1, 0, 0, 0], [0] * 6, [1] * 6], dtype=torch.bool)
    weights = torch.tensor([[1., 2., 4., 0., 0., 0.], [0.] * 6, [1.] * 6])
    gamma = torch.tensor([0.5, 0., 0.])
    output = memory(token, weights, mask, gamma=gamma)
    assert output.shape == (3, 4, 128) and output[1:].count_nonzero() == 0
    order = torch.tensor([5, 2, 0, 3, 1, 4])
    torch.testing.assert_close(output, memory(token[:, order], weights[:, order], mask[:, order], gamma=gamma),
                               atol=2e-6, rtol=2e-5)
    token[~mask] = torch.nan
    torch.testing.assert_close(output, memory(token, weights, mask, gamma=gamma))
    assert memory(token[:, :0], weights[:, :0], mask[:, :0]).count_nonzero() == 0

    # Zero Q/K and use identity V/output: normalized attention must equal [1,2,4]/7.
    attention = memory.pma.attention
    with torch.no_grad():
        attention.in_proj_weight.zero_()
        attention.in_proj_weight[256:].copy_(torch.eye(128))
        attention.out_proj.weight.copy_(torch.eye(128))
    value = token[:1, :3]
    actual, _ = attention(value[:, :1], value, value,
                          attn_mask=_key_bias(weights[:1, :3], mask[:1, :3], 1), need_weights=False)
    expected = (value * weights[:1, :3, None]).sum(1, keepdim=True) / 7
    torch.testing.assert_close(actual, expected)


def test_memory_image_order_and_single_or_duplicate_sets():
    population = PopulationEncoder()
    cache = population(torch.randn(3, 512))
    stats = EvidenceEMA().snapshot()
    evidence = EffectiveEvidence()
    encoder, memory = RelationEncoder(), PersonalMemory()

    def encode(indices):
        mask = torch.ones_like(indices, dtype=torch.bool)
        weights = evidence(cache.sources.state[indices], mask, stats)
        tokens = encoder.encode_set(cache, indices, mask, weights, stats)
        return tokens, memory(tokens.tokens, tokens.weights, tokens.mask, gamma=tokens.gamma)

    indices = torch.tensor([[0, 1, 2], [2, 2, 2]])
    tokens, result = encode(indices)
    torch.testing.assert_close(result, encode(indices[:, [2, 0, 1]])[1], atol=2e-6, rtol=2e-5)
    assert tokens.mask[1].sum() == 6
    assert tokens.gamma[1] == 0 and not result[1].count_nonzero()
    single, output = encode(indices[:, :1])
    assert single.tokens.shape == (2, 0, 128) and not single.gamma.count_nonzero()
    assert not output.count_nonzero()


def test_residual_gradient_and_bound():
    raw = torch.zeros(2, 32, 8, requires_grad=True)
    upstream = torch.randn_like(raw)
    actual, = torch.autograd.grad(bounded_residual(raw), raw, upstream)
    assert torch.equal(actual, upstream)
    assert (bounded_residual(upstream * 1e4).norm(dim=(-2, -1)) <= 1.000001).all()
    torch.testing.assert_close(bounded_residual(upstream * 1e30).norm(dim=(-2, -1)), torch.ones(2))
    operator = PersonalOperator()
    state = torch.randn(2, 5, 256, requires_grad=True)
    zeta = torch.randn(2, 5, 32, 8, requires_grad=True)
    memory = torch.randn(2, 4, 128, requires_grad=True)
    gamma = torch.tensor([0., 0.5], requires_grad=True)
    initial = operator(state, memory, zeta, gamma)
    assert torch.equal(initial, zeta)
    initial.sum().backward()
    assert operator.output.bias.grad.abs().sum() > 0
    assert state.grad is None and gamma.grad is None and zeta.grad is None
    with torch.no_grad():
        operator.output.bias.fill_(1)
    updated = operator(state, memory, zeta, gamma)
    assert torch.equal(updated[0], zeta[0])
    assert (updated[1] - zeta[1]).norm(dim=(-2, -1)).max() <= 0.500001


def test_standard_batch_forward_backward_and_boundaries():
    population, head = PopulationEncoder(), PopulationHead()
    relation, memory, personal = RelationEncoder(), PersonalMemory(), PersonalOperator()
    stats = EvidenceEMA().snapshot()
    embeddings = F.normalize(torch.randn(256, 512), dim=-1)
    identities = torch.arange(32).repeat_interleave(8)
    grouped = torch.arange(256).reshape(32, 8)
    a = torch.stack((grouped[:, :5], grouped[:, :5].roll(1, dims=0)), dim=1).flatten(0, 1)
    b = grouped[:, 5:].repeat_interleave(2, dim=0)
    am = torch.ones_like(a, dtype=torch.bool)
    bm = torch.ones_like(b, dtype=torch.bool)
    labels = torch.tensor([1., 0.]).repeat(32)
    calls = []
    hook = population.dictionary.register_forward_hook(lambda _, args, output: calls.append(output.shape))
    cache = population(embeddings)
    hook.remove()
    assert calls == [(256, 256, 32)]
    scores = head(cache, a, b, am, bm, stats)
    assert scores.score.shape == (64,) and scores.score.dtype == torch.float32
    assert scores.a_to_b.cost.shape == (64, 5, 3)
    assert scores.b_to_a.cost.shape == (64, 3, 5)
    assert scores.cache is cache
    same_mask = (~torch.eye(8, dtype=torch.bool)).expand(32, -1, -1)
    same = population_relations(cache, grouped, grouped, same_mask)
    losses = population_loss(cache.sources, identities, scores.score, labels,
                             normalized_population_cost(same, stats), same.mask)
    torch.testing.assert_close(losses.total, losses.population + losses.verification + 0.1 * losses.regularizer)
    losses.total.backward()
    assert gradient_norm(population.parameters()) > 0
    assert population.dictionary.v.grad.abs().sum() > 0
    assert population.dictionary.output.weight.grad.abs().sum() > 0
    assert head.raw_weight.grad.abs() > 0
    assert all(p.grad is None for module in (relation, memory, personal) for p in module.parameters())
    assert all(torch.isfinite(v) for v in collapse_diagnostics(cache.sources, identities).values())
    population.zero_grad(set_to_none=True)
    head.zero_grad(set_to_none=True)

    ta = relation.encode_set(cache, a, am, scores.evidence_a, stats)
    tb = relation.encode_set(cache, b, bm, scores.evidence_b, stats)
    ma = memory(ta.tokens, ta.weights, ta.mask, gamma=ta.gamma)
    mb = memory(tb.tokens, tb.weights, tb.mask, gamma=tb.gamma)
    assert ta.tokens.shape == (64, 20, 128) and tb.tokens.shape == (64, 6, 128)
    assert ma.shape == mb.shape == (64, 4, 128)
    # After a nonzero output update, the personal ridge itself trains memory and relation.
    with torch.no_grad():
        personal.output.weight.normal_(std=0.001)
    z = personal(cache.sources.state[a], mb, cache.sources.operator[a], tb.gamma)
    assert z.shape == (64, 5, 32, 8)
    assert personal(cache.sources.state[b], ma, cache.sources.operator[b], ta.gamma).shape == (64, 3, 32, 8)
    pairs = scores.a_to_b
    factor = ridge.operator_factor(cache.sources.gram[a].detach(), z)
    cost = ridge.ridge_cost(factor[:, :, None], z[:, :, None],
                           pairs.rhs.detach(), pairs.relation.detach(), pairs.mask)
    cost.mean().backward()
    assert all(p.grad is None for module in (population, head) for p in module.parameters())
    assert all(torch.isfinite(gradient_norm(module.parameters())) and gradient_norm(module.parameters()) > 0
               for module in (relation, memory, personal))
