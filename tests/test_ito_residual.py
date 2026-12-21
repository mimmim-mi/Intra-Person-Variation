"""Kiểm thử ITO-Residual: B0 tĩnh đóng băng, hiệu chỉnh bị chặn, đối xứng, singleton, resume checkpoint."""
import pytest
import torch
from torch.nn.functional import cosine_similarity, normalize

from model2.losses.personal import consistency_matrix
from model2.models.residual import ITOResidual
from model2.train.checkpoint import CheckpointStore, fingerprint, read_checkpoint
from model2.train.config import fixture_data
from model2.eval.protocols import validate_protocol


@pytest.fixture
def sample():
    torch.manual_seed(42)
    model = ITOResidual()
    x = normalize(torch.randn(14, 512)).requires_grad_()
    a = torch.tensor([[0, 1, 2], [7, 8, 9]])
    b = torch.tensor([[3, 4, 5], [10, 11, 12]])
    am, bm = torch.ones_like(a, dtype=torch.bool), torch.ones_like(b, dtype=torch.bool)
    return model, x, a, b, am, bm


def test_residual_static_frozen_and_bounded(sample):
    model, x, a, b, am, bm = sample
    projection_before = model.population.adapter.weight.clone()
    model.set_stage("personal")
    static = model(x, a, b, am, bm, alpha=0)
    expected = cosine_similarity(x[a].mean(1), x[b].mean(1))
    assert torch.equal(static.score, static.static)
    torch.testing.assert_close(static.score, expected, rtol=1e-6, atol=1e-7)
    assert not static.static.requires_grad
    out = model(x, a, b, am, bm)
    assert (out.correction.abs() <= model.alpha).all()
    optimizer = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
    out.score.sum().backward()
    gradients = [p.grad for p in model.personal_operator.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert any(g.count_nonzero() for g in gradients)
    assert all(p.grad is None for p in model.population.parameters())
    assert x.grad is None
    optimizer.step()
    assert torch.equal(projection_before, model.population.adapter.weight)


def test_residual_symmetry_permutation_and_padding(sample):
    model, x, a, b, am, bm = sample
    out = model(x, a, b, am, bm)
    ap = torch.cat((a[:, [2, 0, 1]], torch.full((2, 1), -999)), 1)
    amp = torch.cat((am, torch.zeros(2, 1, dtype=torch.bool)), 1)
    variants = [model(x, b, a, bm, am), model(x, ap, b[:, [1, 2, 0]], amp, bm)]
    for other in variants:
        torch.testing.assert_close(out.score, other.score, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out.gain, other.gain, atol=1e-6, rtol=1e-5)


def test_residual_singleton_duplicate_override_and_operator(sample):
    model, x, a, b, am, bm = sample
    with torch.no_grad():
        model.personal_operator.output.weight.normal_(std=.03)
    singleton = model(x, a, b[:, :1], am, bm[:, :1])
    assert not singleton.within_gain.count_nonzero()
    assert singleton.cross_gain.count_nonzero()
    empty = model(x, a[:, :1], b[:, :1], am[:, :1], bm[:, :1])
    assert torch.equal(empty.score, empty.static)
    out = model(x, a, b, am, bm)
    duplicate = model(x, torch.cat((a, a[:, :1]), 1), b, torch.cat((am, am[:, :1]), 1), bm)
    torch.testing.assert_close(out.evidence_a.effective_images, duplicate.evidence_a.effective_images,
                               atol=0.05, rtol=.05)
    override = model(x, a, b, am, bm, memory_a_override=out.memory_a.flip(0))
    assert torch.equal(out.static, override.static)
    assert torch.equal(out.joint, override.joint)
    assert not torch.equal(out.operators.b_with_a, override.operators.b_with_a)
    q = consistency_matrix(out.operators.b_with_a)
    assert torch.isfinite(q).all()
    torch.testing.assert_close(q, q.mT)


def test_residual_positive_and_negative_corrections():
    torch.manual_seed(9)
    model = ITOResidual()
    with torch.no_grad():
        model.personal_operator.output.weight.normal_(std=.03)
    x = normalize(torch.randn(192, 512))
    a, b = torch.arange(192).reshape(32, 6).split(3, dim=-1)
    out = model(x, a, b, a >= 0, b >= 0)
    assert (out.correction < 0).any() and (out.correction > 0).any()


def test_residual_checkpoint_resume_and_trial_lock(tmp_path, sample):
    model, x, a, b, am, bm = sample
    model.set_stage("personal")
    optimizer = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)

    def train_step(network, opt):
        opt.zero_grad()
        network(x, a, b, am, bm).score.sum().backward()
        opt.step()

    train_step(model, optimizer)
    store = CheckpointStore(tmp_path / "checkpoints")
    data = fixture_data(dict(seed=42, sampler=dict(identities_per_batch=3), validation=dict(fixture_genuine=2)))
    seal = fingerprint(data.validation)
    path = store.save("resume", dict(model=model.state_dict(), optimizer=optimizer.state_dict(), validation=seal))
    checkpoint = read_checkpoint(path)
    resumed = ITOResidual()
    resumed.set_stage("personal")
    resumed.load_state_dict(checkpoint["model"])
    resumed_optimizer = torch.optim.AdamW(p for p in resumed.parameters() if p.requires_grad)
    resumed_optimizer.load_state_dict(checkpoint["optimizer"])
    train_step(model, optimizer)
    train_step(resumed, resumed_optimizer)
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), resumed.state_dict().values()))
    assert checkpoint["validation"] == fingerprint(data.validation)
    manifest = data.validation[0]
    validate_protocol(data.cache, manifest, data.split["validation"], split="validation")
    with pytest.raises(ValueError):
        validate_protocol(data.cache, manifest, data.split["test"], split="test")
    with pytest.raises(ValueError, match="fingerprint"):
        validate_protocol(data.cache, dict(manifest, fingerprint="changed"), data.split["validation"], split="validation")
