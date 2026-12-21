"""Kiểm thử trainer ITO-Net: nhóm optimizer, lịch LR, đóng băng theo pha, resume chính xác, checkpoint, rollback, gate."""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from model2.train.checkpoint import CheckpointStore, read_checkpoint
from model2.train.config import authorized_data, fixture_data, load_config
from model2.train.monitoring import Stability
from model2.train.optimizers import adamw
from model2.train.phases import phase_decision
from model2.train.schedulers import WarmupCosine
from model2.train.trainer import Trainer


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg():
    config = load_config(ROOT / "configs/smoke.yaml")
    config["sampler"]["identities_per_batch"] = 4
    return config


def blocks(trainer):
    return [[parameter.detach().clone() for module in group for parameter in module.parameters()]
            for group in trainer.model.blocks()]


def same(current, previous):
    return all(torch.equal(a, b) for a, b in zip(current, previous))


def tensor_error(a, b):
    if isinstance(a, torch.Tensor):
        assert a.shape == b.shape
        return float((a.double() - b.double()).abs().max()) if a.numel() else 0.
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return max((tensor_error(a[k], b[k]) for k in a), default=0.)
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        return max((tensor_error(x, y) for x, y in zip(a, b)), default=0.)
    assert a == b
    return 0.


def test_optimizer_groups_and_schedule():
    module = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.LayerNorm(4))
    optim = adamw((module,), lr=.01, weight_decay=.05)
    assert list(map(len, [g["params"] for g in optim.param_groups])) == [1, 3]
    assert [g["weight_decay"] for g in optim.param_groups] == [.05, 0.]
    assert optim.defaults["betas"] == (.9, .999)
    schedule = WarmupCosine(optim, peak=.01, minimum=.001, warmup=2, total=6)
    assert list(map(schedule.apply, (1, 2, 4, 6))) == pytest.approx([.005, .01, .0055, .001])


def test_phase_freeze_ema_cache_and_validation(cfg, tmp_path):
    trainer = Trainer(cfg, fixture_data(cfg), tmp_path / "run")
    a, b = blocks(trainer)
    stats = trainer.model.evidence_ema.epsilon_squared.clone()
    assert trainer.run(max_steps=1) == "PAUSED"
    next_a, next_b = blocks(trainer)
    assert not same(a, next_a) and same(b, next_b)
    assert not torch.equal(stats, trainer.model.evidence_ema.epsilon_squared)
    assert trainer.run(max_steps=1) == "PAUSED"
    assert trainer.phase == "2a" and all(not p.requires_grad for p in trainer.model.population.parameters())
    a, b = blocks(trainer)
    stats = trainer.model.evidence_ema.epsilon_squared.clone()
    assert trainer.run(max_steps=1) == "PAUSED"
    next_a, next_b = blocks(trainer)
    assert same(a, next_a) and not same(b, next_b)
    assert torch.equal(stats, trainer.model.evidence_ema.epsilon_squared)
    assert trainer.model.distance_bins.initialized == (cfg["sampler"]["identities_per_batch"] * 2 >= 16)
    assert trainer.adapter_cache.rows
    cache_key = trainer.adapter_cache.key
    trainer.adapter_cache.bind(trainer.model.population, trainer.keys["dataset"], "changed config")
    assert trainer.adapter_cache.key != cache_key and not trainer.adapter_cache.rows
    trainer.adapter_cache.bind(trainer.model.population, trainer.keys["dataset"], trainer.keys["config"])
    weight = trainer.model.population.adapter.linear.weight
    with torch.no_grad():
        old_weight = weight.clone()
        weight[0, 0] += 0.01
        trainer.adapter_cache.bind(trainer.model.population, trainer.keys["dataset"], trainer.keys["config"])
        assert trainer.adapter_cache.key != cache_key
        weight.copy_(old_weight)
    trainer.adapter_cache.bind(trainer.model.population, trainer.keys["dataset"], trainer.keys["config"])
    assert trainer.adapter_cache.key == cache_key
    buffers = copy.deepcopy(trainer.model.state_dict())
    metrics = trainer.validator.run(trainer.model)
    assert set(metrics) == {"ito", "model1"}
    assert set(metrics["ito"]["overall"]) == {"population", "p0", "full", "b0"}
    assert metrics["ito"]["delta_auc"] is not None
    assert metrics["ito"]["overall"]["p0"] == metrics["ito"]["overall"]["population"]
    assert "0.001" in metrics["model1"]["overall"]["full"]["operating"]
    assert tensor_error(buffers, trainer.model.state_dict()) == 0
    assert trainer.run(max_steps=1) == "PAUSED"
    assert trainer.phase == "2b" and trainer.adapter_cache.key is None
    assert trainer.run() == "COMPLETE"
    assert set(trainer.optimizers) == {"a", "b"}


def test_resume_full_standard_batch_exact(tmp_path):
    cfg = load_config(ROOT / "configs/smoke.yaml")
    data = fixture_data(cfg)
    continuous = Trainer(cfg, data, tmp_path / "continuous")
    assert continuous.run() == "COMPLETE"
    run = tmp_path / "interrupted"
    interrupted = Trainer(cfg, data, run)
    assert interrupted.run(max_steps=3) == "PAUSED"
    assert interrupted.phase == "2a" and interrupted.phase_step == 1
    saved = read_checkpoint(run / "latest.pt")
    expected_batch = next(interrupted.sampler).sample_indices.tolist()
    resumed = Trainer(cfg, data, run, resume=run / "latest.pt")
    sampler_before = copy.deepcopy(resumed.sampler.state_dict())
    assert expected_batch == next(resumed.sampler).sample_indices.tolist()
    resumed.sampler.load_state_dict(sampler_before)
    assert tensor_error(saved["rng"], resumed._state()["rng"]) == 0
    assert resumed.run() == "COMPLETE"
    loss_error = max(abs(a["loss"] - b["loss"]) for a, b in zip(continuous.history, resumed.history))
    assert [r["sample_hash"] for r in continuous.history] == [r["sample_hash"] for r in resumed.history]
    assert [r["lr"] for r in continuous.history] == [r["lr"] for r in resumed.history]
    model_error = tensor_error(continuous.model.state_dict(), resumed.model.state_dict())
    optimizer_error = tensor_error(continuous._state()["optimizers"], resumed._state()["optimizers"])
    print(f"resume loss={loss_error:g}, model/EMA={model_error:g}, optimizer={optimizer_error:g}")
    assert loss_error == model_error == optimizer_error == 0.0


def test_checkpoints_integrity_retention_and_fingerprints(cfg, tmp_path, monkeypatch):
    data = fixture_data(cfg)
    root = tmp_path / "run"
    trainer = Trainer(cfg, data, root)
    assert trainer.run(max_steps=1) == "PAUSED"
    checkpoint = root / "latest.pt"
    with pytest.raises(FileExistsError):
        Trainer(cfg, data, root)
    changed = dict(cfg, threads=3)
    with pytest.raises(ValueError, match="config fingerprint"):
        Trainer(changed, data, root, resume=checkpoint)
    other_data = fixture_data(dict(cfg, seed=cfg["seed"] + 1))
    with pytest.raises(ValueError, match="dataset fingerprint"):
        Trainer(cfg, other_data, root, resume=checkpoint)
    with pytest.raises(ValueError, match="different run"):
        CheckpointStore(root, run_id="wrong")
    state = checkpoint.read_bytes()
    with monkeypatch.context() as changes:
        def fail(*args):
            raise OSError("simulated atomic rename failure")
        changes.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="rename"):
            trainer.save("latest")
    assert checkpoint.read_bytes() == state
    damaged = tmp_path / "damaged.pt"
    damaged.write_bytes(state[:-1] + bytes([state[-1] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256"):
        read_checkpoint(damaged)
    for step in range(10, 14):
        trainer.store.save(f"step-{step:09d}", {"step": step})
    assert len(list(root.glob("step-*.pt"))) == 3
    assert list(root.glob("recovery-*.pt"))


def test_rollback_full_restore_and_nonfinite_grad(cfg, tmp_path):
    trainer = Trainer(cfg, fixture_data(cfg), tmp_path / "run")
    recovery = read_checkpoint(trainer.store.directory / trainer.recovery)
    parameter = trainer.model.population_head.bias
    handle = parameter.register_hook(lambda grad: grad * float("nan"))
    for attempt in range(1, 4):
        trainer.stability = Stability(window=1)
        record, revert = trainer._step()
        assert revert and not record["finite"]
        assert tensor_error(recovery["model"], trainer.model.state_dict()) == 0
        trainer._rollback()
        assert tensor_error(recovery["sampler"], trainer.sampler.state_dict()) == 0
        assert tensor_error(recovery["optimizers"], trainer._state()["optimizers"]) == 0
        assert tensor_error(recovery["rng"], trainer._state()["rng"]) == 0
        assert trainer.iteration == 0 and trainer.attempts == attempt
        assert trainer.schedulers["a"].multiplier == .5 ** attempt
    handle.remove()
    assert trainer.status == "UNSTABLE"
    stability = Stability()
    stability.observe(True, 1.)
    assert sum(stability.observe(True, 5.1) for _ in range(20)) == 1


def test_official_gate_policy():
    cfg = load_config(ROOT / "configs/base.yaml")
    ei = cfg["evaluation_interval"]
    metrics = dict(overall={"population": {"roc_auc": .91}}, delta_auc=.003, gain_gap=.002)
    collapse = dict(effective_rank=65, mean_std=.91, dictionary=.02, within_between_ratio=.11)
    early = dict(stale=4)
    assert phase_decision("1", 14 * ei, cfg, collapse, metrics, early) is None
    assert phase_decision("1", 15 * ei, cfg, collapse, metrics, early) == "COMPLETE"
    assert phase_decision("1", 40 * ei, cfg, dict(collapse, mean_std=.5), metrics, early) == "FAILED_GATE"
    assert phase_decision("2a", 8 * ei, cfg, collapse, metrics, early) == "COMPLETE"
    assert phase_decision("2a", 10 * ei, cfg, collapse,
                          dict(metrics, delta_auc=0., gain_gap=0.), early) == "K1_EARLY_STOP"
    assert phase_decision("2b", 6 * ei, cfg, collapse, metrics, early,
                          baseline=dict(auc=.91, delta=.006)) == "REJECTED_2B"


def test_failed_2b_selects_full_best_2a_checkpoint(cfg, tmp_path):
    directory = tmp_path / "run"
    trainer = Trainer(cfg, fixture_data(cfg), directory)
    assert trainer.run(max_steps=5) == "PAUSED"
    assert trainer.phase == "2b"
    fallback = read_checkpoint(directory / trainer.best_phase2a)
    assert not trainer._finish("REJECTED_2B", "2b")
    selected = read_checkpoint(directory / "selected-2a.pt")
    attempted = read_checkpoint(directory / "end-2b.pt")
    assert selected["phase"] == "2a" and attempted["status"] == "REJECTED_2B"
    assert tensor_error(selected["model"], fallback["model"]) == 0
    assert tensor_error(selected["optimizers"], fallback["optimizers"]) == 0
    assert tensor_error(trainer.model.state_dict(), fallback["model"]) == 0


def test_resume_checkpoint_at_phase_boundary(cfg, tmp_path):
    directory = tmp_path / "run"
    data = fixture_data(cfg)
    trainer = Trainer(cfg, data, directory)
    assert trainer.run(max_steps=2) == "PAUSED"
    before_transition = directory / "step-000000002.pt"
    assert read_checkpoint(before_transition)["phase"] == "1"
    resumed = Trainer(cfg, data, directory, resume=before_transition)
    assert resumed.run(max_steps=1) == "PAUSED"
    assert (resumed.phase, resumed.phase_step, resumed.iteration) == ("2a", 1, 3)


def test_auth_gate_and_cli(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"authorization":{"training_authorized":false}}')
    with pytest.raises(PermissionError, match="training_authorized"):
        authorized_data(tmp_path / "missing.npz", manifest)
    manifest.write_text('{"authorization":{"training_authorized":true}}')
    with pytest.raises(PermissionError, match="provenance"):
        authorized_data(tmp_path / "missing.npz", manifest)
    environment = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    output = tmp_path / "cli"
    command = [sys.executable, "-m", "model2.train", "smoke", "--config", str(ROOT / "configs/smoke.yaml")]
    pause = subprocess.run(command + ["--output", str(output), "--max-iterations", "1"],
                           env=environment, capture_output=True, text=True, check=True)
    assert json.loads(pause.stdout)["status"] == "PAUSED"
    resume = subprocess.run(command + ["--resume", str(output / "latest.pt")],
                            env=environment, capture_output=True, text=True, check=True)
    assert json.loads(resume.stdout)["status"] == "COMPLETE"
    validation = subprocess.run([sys.executable, "-m", "model2.train", "validate", "--fixture",
                                  "--config", str(ROOT / "configs/smoke.yaml"), "--resume",
                                  str(output / "latest.pt")], env=environment, capture_output=True,
                                 text=True, check=True)
    assert set(json.loads(validation.stdout)) == {"ito", "model1"}
    cfg = load_config(ROOT / "configs/smoke.yaml")
    reference = Trainer(cfg, fixture_data(cfg), tmp_path / "reference")
    reference.run()
    resumed = read_checkpoint(output / "latest.pt")
    assert tensor_error(reference.model.state_dict(), resumed["model"]) == 0
    assert tensor_error(reference._state()["optimizers"], resumed["optimizers"]) == 0
