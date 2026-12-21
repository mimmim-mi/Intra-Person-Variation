"""Trainer của ITO-Net: vòng lặp theo bước, vòng đời các pha, rollback và resume tái lập.

Thuộc hướng KHẢO SÁT ITO-Net (báo cáo mục 3.4.1), không thuộc Model 2 cuối cùng (V2).
"""

import json
import math
import random
import subprocess
from dataclasses import fields
from time import monotonic

import numpy as np
import torch

from model2.data.sampler import EpisodeSampler
from model2.data.splits import model1_split, validate_split
from model2.losses.population import collapse_diagnostics, gradient_norm
from model2.models import ridge
from model2.models.model import ITONet
from model2.models.verification import normalized_population_cost

from .checkpoint import CheckpointStore, fingerprint, read_checkpoint, restore_rng, rng_state
from .config import verify_authorization
from .monitoring import RidgeMonitor, Stability, working_set_mib
from .optimizers import adamw
from .phases import PHASES, phase_decision
from .schedulers import WarmupCosine
from .state_cache import AdapterCache
from .validation import Validation


def _git_commit():
    """Mã commit git hiện tại (ghi vào checkpoint để truy vết)."""
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _components(loss):
    """Chuyển các thành phần loss thành số thực để ghi log."""
    return {field.name: float(value.detach()) if isinstance(value, torch.Tensor) else value
            for field in fields(loss) if (value := getattr(loss, field.name)) is not None}


class Trainer:
    """Điều phối huấn luyện: lấy mẫu episode, forward, loss, cập nhật, đánh giá định kỳ, lưu checkpoint."""
    def __init__(self, cfg, data, directory, *, resume=None, initialize=None, phase="1"):
        self.cfg = cfg
        if cfg["profile"] not in ("official", "pilot", "smoke"):
            raise ValueError("Unknown training profile")
        for key in ("threads", "evaluation_interval", "checkpoint_interval", "archive_interval", "monitor_interval"):
            if not isinstance(cfg[key], int) or cfg[key] < 1:
                raise ValueError(f"{key} must be a positive integer")
        for name, owners in zip(PHASES, ({"a"}, {"b"}, {"a", "b"})):
            if set(cfg["phases"][name]) != owners | {"iterations"}:
                raise ValueError(f"Invalid optimizer ownership for phase {name}")
        self.cache, self.split, manifests = data.cache, data.split, data.validation
        fixture = self.cache.source_sha256 == "internal-fixture"
        if fixture != (cfg["profile"] == "smoke"):
            raise ValueError("Fixture and real-data profiles must stay separate")
        if not fixture:
            verify_authorization(data.authorization)
            if data.authorization["source_sha256"] != self.cache.source_sha256:
                raise ValueError("Authorization does not match the cache source SHA-256")
            if not data.membership or model1_split(self.cache, **data.membership, seed=data.split_seed,
                                                   rule=data.split_rule) != self.split:
                raise ValueError("Official split is missing or does not match recovered membership")
        validate_split(self.cache, self.split)
        self.keys = dict(dataset=self.cache.fingerprint(), split=fingerprint(self.split),
                         config=fingerprint(cfg), validation=fingerprint(
                             [[m["fingerprint"] for m in group] for group in (manifests, data.light_validation)]))
        self.git_commit = _git_commit()
        self.validator = Validation(self.cache, manifests, self.split["validation"],
                                    batch_size=cfg["validation"]["batch_size"])
        self.light_validator = (Validation(self.cache, data.light_validation, self.split["validation"],
                                           batch_size=cfg["validation"]["batch_size"])
                                if data.light_validation else None)
        torch.set_num_threads(cfg["threads"])
        torch.use_deterministic_algorithms(True)
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        self.model = ITONet()
        self.sampler = EpisodeSampler(self.cache, self.split["train"], seed=cfg["seed"], **cfg["sampler"])
        _, self.identities = np.unique(self.cache.identity_ids, return_inverse=True)
        self.adapter_cache = AdapterCache(cfg["adapter_cache_rows"])
        self.history = []
        self.iteration = self.attempts = 0
        self.elapsed = self.last_archive = 0.
        self.baseline = None
        self.best_phase2a = None
        self.status = "RUNNING"
        if resume is not None:
            state = read_checkpoint(resume)
            self._check(state)
            self.store = CheckpointStore(directory, run_id=state["run_id"])
            self._restore(state)
        else:
            if phase != "1" and initialize is None:
                raise ValueError("A later phase requires a completed preceding checkpoint")
            state = read_checkpoint(initialize) if initialize is not None else None
            if state is not None:
                self._check(state)
                if phase == "1" or state["phase"] != PHASES[PHASES.index(phase) - 1] or state["status"] != "COMPLETE":
                    raise ValueError("Initialization checkpoint must complete the preceding phase")
                self.model.load_state_dict(state["model"])
                if phase == "2b":
                    if state["early"]["metrics"] is None:
                        raise ValueError("Missing best phase 2a validation metrics")
                    self.baseline = self._baseline(state["early"]["metrics"])
            self.store = CheckpointStore(directory)
            if state is not None and phase == "2b":
                self.best_phase2a = "baseline-2a.pt"
                self.store.save("baseline-2a", state)
            self._phase(phase)
            self._save_recovery()

    def _check(self, state):
        for name, value in self.keys.items():
            if state["fingerprints"].get(name) != value:
                raise ValueError(f"Checkpoint {name} fingerprint mismatch")

    def _phase(self, phase):
        self.phase, self.phase_step = phase, 0
        self.model.set_phase(phase)
        self.model.train()
        self.optimizers, self.schedulers = {}, {}
        config = self.cfg["phases"][phase]
        for name, block in zip(("a", "b"), self.model.blocks()):
            if name in config:
                settings = config[name]
                optimizer = adamw(block, lr=settings["peak"], weight_decay=settings["weight_decay"])
                self.optimizers[name] = optimizer
                self.schedulers[name] = WarmupCosine(optimizer, peak=settings["peak"], minimum=settings["minimum"],
                    warmup=settings["warmup"], total=config["iterations"])
        self.stability = Stability()
        self.early = dict(best=None, stale=0, metrics=None, checkpoint=None)
        self.rollbacks = 0
        self.adapter_cache.invalidate()
        if phase == "2a" and self.adapter_cache.max_rows > 0:
            self.adapter_cache.bind(self.model.population, self.keys["dataset"], self.keys["config"])

    def _state(self):
        return dict(model=self.model.state_dict(), optimizers={k: v.state_dict() for k, v in self.optimizers.items()},
                    schedulers={k: v.state_dict() for k, v in self.schedulers.items()},
                    sampler=self.sampler.state_dict(), rng=rng_state(), phase=self.phase,
                    iteration=self.iteration, phase_step=self.phase_step, attempts=self.attempts,
                    history=self.history, early=self.early, baseline=self.baseline, best_phase2a=self.best_phase2a,
                    rollbacks=self.rollbacks, stability=self.stability.state_dict(), elapsed=self.elapsed,
                    last_archive=self.last_archive, status=self.status, fingerprints=self.keys,
                    recovery=self.recovery, git_commit=self.git_commit,
                    cache=dict(key=self.adapter_cache.key, rows=self.adapter_cache.max_rows))

    def save(self, name):
        return self.store.save(name, self._state())

    def _save_recovery(self):
        self.recovery = f"recovery-{self.phase}-{self.attempts:09d}.pt"
        self.save(self.recovery[:-3])

    def _restore(self, state):
        self.model.load_state_dict(state["model"])
        self._phase(state["phase"])
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][name])
            self.schedulers[name].load_state_dict(state["schedulers"][name])
        for name in ("phase_step", "iteration", "attempts", "history", "early", "baseline", "best_phase2a",
                     "rollbacks", "elapsed", "last_archive", "status", "recovery"):
            setattr(self, name, state[name])
        if state["cache"] != dict(key=self.adapter_cache.key, rows=self.adapter_cache.max_rows):
            raise ValueError("Checkpoint adapter cache fingerprint mismatch")
        self.git_commit = state["git_commit"]
        self.stability.load_state_dict(state["stability"])
        self.sampler.load_state_dict(state["sampler"])
        restore_rng(state["rng"])

    def _rollback(self):
        count = self.rollbacks + 1
        multipliers = {k: v.multiplier * .5 for k, v in self.schedulers.items()}
        operational = self.attempts, self.elapsed, self.last_archive, self.history
        recovery = read_checkpoint(self.store.directory / self.recovery)
        self._check(recovery)
        if recovery["run_id"] != self.store.run_id or recovery["phase"] != self.phase:
            raise ValueError("Recovery checkpoint does not belong to this run and phase")
        self._restore(recovery)
        self.attempts, self.elapsed, self.last_archive, self.history = operational
        self.rollbacks = count
        for name, scheduler in self.schedulers.items():
            scheduler.multiplier = multipliers[name]
            if self.phase_step:
                scheduler.apply(self.phase_step)
        event = dict(event="rollback", attempt=self.attempts, count=count, phase=self.phase)
        self.history.append(event)
        self._log(event)
        if count >= 3:
            self.status = "UNSTABLE"
        self.save("latest")

    def _step(self):
        start = monotonic()
        batch = next(self.sampler)
        rows = batch.sample_indices
        x = torch.from_numpy(self.cache.embeddings[rows])
        a, b, am, bm, labels = (torch.from_numpy(getattr(batch, name)) for name in
                                ("a_indices", "b_indices", "a_mask", "b_mask", "labels"))
        ids = torch.from_numpy(self.identities[rows])
        duplicates = torch.from_numpy(self.cache.duplicate_groups[rows])
        cached = self.adapter_cache.gather(self.model.population.adapter, x, rows) if self.adapter_cache.key else None
        self.phase_step += 1
        self.iteration += 1
        self.attempts += 1
        rates = {name: scheduler.apply(self.phase_step) for name, scheduler in self.schedulers.items()}
        monitored = self.phase_step % self.cfg["monitor_interval"] == 0
        monitor = RidgeMonitor(monitored)
        token = ridge.factor_observer.set(monitor.factor)
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=True)
        grad = {}
        loss_value = None
        la = lb = output = None
        error = None
        try:
            output = self.model(x, a, b, am, bm, cached_state=cached)
            if monitored and output.operators is not None:
                operators = output.operators
                zeta = output.population.cache.sources.operator.detach()
                za = zeta[a.masked_fill(~am, 0)]
                zb = zeta[b.masked_fill(~bm, 0)]
                monitor.residual(operators.a_with_a, za, output.gamma_a, am)
                monitor.residual(operators.a_with_b, za, output.gamma_b, am)
                monitor.residual(operators.b_with_a, zb, output.gamma_a, bm)
                monitor.residual(operators.b_with_b, zb, output.gamma_b, bm)
            la = self.model.loss_a(output, labels, ids) if "a" in self.optimizers else None
            lb = self.model.loss_b(output, labels, identities=ids, duplicate_groups=duplicates,
                                   split="train") if "b" in self.optimizers else None
            loss = sum(component.total for component in (la, lb) if component is not None)
            if torch.isfinite(loss):
                loss_value = float(loss.detach())
                loss.backward()
                for name, optimizer in self.optimizers.items():
                    params = [p for group in optimizer.param_groups for p in group["params"]]
                    clip = self.cfg["phases"][self.phase][name]["clip"]
                    norm = torch.nn.utils.clip_grad_norm_(params, clip)
                    grad[name] = float(norm)
            finite = loss_value is not None and all(map(math.isfinite, grad.values()))
            if not finite:
                error = "Nonfinite loss" if loss_value is None else "Nonfinite gradient"
        except (RuntimeError, ValueError) as exc:
            if not any(word in str(exc).lower() for word in ("nonfinite", "nan", "cholesky", "mathematical bounds", "inf")):
                raise
            finite, error = False, str(exc)
        finally:
            ridge.factor_observer.reset(token)
        if finite:
            for optimizer in self.optimizers.values():
                optimizer.step()
            self._update_statistics(output, labels, ids)
        duration = monotonic() - start
        record = dict(iteration=self.iteration, phase=self.phase, phase_step=self.phase_step,
                      sample_hash=fingerprint(rows.tolist()), loss=loss_value, lr=rates, finite=finite,
                      gradients={k: v if math.isfinite(v) else None for k, v in grad.items()}, error=error,
                      seconds=duration, iterations_per_second=1 / max(duration, 1e-9), **monitor.report())
        if finite:
            record.update(a=_components(la) if la else None, b=_components(lb) if lb else None)
            if lb:
                record.update(cross_gain=float(output.cross_gain.detach().mean()),
                              within_gain=float(output.within_gain.detach().mean()),
                              personal_operator_grad=float(gradient_norm(self.model.personal_operator.parameters())))
            if monitored or self.phase_step % self.cfg["evaluation_interval"] == 0 or self.phase_step == self.cfg["phases"][self.phase]["iterations"]:
                sources = output.population.cache.sources
                record["collapse"] = {k: float(v) for k, v in collapse_diagnostics(sources, ids).items()}
                record["state_variance"] = float(sources.state.detach().var(dim=0, unbiased=False).mean())
                record["working_set_mib"] = working_set_mib()
        self.history.append(record)
        return record, self.stability.observe(finite, loss_value)

    @torch.no_grad()
    def _update_statistics(self, output, labels, ids):
        if "a" in self.optimizers:
            # Distances and normalized population scores come from the pre-step forward snapshot.
            state = output.population.cache.sources.state
            i, j = torch.triu_indices(len(ids), len(ids), 1)
            matched = ids[i] == ids[j]
            same = (state[i[matched]] - state[j[matched]]).square().sum(-1)
            population = output.population
            ab = normalized_population_cost(population.a_to_b, output.stats)
            ba = normalized_population_cost(population.b_to_a, output.stats)
            negative = labels[:, None, None] == 0
            costs = torch.cat((ab[population.a_to_b.mask & negative], ba[population.b_to_a.mask & negative]))
            self.model.evidence_ema.update(split="train", training_authorized=True, same_squared=same,
                                           different_population=costs.clamp_min(0), relation_squared=same)
        if "b" in self.optimizers:
            self.model.distance_bins.update(output.nearest_distance, labels, output.personal_eligible,
                                            split="train", training_authorized=True)

    @staticmethod
    def _baseline(metrics):
        return dict(auc=metrics["overall"]["population"].get("roc_auc"), delta=metrics["delta_auc"])

    def _validate(self, record):
        report = self.validator.run(self.model, full=self.phase != "1")
        metrics = report["ito"] if "ito" in report else next(iter(report.values()))
        record["validation"] = report
        objective = metrics["delta_auc"] if self.phase != "1" else metrics["overall"]["population"].get("eer")
        if objective is not None:
            objective = -objective if self.phase == "1" else objective
            if self.early["best"] is None or objective > self.early["best"]:
                name = f"best-{self.phase}-{self.attempts:09d}"
                self.early = dict(best=objective, stale=0, metrics=metrics, checkpoint=f"{name}.pt")
                self.save(name)
            else:
                self.early["stale"] += 1
        if record["finite"] and not self.stability.streak and not any(self.stability.errors):
            self._save_recovery()
        return phase_decision(self.phase, self.phase_step, self.cfg, record.get("collapse"), metrics,
                              self.early, self.baseline)

    def _log(self, record):
        with (self.store.directory / "events.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, allow_nan=False) + "\n")

    def _finish(self, decision, stop_after):
        self.status = decision
        phase = self.phase
        if phase == "2a" and self.early["metrics"] is not None:
            self.baseline = self._baseline(self.early["metrics"])
            self.best_phase2a = self.early["checkpoint"]
            if decision == "COMPLETE":
                best = read_checkpoint(self.store.directory / self.best_phase2a)
                self.store.save("accepted-2a", dict(best, status="COMPLETE"))
        self.save(f"end-{phase}")
        if phase == "2b" and decision in ("REJECTED_2B", "INCONCLUSIVE", "UNSTABLE") and self.best_phase2a:
            fallback = read_checkpoint(self.store.directory / self.best_phase2a)
            self.store.save("selected-2a", dict(fallback, status="COMPLETE"))
            # Keep latest/end artifacts internally consistent with the attempted 2b state.
            self.save("latest")
            self._restore(fallback)
            self.status = decision
            return False
        if decision != "COMPLETE" or phase == stop_after or phase == "2b":
            self.save("latest")
            return False
        if phase == "2a" and self.best_phase2a:
            self.model.load_state_dict(read_checkpoint(self.store.directory / self.best_phase2a)["model"])
        self.status = "RUNNING"
        self._phase(PHASES[PHASES.index(phase) + 1])
        self._save_recovery()
        self.save("latest")
        return True

    def run(self, *, max_steps=None, stop_after="2b"):
        start = monotonic()
        previous = self.elapsed
        attempts = self.attempts
        if self.status == "RUNNING" and self.history:
            last = self.history[-1]
            # A periodic/best checkpoint can predate publication of the transition.
            if (last.get("phase") == self.phase and last.get("phase_step") == self.phase_step
                    and "validation" in last):
                report = last["validation"]
                metrics = report["ito"] if "ito" in report else next(iter(report.values()))
                decision = phase_decision(self.phase, self.phase_step, self.cfg, last.get("collapse"),
                                          metrics, self.early, self.baseline)
                if decision and not self._finish(decision, stop_after):
                    return self.status
        while self.status == "RUNNING":
            if (max_steps is not None and self.attempts - attempts >= max_steps
                    or self.cfg["max_seconds"] and previous + monotonic() - start >= self.cfg["max_seconds"]):
                break
            record, rollback = self._step()
            self.elapsed = previous + monotonic() - start
            if rollback:
                self._log(record)
                self._rollback()
                if self.status == "UNSTABLE":
                    self._finish(self.status, stop_after)
                if self.status != "RUNNING":
                    return self.status
                continue
            cap = self.cfg["phases"][self.phase]["iterations"]
            decision = None
            if self.phase_step % self.cfg["evaluation_interval"] == 0 or self.phase_step == cap:
                decision = self._validate(record)
                self.elapsed = previous + monotonic() - start
            elif self.light_validator and self.phase_step % self.cfg["validation"]["light_interval"] == 0:
                record["light_validation"] = self.light_validator.run(self.model, full=self.phase != "1")
            self._log(record)
            if self.attempts % self.cfg["checkpoint_interval"] == 0:
                self.save(f"step-{self.attempts:09d}")
            if (self.attempts % self.cfg["archive_interval"] == 0
                    or self.elapsed - self.last_archive >= self.cfg["archive_seconds"]):
                self.last_archive = self.elapsed
                self.save(f"archive-{self.attempts:09d}")
            if decision and not self._finish(decision, stop_after):
                return self.status
        self.save("latest")
        return "PAUSED" if self.status == "RUNNING" else self.status
