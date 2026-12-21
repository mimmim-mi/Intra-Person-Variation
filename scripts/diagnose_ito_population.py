"""Tìm nơi tín hiệu bị mất trong nhánh Population của ITO-Net (checkpoint Phase 1 đóng băng).

Hướng KHẢO SÁT, không thuộc pipeline Model 2 cuối cùng (V2). So sánh AUC của cosine gốc, cosine sau State Adapter và các điểm năng
lượng; đo gradient; kết quả dùng cho báo cáo mục 4.8 (phân tích gradient).
"""

import csv
import json
import os
import sys
import tempfile
from itertools import chain
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "ito-mpl-diagnosis"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn.functional import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model2.data.sampler import EpisodeSampler
from model2.eval.hypotheses import _groups
from model2.eval.protocols import b0_centroid_cosine, build_protocol
from model2.models.contracts import SourceStates
from model2.models.model import ITONet
from model2.models.population import PopulationCache
from model2.train.checkpoint import read_checkpoint
from model2.train.config import authorized_data
from model2.train.validation import _metrics

ROOT = Path("results/pilot/population_diagnosis")
PHASE = Path("results/pilot/phase1")
STEPS = (0, 500, 1000, 3000, 5000)


def write(name, value):
    """Ghi JSON vào thư mục kết quả chẩn đoán."""
    (ROOT / name).write_text(json.dumps(value, allow_nan=False, indent=2), encoding="utf-8")


def load_model(step):
    """Nạp ITO-Net từ checkpoint Phase 1 tại bước cho trước (0 = khởi tạo)."""
    path = PHASE / (f"milestone-{step:05d}.pt" if step else "recovery-1-000000000.pt")
    state = read_checkpoint(path)
    model = ITONet()
    model.load_state_dict(state["model"])
    return model.eval()


def take(cache, identities):
    """Chỉ số ảnh của các danh tính cho trước và bảng tra ngược từ chỉ số toàn cục sang chỉ số cục bộ."""
    rows = np.flatnonzero(np.isin(cache.identity_ids, identities))
    inverse = np.full(len(cache.embeddings), -1, dtype=np.int64)
    inverse[rows] = np.arange(len(rows))
    return rows, inverse


@torch.inference_mode()
def states(model, embeddings):
    """Biểu diễn sau State Adapter cho mọi embedding, tính theo khối 512."""
    return torch.cat([model.population.adapter(normalize(torch.from_numpy(chunk)))
                      for chunk in np.array_split(embeddings, max(1, (len(embeddings)+511)//512))])


@torch.inference_mode()
def population(model, embeddings):
    """Chạy nhánh Population cho mọi embedding theo khối 128 và ghép kết quả."""
    chunks = [model.population(normalize(torch.from_numpy(chunk)))
              for chunk in np.array_split(embeddings, max(1, (len(embeddings)+127)//128))]
    sources = SourceStates(*(torch.cat([getattr(x.sources, key) for x in chunks])
                             for key in ("state", "dictionary", "operator", "gram")))
    return PopulationCache(sources, torch.cat([x.dictionary_factor for x in chunks]),
                           torch.cat([x.operator_factor for x in chunks]))


def quantiles(x):
    """Các phân vị 0, 5, 25, 50, 75, 95, 100%."""
    return np.quantile(x, [0, .05, .25, .5, .75, .95, 1]).tolist()


def representation(x, ids):
    """Thống kê biểu diễn: phổ covariance, hạng hiệu dụng và tỷ lệ phương sai within / between danh tính."""
    values = x.astype(np.float64)
    centered = values - values.mean(0)
    covariance = centered.T @ centered / (len(values)-1)
    spectrum = np.linalg.eigvalsh(covariance).clip(min=0)[::-1]
    mass = spectrum / spectrum.sum()
    nonzero = mass > 0
    rank = np.exp(-(mass[nonzero] * np.log(mass[nonzero])).sum())
    within_sum, within_count = 0., 0
    for owner in np.unique(ids):
        group = values[ids == owner]
        within_sum += len(group) * ((group - group.mean(0))**2).sum()
        within_count += len(group)*(len(group)-1)//2
    total_count = len(values)*(len(values)-1)//2
    within = within_sum / within_count
    between = (len(values)*(centered**2).sum() - within_sum) / (total_count-within_count)
    return dict(effective_rank=float(rank), std_features=float(np.sqrt(np.diag(covariance)).mean()),
                std_across_features_per_sample=float(values.std(axis=1, ddof=1).mean()),
                feature_variance=quantiles(np.diag(covariance)), norms=quantiles(np.linalg.norm(values, axis=1)),
                within_pair_sq=float(within), between_pair_sq=float(between), ratio=float(within/between),
                singular=np.sqrt(spectrum*(len(values)-1)).tolist(),
                per_feature_variance=np.diag(covariance).tolist())


@torch.inference_mode()
def score_trials(model, manifest, inverse, state_values, cache=None, batch_size=128):
    """Chấm điểm mọi trial của manifest bằng nhiều biểu diễn (B0, cosine trạng thái, điểm D6, D7)."""
    y, all_scores = [], {}
    for trials in _groups(manifest["trials"]).values():
        for start in range(0, len(trials), batch_size):
            batch = trials[start:start+batch_size]
            a, b = (inverse[np.asarray([row[key] for row in batch])] for key in ("a", "b"))
            if (a < 0).any() or (b < 0).any():
                raise ValueError("Trial outside diagnostic cohort")
            y.extend(row["label"] for row in batch)
            outputs = {name: b0_centroid_cosine(x[a], x[b]) for name, x in state_values.items()}
            if cache is not None:
                a, b = torch.from_numpy(a), torch.from_numpy(b)
                stats = model.evidence_ema.snapshot()
                outcome = model.population_head(cache, a, b, torch.ones_like(a, dtype=torch.bool),
                                                torch.ones_like(b, dtype=torch.bool), stats)
                energy = outcome.energy
                weight = outcome.pair_weight
                pseudo = model.population_head.config.pseudo_weight
                tau = model.population_head.temperature
                pseudo_log = np.log(pseudo) - stats.mean_population_cost / tau
                active = weight > 0
                log_pairs = torch.where(active, weight, 1).log() - outcome.pair_cost / tau
                log_pairs = log_pairs.masked_fill(~active, -torch.inf).flatten(1)
                pseudo_post = (pseudo_log - torch.logaddexp(pseudo_log, log_pairs.logsumexp(1))).exp()
                direction = outcome.a_to_b.relation.square().sum(-1)
                outputs.update(D6=-energy.numpy(), D7=outcome.score.numpy(), pseudo_posterior=pseudo_post.numpy(),
                               pseudo_weight=(pseudo/(weight.sum((-2,-1))+pseudo)).numpy(),
                               weight_total=weight.sum((-2,-1)).numpy(),
                               evidence_a=outcome.evidence_a.effective_images.numpy(),
                               evidence_b=outcome.evidence_b.effective_images.numpy(),
                               nearest_distance=direction.amin((-2,-1)).sqrt().numpy(),
                               head_correction=(outcome.score + model.population_head.weight * energy
                                                - model.population_head.bias).numpy())
            for key, value in outputs.items():
                all_scores.setdefault(key, []).append(value)
    return np.asarray(y), {key: np.concatenate(batches) for key, batches in all_scores.items()}


def gradients(model, data, batch):
    """Độ lớn gradient của từng thành phần loss lên từng nhóm tham số trên một batch train."""
    indices = batch.sample_indices
    x = torch.from_numpy(data.cache.embeddings[indices])
    a, b, am, bm, y = (torch.from_numpy(getattr(batch, key)) for key in
                       ("a_indices", "b_indices", "a_mask", "b_mask", "labels"))
    _, ids = np.unique(data.cache.identity_ids[indices], return_inverse=True)
    losses = model.loss_a(model(x, a, b, am, bm, mode="population"), y, torch.from_numpy(ids))
    modules = dict(adapter=model.population.adapter, dictionary=model.population.dictionary,
                   operator=model.population.operator, head=model.population_head)
    parameters = {name: list(module.parameters()) for name, module in modules.items()}
    flat = list(chain.from_iterable(parameters.values()))
    config = model.population_loss_config
    terms = {"population": 1., "verification": 1., "variance": .1*config.variance,
             "covariance": .1*config.covariance, "dictionary": .1*config.dictionary,
             "variance_ratio_penalty": .1*config.variance_ratio, "column_norm": .1*config.column_norm}
    result = {}
    adapter = {}
    for name, weight in terms.items():
        loss = getattr(losses, name)
        grads = torch.autograd.grad(loss, flat, retain_graph=True, allow_unused=True)
        idx = 0
        row = {}
        for part, params in parameters.items():
            selected = grads[idx:idx+len(params)]
            idx += len(params)
            norm = sum(float(g.square().sum()) for g in selected if g is not None)**.5
            row[part] = dict(raw=norm, weighted=weight*norm)
            if part == "adapter":
                adapter[name] = torch.cat([g.flatten() if g is not None else torch.zeros_like(p).flatten()
                                          for g, p in zip(selected, params)])
        result[name] = dict(raw=float(loss.detach()), weighted=float(loss.detach())*weight, grads=row)
    for other in ("population", "variance", "covariance", "dictionary"):
        v, w = adapter["verification"], adapter[other]
        result[other]["adapter_cosine_to_bce"] = float(torch.nn.functional.cosine_similarity(v, w, dim=0))
    return result


def main():
    """Chạy toàn bộ chẩn đoán và ghi kết quả."""
    torch.set_num_threads(6)
    data = authorized_data("data/ito/embeddings.npz", "data/ito/training_manifest.json")
    ROOT.mkdir(parents=True, exist_ok=False)
    val_rows, val_inverse = take(data.cache, data.split["validation"])
    train_rows, train_inverse = take(data.cache, data.split["train"])
    xval = data.cache.embeddings[val_rows]
    batch = next(EpisodeSampler(data.cache, data.split["train"], seed=42))
    fits = [build_protocol(data.cache, data.split["train"], split="validation", protocol=protocol,
                           genuine_per_cell=200, impostors_per_genuine=10, seed=4242)
            for protocol in ("ito", "model1")]
    metrics, diagnostics, generalization = {}, {}, {}
    state_values = {"D0": xval}
    reps = {"D0": representation(xval, data.cache.identity_ids[val_rows])}
    for i, step in enumerate(STEPS):
        model = load_model(step)
        label = f"D{i+1}"
        state_values[label] = states(model, xval).numpy()
        reps[label] = representation(state_values[label], data.cache.identity_ids[val_rows])
        layer = model.population.adapter.norm
        reps[label]["layernorm_weight"] = quantiles(layer.weight.detach().numpy())
        reps[label]["layernorm_bias"] = quantiles(layer.bias.detach().numpy())
        diagnostics[str(step)] = gradients(model, data, batch)
        if step:
            with torch.inference_mode():
                for scope, local_rows, inverse, manifests in (
                    ("train", train_rows, train_inverse, fits),
                    ("validation", val_rows, val_inverse, data.light_validation),
                ):
                    # Encode only rows referenced by the fixed manifest.
                    needed = np.unique([idx for m in manifests for r in m["trials"] for idx in r["a"] + r["b"]])
                    inv = np.full_like(inverse, -1)
                    inv[needed] = np.arange(len(needed))
                    populated = population(model, data.cache.embeddings[needed])
                    for manifest in manifests:
                        y, scores = score_trials(model, manifest, inv, {}, populated)
                        key = manifest["protocol"]
                        generalization.setdefault(str(step), {}).setdefault(key, {})[scope] = _metrics(y, scores["D7"])
                    del populated
        write("representation.json", reps)
        write("gradients.json", diagnostics)
        write("generalization.json", generalization)
        print(f"diagnostics checkpoint {step} done", flush=True)
    model = load_model(5000)
    populated = population(model, xval)
    head, ema = model.population_head, model.evidence_ema.snapshot()
    scoring = dict(w1=float(head.weight.detach()), b0=float(head.bias.detach()), tau=float(head.temperature.detach()),
                   pseudo_weight=head.config.pseudo_weight, h=float(ema.bandwidth), epsilon_squared=float(ema.epsilon_squared),
                   population_cost=float(ema.mean_population_cost), log_distance=float(ema.mean_log_distance))
    score_rows = []
    names = list(state_values) + ["D6", "D7"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for manifest in data.validation:
        name = manifest["protocol"]
        y, values = score_trials(model, manifest, val_inverse, state_values, populated)
        metrics[name] = {k: _metrics(y, values[k]) for k in names}
        scoring[name] = {k: dict(genuine=quantiles(v[y == 1]), impostor=quantiles(v[y == 0]))
                         for k, v in values.items()}
        scoring[name].update(pseudo_dominant=float((values["pseudo_posterior"]>.5).mean()),
                             head_sigmoid_saturation=float((np.abs(values["D7"]) > np.log(99)).mean()),
                             zero_weight=float((values["weight_total"]==0).mean()))
        for k, m in metrics[name].items():
            score_rows.append(dict(protocol=name, diagnostic=k, auc=m["roc_auc"], eer=m["eer"],
                                   tar_0_001=m["operating"]["0.001"]["tar"], far=m["operating"]["0.001"]["far"]))
        if name == "model1":
            for axis, k in zip(axes.flat, names):
                for label, group in ((1,"Genuine"),(0,"Impostor")):
                    axis.hist(values[k][y==label], bins=45, density=True, alpha=.5, label=group)
                axis.set_title(k)
            axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(ROOT / "genuine_impostor_3x1.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for key, rep in reps.items():
        data = np.array(rep["singular"])
        ax.semilogy(np.arange(1,len(data)+1), np.maximum(data/data[0], 1e-10), label=key)
    ax.set(xlabel="Singular-value index", ylabel="Singular value / first singular value")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "singular_spectrum.png", dpi=160)
    write("scoring.json", scoring)
    write("metrics.json", metrics)
    with (ROOT/"metrics.csv").open("x", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=list(score_rows[0]))
        w.writeheader()
        w.writerows(score_rows)


if __name__ == "__main__":
    main()
