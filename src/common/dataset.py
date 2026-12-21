"""Định dạng NPZ nghiêm ngặt và trial xác thực tách theo danh tính cho pipeline M2-Learned.

Thuộc pipeline M2-Learned CŨ (trước ITO-Net), chỉ chạy trên dữ liệu tổng hợp; không thuộc Model 2 cuối cùng (V2) và không có trong báo cáo.
"""
import hashlib
import json
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class Embeddings:
    """Bộ embedding [N, 512] float32 kèm danh tính và mã mẫu; kiểm tra hợp lệ khi tạo."""
    x: np.ndarray
    identities: np.ndarray
    samples: np.ndarray
    synthetic: bool = False

    def __post_init__(self):
        self.x = np.asarray(self.x, dtype=np.float32)
        self.identities = np.asarray(self.identities).astype(str)
        self.samples = np.asarray(self.samples).astype(str)
        if self.x.ndim != 2 or self.x.shape[1] != 512 or len(self.x) == 0:
            raise ValueError("embeddings must be nonempty [M,512]")
        if self.identities.shape != (len(self.x),) or self.samples.shape != (len(self.x),):
            raise ValueError("identity_ids/sample_ids must have shape [M]")
        if len(set(self.samples)) != len(self.x):
            raise ValueError("sample_ids must be unique")
        if not np.isfinite(self.x).all() or not np.allclose(np.linalg.norm(self.x, axis=1), 1, atol=1e-3):
            raise ValueError("Expected finite, L2-normalized ArcFace embeddings")

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data['embeddings'], data['identity_ids'], data['sample_ids'],
                       bool(data['synthetic'].item()) if 'synthetic' in data else False)

    def fingerprint(self):
        h = hashlib.sha256(self.x.tobytes())
        h.update(json.dumps([self.identities.tolist(), self.samples.tolist()]).encode())
        return h.hexdigest()


def split_identities(data, seed=42, ratios=(0.6, 0.2, 0.2)):
    """Chia danh tính ngẫu nhiên theo tỷ lệ 60/20/20 (seed 42)."""
    ids = np.unique(data.identities)
    if len(ids) < 6 or len(ratios) != 3 or min(ratios) <= 0 or not np.isclose(sum(ratios), 1):
        raise ValueError("Need >=6 identities and three positive ratios summing to 1")
    ids = np.random.default_rng(seed).permutation(ids)
    a = max(2, int(len(ids) * ratios[0]))
    b = max(2, int(len(ids) * ratios[1]))
    if len(ids) - a - b < 2:
        a = len(ids) - b - 2
    split = dict(zip(('train', 'validation', 'test'), [ids[:a].tolist(), ids[a:a+b].tolist(), ids[a+b:].tolist()]))
    validate_split(data, split)
    return split


def validate_split(data, split):
    """Kiểm tra ba tập có ít nhất 2 danh tính mỗi tập và không giao nhau."""
    groups = [set(split[k]) for k in ('train', 'validation', 'test')]
    if any(len(g) < 2 for g in groups) or any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError("Splits must contain >=2 identities each and be disjoint")
    if set.union(*groups) != set(data.identities):
        raise ValueError("Split identities do not match dataset")


def make_trials(data, identities, sizes=(2, 3, 5, 10), per_size=200, seed=42, semi_hard=False):
    """Exactly balanced per N; positive probe is excluded; semi-hard uses enrollment cosine only."""
    if per_size < 2 or per_size % 2 or not sizes or min(sizes) < 1:
        raise ValueError("per_size must be positive and even; sizes >=1")
    rng = np.random.default_rng(seed)
    pool = {str(k): np.flatnonzero(data.identities == k) for k in identities}
    if len(pool) < 2 or any(len(v) == 0 for v in pool.values()):
        raise ValueError("Need >=2 nonempty identities")
    trials = []
    for n in sizes:
        eligible = [k for k, v in pool.items() if len(v) >= n + 1]
        if not eligible:
            raise ValueError(f"No identity has N+1={n+1} samples; configure smaller N")
        for j in range(per_size):
            identity = str(rng.choice(eligible))
            chosen = rng.choice(pool[identity], n + 1, replace=False)
            enrollment, positive = chosen[:n], int(chosen[n])
            label = int(j % 2 == 0)
            probe = positive
            if not label:
                candidates = np.concatenate([v for k, v in pool.items() if k != identity])
                if semi_hard:
                    m = data.x[enrollment].mean(0)
                    similarities = data.x[candidates] @ (m / max(np.linalg.norm(m), 1e-12))
                    pos_score = float(data.x[positive] @ (m / max(np.linalg.norm(m), 1e-12)))
                    valid = np.flatnonzero(similarities < pos_score)
                    # Choose the closest negative still below the positive; random fallback.
                    probe = int(candidates[valid[np.argmax(similarities[valid])]]) if len(valid) else int(rng.choice(candidates))
                else:
                    probe = int(rng.choice(candidates))
            trials.append({'enrollment': data.samples[enrollment].tolist(), 'probe': str(data.samples[probe]),
                           'label': label, 'n': int(n)})
    return trials


class EpisodeDataset(Dataset):
    """Dataset PyTorch trả về (enrollment, probe, nhãn) cho từng trial, chỉ trên danh tính cho phép."""
    def __init__(self, data, trials, allowed_identities):
        self.data, self.trials = data, trials
        index = {s: i for i, s in enumerate(data.samples)}
        allowed = set(allowed_identities)
        self.rows = []
        for t in trials:
            e = [index[s] for s in t['enrollment']]
            p = index[t['probe']]
            if len(e) != t['n'] or not e or len(set(e)) != len(e) or p in e:
                raise ValueError("Invalid enrollment/probe trial")
            identity = data.identities[e[0]]
            if any(data.identities[i] != identity for i in e):
                raise ValueError("Enrollment mixes identities")
            if t['label'] not in (0, 1) or int(data.identities[p] == identity) != t['label']:
                raise ValueError("Trial label disagrees with identities")
            if any(data.identities[i] not in allowed for i in e + [p]):
                raise ValueError("Trial leaks outside allowed split")
            self.rows.append((e, p, t['label']))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        e, p, label = self.rows[idx]
        return torch.from_numpy(self.data.x[e]), torch.from_numpy(self.data.x[p]), torch.tensor(float(label))
