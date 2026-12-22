"""Fixture nội bộ cho test: đọc cấu hình YAML và dựng dữ liệu giả lập nhỏ.

_merge(), load_config() và fixture_data() được chuyển NGUYÊN VĂN từ
src/model2/train/config.py (bản đầy đủ ở tag archive/full-models). Chúng chỉ phục
vụ test, không dùng dữ liệu thật. configs/smoke.yaml kế thừa configs/base.yaml.
"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from model2.data.authorized import TrainingData
from model2.data.cache import EmbeddingCache
from model2.eval.protocols import build_protocol


def _merge(base, overrides):
    """Gộp đệ quy cấu hình con vào cấu hình cha (hỗ trợ khóa extends trong YAML)."""
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def load_config(path):
    """Đọc YAML, hỗ trợ kế thừa qua khóa extends."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    cfg = cfg.get("ito", cfg)
    parent = cfg.pop("extends", None)
    return _merge(load_config(path.parent / parent), cfg) if parent else cfg


def fixture_data(cfg):
    """Construct an isolated, internal fixture. This path accepts no dataset files."""
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["sampler"]["identities_per_batch"] + 2
    ids = [f"fixture-{i:03d}" for i in range(n)]
    x = rng.standard_normal((8 * n, 512), dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    rows = np.arange(len(x))
    cache = EmbeddingCache(x, np.repeat(ids, 8), np.asarray([str(i) for i in rows]),
                           rows, rows.copy(), "internal-fixture")
    split = dict(train=ids[:-2], validation=ids[-2:], test=[], excluded=[])
    count = cfg["validation"]["fixture_genuine"]
    manifests = [build_protocol(cache, split["validation"], split="validation", protocol=protocol,
                                genuine_per_cell=count, impostors_per_genuine=2, seed=cfg["seed"])
                 for protocol in ("ito", "model1")]
    return TrainingData(cache, split, tuple(manifests))
