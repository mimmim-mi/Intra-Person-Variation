"""Cấu hình huấn luyện và cổng kiểm tra quyền sử dụng dữ liệu.

authorized_data() là điểm nạp dữ liệu DUY NHẤT của mọi script thực nghiệm:
kiểm tra quyền sử dụng, fingerprint dữ liệu, rồi TÍNH LẠI split từ danh sách
thành viên và so khớp với split đã lưu. Nếu dữ liệu hoặc split bị đổi, mọi
script đều dừng.
"""

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from model2.data.cache import EmbeddingCache, load_cache
from model2.data.splits import model1_split
from model2.eval.protocols import build_protocol

from .checkpoint import fingerprint


@dataclass(frozen=True)
class TrainingData:
    """Gói dữ liệu đã xác minh: cache, split, các manifest validation và thông tin quyền sử dụng."""
    cache: EmbeddingCache
    split: dict
    validation: tuple
    light_validation: tuple = ()
    authorization: dict | None = None
    membership: dict | None = None
    split_seed: int = 42
    split_rule: str = "legacy"


def verify_authorization(authorization):
    """Yêu cầu training_authorized = true và đủ thông tin nguồn, điều khoản, người xác minh, SHA-256."""
    if not authorization or authorization.get("training_authorized") is not True:
        raise PermissionError("training_authorized=false or absent; PKL rights are unverified")
    required = ("source", "terms", "verified_by", "verified_on", "source_sha256")
    if not all(isinstance(authorization.get(key), str) and authorization[key].strip() for key in required):
        raise PermissionError("Verified PKL provenance and usage terms are required")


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


def authorized_data(cache_path, manifest_path):
    """Nạp cache và manifest sau khi kiểm tra đầy đủ.

    Kiểm tra: quyền sử dụng; danh sách thành viên đã xác minh; SHA-256 nguồn và
    fingerprint cache; split tính lại phải trùng split và split_fingerprint đã lưu.
    Trả về TrainingData.
    """
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"))
    authorization = manifest.get("authorization", {})
    verify_authorization(authorization)
    if manifest.get("membership_verified") is not True or "membership" not in manifest:
        raise ValueError("Official split membership has not been verified")
    cache = load_cache(cache_path)
    if authorization["source_sha256"] != cache.source_sha256 or manifest.get("dataset") != cache.fingerprint():
        raise ValueError("Authorized dataset fingerprint mismatch")
    split_rule = manifest.get("split_rule", "legacy")
    split = model1_split(cache, **manifest["membership"], seed=manifest.get("split_seed", 42), rule=split_rule)
    if manifest.get("split") != split or manifest.get("split_fingerprint") != fingerprint(split):
        raise ValueError("Official split fingerprint or membership mismatch")
    return TrainingData(cache, split, tuple(manifest["validation"]),
                        tuple(manifest.get("light_validation", ())), authorization,
                        manifest["membership"], manifest.get("split_seed", 42), split_rule)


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
