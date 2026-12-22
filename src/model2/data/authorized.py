"""Cổng kiểm tra quyền sử dụng dữ liệu và điểm nạp dữ liệu DUY NHẤT của pipeline V2.

authorized_data() kiểm tra quyền sử dụng, fingerprint dữ liệu, rồi TÍNH LẠI split
từ danh sách thành viên và so khớp với split đã lưu. Nếu dữ liệu hoặc split bị
đổi, mọi script đều dừng.

TrainingData, verify_authorization() và authorized_data() được chuyển NGUYÊN VĂN
từ src/model2/train/config.py (bản đầy đủ ở tag archive/full-models).
"""

import json
from dataclasses import dataclass
from pathlib import Path

from model2.data.cache import EmbeddingCache, load_cache
from model2.data.splits import model1_split
from model2.io import fingerprint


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
