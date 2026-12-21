"""Đóng băng split đã kiểm định và chuẩn bị manifest validation (báo cáo mục 4.1 - 4.2).

Hai hành động:
  split   : đọc danh sách thành viên của Model 1 (kiểm tra SHA-256), đếm ảnh trực
            tiếp từ file PKL đã kiểm định, tạo split theo danh tính và thống kê
            từng tập -> results/dataset/split_manifest.json.
  prepare : sau khi có file xác nhận quyền sử dụng, tạo cache .npz, các manifest
            validation đầy đủ và rút gọn -> data/ito/training_manifest.json.
Tập test chỉ được ghi danh sách danh tính; trial test chỉ được tạo ở T13.
"""

import argparse
import csv
import hashlib
import io
import json
import pickletools
import re
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model2.data.audited_export import load_audited_export
from model2.data.cache import PKL_SHA256, load_cache, save_cache
from model2.data.splits import STRATIFIED_RULE, model1_split, split_membership
from model2.eval.protocols import build_protocol, seal_protocol
from model2.train.checkpoint import fingerprint
from model2.train.config import verify_authorization
from model2.train.monitoring import working_set_mib


def sha(path):
    """SHA-256 của một file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path, expected):
    """Đọc file CSV thành viên của Model 1 sau khi kiểm tra SHA-256."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Model 1 source SHA-256 mismatch: {path}")
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def audited_counts(path):
    """Inspect only the audited binary buffers; never deserialize pickle objects."""
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != PKL_SHA256:
            raise ValueError("Audited PKL SHA-256 mismatch")
        stream.seek(0)
        counts, owners = {}, {}
        identity = None
        for op, arg, _ in pickletools.genops(stream):
            if op.name == "SHORT_BINUNICODE" and re.fullmatch(r"id_\d+", arg):
                identity = arg
            if op.name != "BYTEARRAY8":
                continue
            if not identity or identity in counts or len(arg) % 2048:
                raise ValueError("Unexpected identity buffer in audited PKL")
            vectors = np.frombuffer(arg, dtype="<f4").reshape(-1, 512)
            if not np.isfinite(vectors).all() or not np.allclose(
                    np.linalg.norm(vectors, axis=1), 1, rtol=0, atol=1e-3):
                raise ValueError("Invalid embedding in audited PKL")
            rows = Counter(row.tobytes() for row in vectors)
            for row in rows:
                digest = hashlib.sha256(row).digest()
                if owners.setdefault(digest, identity) != identity:
                    raise ValueError("Exact-vector group crosses identities")
            counts[identity] = dict(embeddings=len(vectors), distinct=len(rows),
                                    duplicate_groups=sum(n > 1 for n in rows.values()))
    return counts


def create_split(cfg):
    """Tạo split và thống kê từ danh sách thành viên đã kiểm định.

    Kiểm tra số ảnh từng danh tính khớp với file PKL; split được tạo hai lần với
    thứ tự đầu vào đảo ngược để chắc chắn kết quả không phụ thuộc thứ tự; tập test
    phải đúng tập test của Model 1.
    """
    rows = read_rows(cfg["raw_split"], cfg["raw_split_sha256"])
    cleaned = read_rows(cfg["cleaned_split"], cfg["cleaned_split_sha256"])
    audit = audited_counts(cfg["pkl"])
    raw = {row["identity"]: row for row in rows}
    clean = [row["identity"] for row in cleaned]
    if (len(raw) != len(rows) or set(raw) != set(audit)
            or any(int(row["n_images"]) != audit[key]["embeddings"] for key, row in raw.items())
            or any(raw.get(row["identity"]) != row for row in cleaned)):
        raise ValueError("Recovered membership or image counts differ from the audited PKL")
    membership = dict(cleaned=sorted(clean),
                      development=sorted(row["identity"] for row in cleaned if row["split"] == "development"),
                      test=sorted(row["identity"] for row in cleaned if row["split"] == "test"),
                      excluded=sorted(set(raw) - set(clean)))
    settings = dict(seed=cfg["seed"], rule=STRATIFIED_RULE)
    counts = {identity: row["distinct"] for identity, row in audit.items()}
    split = split_membership(counts, **membership, **settings)
    assert split == split_membership(dict(reversed(list(counts.items()))), **membership, **settings)
    assert set(membership["test"]) == set(split["test"])
    stats = {}
    for name, identities in split.items():
        sizes = [audit[key]["embeddings"] for key in identities]
        distinct = [counts[key] for key in identities]
        stats[name] = dict(identities=len(identities), embeddings=sum(sizes), distinct=sum(distinct),
                           duplicate_rows=sum(sizes) - sum(distinct),
                           duplicate_groups=sum(audit[key]["duplicate_groups"] for key in identities),
                           eligible_ge8=sum(n >= 8 for n in distinct),
                           images_min_q25_median_q75_max=np.percentile(sizes, [0, 25, 50, 75, 100]).tolist(),
                           distinct_min=min(distinct))
    return dict(membership=membership, membership_verified=True, split=split,
                split_seed=cfg["seed"], split_rule=STRATIFIED_RULE, split_fingerprint=fingerprint(split),
                source_sha256=PKL_SHA256, model1_cleaned_sha256=cfg["cleaned_split_sha256"],
                stats=stats, test_locked=True, authorization={"training_authorized": False})


def validation_manifests(cache, identities, options, seed):
    """Tạo manifest validation đầy đủ cho ITO và 3+1, kèm bản rút gọn để theo dõi nhanh khi huấn luyện."""
    full, light = [], []
    for name in ("ito", "model1"):
        spec = options[name]
        if not 0 < spec["light"] <= spec["full"]:
            raise ValueError("Light validation must be a nonempty subset of full validation")
        size = 1 + spec["impostors_per_genuine"]
        manifest = build_protocol(cache, identities, split="validation", protocol=name,
                                  genuine_per_cell=spec["full"], impostors_per_genuine=size - 1, seed=seed)
        used = Counter()
        subset = []
        for first in range(0, len(manifest["trials"]), size):
            bundle = manifest["trials"][first:first + size]
            cell = (len(bundle[0]["a"]), len(bundle[0]["b"]))
            if used[cell] < spec["light"]:
                subset.extend(bundle)
                used[cell] += 1
        full.append(manifest)
        light.append(seal_protocol(cache, subset, identities, split="validation", protocol=name))
    return full, light


def write(path, data):
    """Ghi JSON vào file mới (chế độ "x": không ghi đè)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def prepare(cfg, authorization_path):
    """Kiểm tra quyền sử dụng, tái tạo split, tạo cache và manifest huấn luyện; lỗi giữa chừng thì xóa cache vừa tạo."""
    authorization = json.loads(Path(authorization_path).read_text(encoding="utf-8-sig"))
    verify_authorization(authorization)
    if authorization["source_sha256"] != PKL_SHA256:
        raise PermissionError("Data authorization must name the audited PKL SHA-256")
    manifest = json.loads(Path(cfg["split_manifest"]).read_text(encoding="utf-8"))
    if manifest != create_split(cfg):
        raise ValueError("Frozen split differs from the independently reconstructed split")
    for key in ("cache", "training_manifest"):
        if Path(cfg[key]).exists():
            raise FileExistsError(cfg[key])
    start = perf_counter()
    cache = load_audited_export(cfg["pkl"])
    import_seconds = perf_counter() - start
    if cache.e4_available:
        raise ValueError("Unexpected raw norm for audited PKL")
    if model1_split(cache, **manifest["membership"], seed=manifest["split_seed"],
                     rule=manifest["split_rule"]) != manifest["split"]:
        raise ValueError("Imported cache does not reproduce the frozen split")
    cache_path = Path(cfg["cache"])
    full, light = validation_manifests(cache, manifest["split"]["validation"], cfg["validation"], cfg["seed"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    save_cache(cache, cache_path)
    try:
        digest = cache.fingerprint()
        if load_cache(cache_path).fingerprint() != digest:
            raise ValueError("Round-trip fingerprint mismatch")
        manifest.update(authorization=authorization, dataset=digest, validation=full, light_validation=light,
                        cache_stats=dict(import_seconds=import_seconds, peak_ram_mib=working_set_mib(peak=True),
                                         bytes=cache_path.stat().st_size, sha256=sha(cache_path), e4=False))
        write(cfg["training_manifest"], manifest)
    except BaseException:
        cache_path.unlink()
        raise


def main():
    """Điểm vào dòng lệnh: python scripts/finalize_ito_dataset.py split|prepare [--authorization FILE]."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("split", "prepare"))
    parser.add_argument("--config", default="configs/dataset.yaml")
    parser.add_argument("--authorization")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8-sig"))
    if args.action == "split":
        write(cfg["split_manifest"], create_split(cfg))
    elif args.authorization:
        prepare(cfg, args.authorization)
    else:
        parser.error("prepare requires a verified authorization JSON")


if __name__ == "__main__":
    main()
