"""Phan tich bien thien noi ca nhan tren ArcFace embeddings CASIA-WebFace.

Pipeline nay:
1. Kiem dinh schema va chat luong embedding.
2. Do do phan tan theo tung identity va tung anh.
3. Chia development/test theo identity (khong ro ri identity).
4. Danh gia enrollment-probe voi K = 1, 3, 5, 10.
5. Chon threshold tren development va chi danh gia threshold do tren test.
6. Bootstrap theo identity, xuat bang, bieu do va contact sheet.

Chay mac dinh:
    .venv\\Scripts\\python.exe phan_tich_bien_thien_noi_ca_nhan.py

Khong can GPU. Toan bo phep tinh duoc chia block de gioi han RAM.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import os
import pickle
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from PIL import Image, ImageOps
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split


LOGGER = logging.getLogger("intra_personal_variation")
EPS = 1e-12


@dataclass(frozen=True)
class Config:
    embeddings_path: str
    dataset_path: str
    output_dir: str
    seed: int
    dev_fraction: float
    enrollment_sizes: tuple[int, ...]
    repeats: int
    dev_impostor_pairs: int
    test_impostor_pairs: int
    pair_chunk_size: int
    bootstrap_repeats: int
    target_fars: tuple[float, ...]
    exact_pairwise_variation: bool
    contact_sheet_identities: int
    contact_sheet_images_per_identity: int


@dataclass
class ProtocolData:
    identity_ids: list[str]
    templates: np.ndarray
    probes: np.ndarray
    probe_owner: np.ndarray
    probe_names: np.ndarray
    probe_centroid_similarity: np.ndarray


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="Phan tich bien thien noi ca nhan tren ArcFace embeddings."
    )
    parser.add_argument(
        "--embeddings",
        default="casia_webface_arcface_embeddings.pkl",
        help="File pickle embedding.",
    )
    parser.add_argument(
        "--dataset",
        default=str(Path("archive") / "webface_112x112"),
        help="Thu muc anh 112x112, dung de tao contact sheet.",
    )
    parser.add_argument("--output", default="ket_qua_bien_thien_noi_ca_nhan")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-fraction", type=float, default=0.30)
    parser.add_argument("--enrollment-sizes", type=int, nargs="+", default=[1, 3, 5, 10])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--dev-impostor-pairs", type=int, default=200_000)
    parser.add_argument("--test-impostor-pairs", type=int, default=500_000)
    parser.add_argument("--pair-chunk-size", type=int, default=25_000)
    parser.add_argument("--bootstrap-repeats", type=int, default=2_000)
    parser.add_argument("--target-fars", type=float, nargs="+", default=[0.01, 0.001])
    parser.add_argument(
        "--sample-pairwise-variation",
        action="store_true",
        help="Lay mau genuine pairs thay vi tinh chinh xac moi cap trong identity.",
    )
    parser.add_argument("--contact-sheet-identities", type=int, default=12)
    parser.add_argument("--contact-sheet-images-per-identity", type=int, default=5)
    args = parser.parse_args()

    if not 0.0 < args.dev_fraction < 1.0:
        parser.error("--dev-fraction phai nam trong (0, 1).")
    if args.repeats < 1:
        parser.error("--repeats phai >= 1.")
    if any(k < 1 for k in args.enrollment_sizes):
        parser.error("Moi enrollment size phai >= 1.")
    if any(not 0.0 < far < 1.0 for far in args.target_fars):
        parser.error("Moi FAR phai nam trong (0, 1).")

    return Config(
        embeddings_path=args.embeddings,
        dataset_path=args.dataset,
        output_dir=args.output,
        seed=args.seed,
        dev_fraction=args.dev_fraction,
        enrollment_sizes=tuple(sorted(set(args.enrollment_sizes))),
        repeats=args.repeats,
        dev_impostor_pairs=args.dev_impostor_pairs,
        test_impostor_pairs=args.test_impostor_pairs,
        pair_chunk_size=args.pair_chunk_size,
        bootstrap_repeats=args.bootstrap_repeats,
        target_fars=tuple(sorted(set(args.target_fars), reverse=True)),
        exact_pairwise_variation=not args.sample_pairwise_variation,
        contact_sheet_identities=max(0, args.contact_sheet_identities),
        contact_sheet_images_per_identity=max(1, args.contact_sheet_images_per_identity),
    )


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(output_dir / "pipeline.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(stream_handler)
    LOGGER.addHandler(file_handler)


def file_sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest().upper()


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    return vector / max(float(np.linalg.norm(vector)), EPS)


def quantiles(values: np.ndarray, points: Sequence[float]) -> list[float]:
    if values.size == 0:
        return [math.nan for _ in points]
    return [float(x) for x in np.quantile(values, points)]


def load_and_validate_embeddings(path: Path) -> tuple[dict, dict]:
    LOGGER.info("Dang nap embedding: %s", path)
    with path.open("rb") as handle:
        identity_data = pickle.load(handle)

    if not isinstance(identity_data, dict) or not identity_data:
        raise ValueError("Embedding pickle phai la dict khong rong.")

    dimensions: set[int] = set()
    dtypes: set[str] = set()
    total_embeddings = 0
    counts: list[int] = []
    norm_min = math.inf
    norm_max = -math.inf
    norm_sum = 0.0
    nonfinite_count = 0
    duplicate_name_identities: list[str] = []

    for identity, item in identity_data.items():
        if not isinstance(item, dict) or "image_names" not in item or "embeddings" not in item:
            raise ValueError(f"Schema khong hop le tai identity {identity!r}.")
        names = list(item["image_names"])
        embeddings = np.asarray(item["embeddings"])
        if embeddings.ndim != 2:
            raise ValueError(f"Embeddings cua {identity} khong phai ma tran 2D.")
        if len(names) != embeddings.shape[0]:
            raise ValueError(
                f"Lech mapping tai {identity}: {len(names)} ten va {embeddings.shape[0]} vector."
            )
        if embeddings.shape[0] < 2:
            raise ValueError(f"Identity {identity} co it hon 2 embedding.")
        if len(set(names)) != len(names):
            duplicate_name_identities.append(str(identity))

        dimensions.add(int(embeddings.shape[1]))
        dtypes.add(str(embeddings.dtype))
        bad = int(np.count_nonzero(~np.isfinite(embeddings)))
        nonfinite_count += bad
        norms = np.linalg.norm(embeddings, axis=1)
        norm_min = min(norm_min, float(norms.min()))
        norm_max = max(norm_max, float(norms.max()))
        norm_sum += float(norms.sum(dtype=np.float64))
        count = int(embeddings.shape[0])
        counts.append(count)
        total_embeddings += count

        # Giu float32 de tiet kiem RAM; chi chuyen neu file co dtype khac.
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
            item["embeddings"] = embeddings
        item["image_names"] = names

    if len(dimensions) != 1:
        raise ValueError(f"Embedding dimension khong dong nhat: {dimensions}")
    if nonfinite_count:
        raise ValueError(f"Phat hien {nonfinite_count} gia tri NaN/Inf.")
    if norm_min < 0.999 or norm_max > 1.001:
        raise ValueError(
            f"Embedding chua L2-normalize: norm nam trong [{norm_min:.6f}, {norm_max:.6f}]."
        )

    counts_array = np.asarray(counts)
    validation = {
        "identities": len(identity_data),
        "embeddings": total_embeddings,
        "embedding_dimension": next(iter(dimensions)),
        "source_dtypes": sorted(dtypes),
        "images_per_identity_min": int(counts_array.min()),
        "images_per_identity_median": float(np.median(counts_array)),
        "images_per_identity_mean": float(counts_array.mean()),
        "images_per_identity_max": int(counts_array.max()),
        "embedding_norm_min": norm_min,
        "embedding_norm_mean": norm_sum / total_embeddings,
        "embedding_norm_max": norm_max,
        "nonfinite_values": nonfinite_count,
        "duplicate_name_identities": duplicate_name_identities,
    }
    LOGGER.info(
        "Hop le: %d identities, %d embeddings, %d chieu, norm [%.7f, %.7f]",
        validation["identities"],
        validation["embeddings"],
        validation["embedding_dimension"],
        norm_min,
        norm_max,
    )
    return identity_data, validation


def pairwise_genuine_scores(
    embeddings: np.ndarray,
    exact: bool,
    rng: np.random.Generator,
    sample_size: int = 50_000,
) -> np.ndarray:
    n = embeddings.shape[0]
    total_pairs = n * (n - 1) // 2
    if exact or total_pairs <= sample_size:
        matrix = embeddings @ embeddings.T
        rows, cols = np.triu_indices(n, k=1)
        return matrix[rows, cols].astype(np.float32, copy=False)

    first = rng.integers(0, n, size=sample_size)
    second = rng.integers(0, n - 1, size=sample_size)
    second += second >= first
    return np.einsum(
        "ij,ij->i", embeddings[first], embeddings[second], optimize=True
    ).astype(np.float32, copy=False)


def analyze_variation(
    identity_data: dict,
    exact_pairwise: bool,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    LOGGER.info("Dang tinh chi so bien thien theo identity...")
    rng = np.random.default_rng(seed + 100)
    identity_rows: list[dict] = []
    image_columns: dict[str, list] = {
        "identity": [],
        "image_name": [],
        "centroid_similarity": [],
        "centroid_distance": [],
        "within_identity_percentile": [],
    }
    centroids: dict[str, np.ndarray] = {}

    total = len(identity_data)
    for position, (identity, item) in enumerate(identity_data.items(), start=1):
        embeddings = np.asarray(item["embeddings"], dtype=np.float32)
        names = item["image_names"]
        raw_centroid = embeddings.mean(axis=0, dtype=np.float64).astype(np.float32)
        raw_centroid_norm = float(np.linalg.norm(raw_centroid))
        centroid = normalize_vector(raw_centroid).astype(np.float32, copy=False)
        centroids[str(identity)] = centroid
        centroid_scores = (embeddings @ centroid).astype(np.float32, copy=False)
        genuine_scores = pairwise_genuine_scores(
            embeddings, exact=exact_pairwise, rng=rng
        )

        c_q01, c_q05, c_median, c_q95 = quantiles(
            centroid_scores, [0.01, 0.05, 0.50, 0.95]
        )
        p_q01, p_q05, p_median, p_q95 = quantiles(
            genuine_scores, [0.01, 0.05, 0.50, 0.95]
        )
        order = np.argsort(centroid_scores, kind="stable")
        percentiles = np.empty(len(order), dtype=np.float32)
        if len(order) == 1:
            percentiles[order] = 1.0
        else:
            percentiles[order] = np.arange(len(order), dtype=np.float32) / (
                len(order) - 1
            )
        worst_index = int(order[0])
        best_index = int(order[-1])

        identity_rows.append(
            {
                "identity": str(identity),
                "n_images": len(names),
                "centroid_raw_norm": raw_centroid_norm,
                "variation_score": 1.0 - float(centroid_scores.mean()),
                "centroid_similarity_mean": float(centroid_scores.mean()),
                "centroid_similarity_std": float(centroid_scores.std()),
                "centroid_similarity_min": float(centroid_scores.min()),
                "centroid_similarity_q01": c_q01,
                "centroid_similarity_q05": c_q05,
                "centroid_similarity_median": c_median,
                "centroid_similarity_q95": c_q95,
                "centroid_similarity_max": float(centroid_scores.max()),
                "centroid_similarity_below_0_fraction": float(
                    np.mean(centroid_scores < 0.0)
                ),
                "centroid_similarity_below_0_1_fraction": float(
                    np.mean(centroid_scores < 0.1)
                ),
                "centroid_similarity_below_0_2_fraction": float(
                    np.mean(centroid_scores < 0.2)
                ),
                "genuine_pair_count": len(genuine_scores),
                "genuine_similarity_mean": float(genuine_scores.mean()),
                "genuine_similarity_std": float(genuine_scores.std()),
                "genuine_similarity_min": float(genuine_scores.min()),
                "genuine_similarity_q01": p_q01,
                "genuine_similarity_q05": p_q05,
                "genuine_similarity_median": p_median,
                "genuine_similarity_q95": p_q95,
                "genuine_similarity_max": float(genuine_scores.max()),
                "genuine_similarity_below_0_fraction": float(
                    np.mean(genuine_scores < 0.0)
                ),
                "genuine_similarity_below_0_1_fraction": float(
                    np.mean(genuine_scores < 0.1)
                ),
                "genuine_similarity_below_0_2_fraction": float(
                    np.mean(genuine_scores < 0.2)
                ),
                "genuine_similarity_above_0_99_fraction": float(
                    np.mean(genuine_scores > 0.99)
                ),
                "most_atypical_image": names[worst_index],
                "most_atypical_similarity": float(centroid_scores[worst_index]),
                "most_representative_image": names[best_index],
                "most_representative_similarity": float(centroid_scores[best_index]),
            }
        )

        n = len(names)
        image_columns["identity"].extend([str(identity)] * n)
        image_columns["image_name"].extend(names)
        image_columns["centroid_similarity"].extend(centroid_scores.tolist())
        image_columns["centroid_distance"].extend((1.0 - centroid_scores).tolist())
        image_columns["within_identity_percentile"].extend(percentiles.tolist())

        if position % 100 == 0 or position == total:
            LOGGER.info("Bien thien: %d/%d identities", position, total)

    identity_df = pd.DataFrame(identity_rows).sort_values(
        "variation_score", ascending=False, ignore_index=True
    )
    # Cac co nay la heuristic de sap xep uu tien kiem tra thu cong, khong phai
    # ground-truth ve sai nhan hay duplicate.
    identity_df["suspected_label_noise"] = (
        (identity_df["centroid_similarity_q05"] < 0.10)
        | (identity_df["genuine_similarity_below_0_1_fraction"] >= 0.10)
    )
    identity_df["suspected_heavy_near_duplicates"] = (
        identity_df["genuine_similarity_above_0_99_fraction"] >= 0.001
    )
    image_df = pd.DataFrame(image_columns)
    return identity_df, image_df, centroids


def create_identity_split(
    identity_metrics: pd.DataFrame,
    dev_fraction: float,
    seed: int,
) -> pd.DataFrame:
    frame = identity_metrics[["identity", "n_images"]].copy()
    # Stratify theo so anh de hai phan co phan phoi gan nhau.
    bins = pd.qcut(frame["n_images"], q=5, labels=False, duplicates="drop")
    dev_ids, test_ids = train_test_split(
        frame["identity"].to_numpy(),
        train_size=dev_fraction,
        random_state=seed,
        shuffle=True,
        stratify=bins.to_numpy(),
    )
    split_map = {identity: "development" for identity in dev_ids}
    split_map.update({identity: "test" for identity in test_ids})
    frame["split"] = frame["identity"].map(split_map)
    return frame.sort_values(["split", "identity"], ignore_index=True)


def stable_seed(base: int, *parts: int) -> int:
    value = int(base) & 0xFFFFFFFF
    for part in parts:
        value = (value * 1_664_525 + int(part) * 1_013_904_223 + 1_013_904_223) & 0xFFFFFFFF
    return value


def create_enrollment_template(
    enrollment_embeddings: np.ndarray,
    strategy: str = "mean",
) -> np.ndarray:
    """Tao template enrollment theo mot trong ba chien luoc.

    - mean: trung binh tat ca vector roi L2-normalize.
    - medoid: chon anh co mean cosine cao nhat voi cac anh enrollment con lai.
    - trimmed_mean: bo 20% vector xa initial mean nhat, sau do tinh lai mean.
    """
    enrollment_embeddings = np.asarray(enrollment_embeddings, dtype=np.float32)
    if enrollment_embeddings.ndim != 2 or len(enrollment_embeddings) < 1:
        raise ValueError("Enrollment embeddings phai la ma tran 2D khong rong.")
    if strategy == "mean" or len(enrollment_embeddings) == 1:
        vector = enrollment_embeddings.mean(axis=0, dtype=np.float64)
    elif strategy == "medoid":
        similarities = enrollment_embeddings @ enrollment_embeddings.T
        # Tru self-similarity de chi do do trung tam so voi cac anh con lai.
        centrality = (similarities.sum(axis=1) - np.diag(similarities)) / max(
            len(enrollment_embeddings) - 1, 1
        )
        vector = enrollment_embeddings[int(np.argmax(centrality))]
    elif strategy == "trimmed_mean":
        if len(enrollment_embeddings) <= 2:
            vector = enrollment_embeddings.mean(axis=0, dtype=np.float64)
        else:
            initial = normalize_vector(
                enrollment_embeddings.mean(axis=0, dtype=np.float64)
            )
            scores = enrollment_embeddings @ initial
            keep_count = max(2, int(math.floor(0.8 * len(enrollment_embeddings))))
            keep = np.argsort(scores, kind="stable")[-keep_count:]
            vector = enrollment_embeddings[keep].mean(axis=0, dtype=np.float64)
    else:
        raise ValueError(f"Template strategy khong ho tro: {strategy}")
    return normalize_vector(np.asarray(vector)).astype(np.float32, copy=False)


def build_protocol_data(
    identity_data: dict,
    centroids: dict[str, np.ndarray],
    identity_ids: Sequence[str],
    enrollment_size: int,
    seed: int,
    template_strategy: str = "mean",
) -> ProtocolData:
    templates: list[np.ndarray] = []
    probe_arrays: list[np.ndarray] = []
    probe_owners: list[np.ndarray] = []
    probe_names: list[str] = []
    probe_centroid_scores: list[np.ndarray] = []

    for owner, identity in enumerate(identity_ids):
        item = identity_data[identity]
        embeddings = np.asarray(item["embeddings"], dtype=np.float32)
        if embeddings.shape[0] <= enrollment_size:
            raise ValueError(
                f"{identity} co {embeddings.shape[0]} anh, khong du cho K={enrollment_size}."
            )
        identity_rng = np.random.default_rng(stable_seed(seed, owner, enrollment_size))
        permutation = identity_rng.permutation(embeddings.shape[0])
        enrollment_indices = permutation[:enrollment_size]
        probe_indices = permutation[enrollment_size:]
        template = create_enrollment_template(
            embeddings[enrollment_indices], strategy=template_strategy
        )
        templates.append(template)
        probe_arrays.append(embeddings[probe_indices])
        probe_owners.append(np.full(len(probe_indices), owner, dtype=np.int32))
        names = item["image_names"]
        probe_names.extend(names[int(index)] for index in probe_indices)
        probe_centroid_scores.append(
            (embeddings[probe_indices] @ centroids[identity]).astype(np.float32)
        )

    return ProtocolData(
        identity_ids=list(identity_ids),
        templates=np.stack(templates).astype(np.float32, copy=False),
        probes=np.concatenate(probe_arrays, axis=0).astype(np.float32, copy=False),
        probe_owner=np.concatenate(probe_owners),
        probe_names=np.asarray(probe_names, dtype=object),
        probe_centroid_similarity=np.concatenate(probe_centroid_scores),
    )


def genuine_scores(protocol: ProtocolData) -> np.ndarray:
    return np.einsum(
        "ij,ij->i",
        protocol.probes,
        protocol.templates[protocol.probe_owner],
        optimize=True,
    ).astype(np.float32, copy=False)


def sample_impostor_scores(
    protocol: ProtocolData,
    n_pairs: int,
    rng: np.random.Generator,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_identities = len(protocol.identity_ids)
    probe_counts = np.bincount(protocol.probe_owner, minlength=n_identities)
    probe_starts = np.cumsum(np.r_[0, probe_counts[:-1]])
    scores = np.empty(n_pairs, dtype=np.float32)
    source_owners = np.empty(n_pairs, dtype=np.int32)

    for start in range(0, n_pairs, chunk_size):
        end = min(start + chunk_size, n_pairs)
        size = end - start
        source = rng.integers(0, n_identities, size=size, dtype=np.int32)
        local_probe = np.floor(rng.random(size) * probe_counts[source]).astype(np.int64)
        probe_index = probe_starts[source] + local_probe
        target = rng.integers(0, n_identities - 1, size=size, dtype=np.int32)
        target += target >= source
        scores[start:end] = np.einsum(
            "ij,ij->i",
            protocol.probes[probe_index],
            protocol.templates[target],
            optimize=True,
        )
        source_owners[start:end] = source
    return scores, source_owners


def auc_eer(genuine: np.ndarray, impostor: np.ndarray) -> dict:
    labels = np.concatenate(
        [np.ones(len(genuine), dtype=np.uint8), np.zeros(len(impostor), dtype=np.uint8)]
    )
    scores = np.concatenate([genuine, impostor])
    auc_value = float(roc_auc_score(labels, scores))
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=True)
    fnr = 1.0 - tpr
    index = int(np.argmin(np.abs(fpr - fnr)))
    return {
        "auc": auc_value,
        "eer": float((fpr[index] + fnr[index]) / 2.0),
        "eer_threshold": float(thresholds[index]),
    }


def threshold_for_far(impostor: np.ndarray, target_far: float) -> float:
    # method='higher' bao thu hon interpolation o duoi phan vi.
    return float(np.quantile(impostor, 1.0 - target_far, method="higher"))


def rates_by_identity(
    decisions: np.ndarray, owners: np.ndarray, n_identities: int
) -> np.ndarray:
    counts = np.bincount(owners, minlength=n_identities)
    positive = np.bincount(
        owners, weights=decisions.astype(np.float64), minlength=n_identities
    )
    rates = np.full(n_identities, np.nan, dtype=np.float64)
    valid = counts > 0
    rates[valid] = positive[valid] / counts[valid]
    return rates


def bootstrap_mean_ci(
    values: np.ndarray,
    repeats: int,
    rng: np.random.Generator,
    confidence: float = 0.95,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return math.nan, math.nan
    if repeats <= 0:
        mean = float(values.mean())
        return mean, mean
    bootstrap_indices = rng.integers(0, len(values), size=(repeats, len(values)))
    means = values[bootstrap_indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def correlation_safe(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 3 or np.std(x[finite]) == 0 or np.std(y[finite]) == 0:
        return math.nan, math.nan
    return float(pearsonr(x[finite], y[finite]).statistic), float(
        spearmanr(x[finite], y[finite]).statistic
    )


def evaluate_protocols(
    identity_data: dict,
    centroids: dict[str, np.ndarray],
    identity_metrics: pd.DataFrame,
    split_df: pd.DataFrame,
    config: Config,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    dev_ids = sorted(split_df.loc[split_df["split"] == "development", "identity"].tolist())
    test_ids = sorted(split_df.loc[split_df["split"] == "test", "identity"].tolist())
    variation_map = identity_metrics.set_index("identity")["variation_score"].to_dict()

    run_rows: list[dict] = []
    operating_rows: list[dict] = []
    per_identity_rows: list[dict] = []
    probe_repeat_zero_rows: list[pd.DataFrame] = []
    canonical_scores: dict[str, np.ndarray] = {}

    total_jobs = config.repeats * len(config.enrollment_sizes)
    job = 0
    for repeat in range(config.repeats):
        for enrollment_size in config.enrollment_sizes:
            job += 1
            LOGGER.info(
                "Enrollment-probe %d/%d | repeat=%d | K=%d",
                job,
                total_jobs,
                repeat,
                enrollment_size,
            )
            seed = stable_seed(config.seed, repeat, enrollment_size, 700)

            dev_protocol = build_protocol_data(
                identity_data, centroids, dev_ids, enrollment_size, seed
            )
            dev_genuine = genuine_scores(dev_protocol)
            dev_impostor, dev_impostor_owner = sample_impostor_scores(
                dev_protocol,
                config.dev_impostor_pairs,
                np.random.default_rng(stable_seed(seed, 1)),
                config.pair_chunk_size,
            )
            dev_global = auc_eer(dev_genuine, dev_impostor)
            thresholds = {
                far: threshold_for_far(dev_impostor, far) for far in config.target_fars
            }

            del dev_protocol
            gc.collect()

            test_protocol = build_protocol_data(
                identity_data, centroids, test_ids, enrollment_size, seed
            )
            test_genuine = genuine_scores(test_protocol)
            test_impostor, test_impostor_owner = sample_impostor_scores(
                test_protocol,
                config.test_impostor_pairs,
                np.random.default_rng(stable_seed(seed, 2)),
                config.pair_chunk_size,
            )
            test_global = auc_eer(test_genuine, test_impostor)
            run_rows.append(
                {
                    "repeat": repeat,
                    "enrollment_size": enrollment_size,
                    "development_genuine_count": len(dev_genuine),
                    "development_impostor_count": len(dev_impostor),
                    "development_auc": dev_global["auc"],
                    "development_eer": dev_global["eer"],
                    "development_eer_threshold": dev_global["eer_threshold"],
                    "test_genuine_count": len(test_genuine),
                    "test_impostor_count": len(test_impostor),
                    "test_auc": test_global["auc"],
                    "test_eer": test_global["eer"],
                    "test_eer_threshold_descriptive_only": test_global["eer_threshold"],
                    "test_genuine_mean": float(test_genuine.mean()),
                    "test_genuine_std": float(test_genuine.std()),
                    "test_impostor_mean": float(test_impostor.mean()),
                    "test_impostor_std": float(test_impostor.std()),
                }
            )

            n_test_identities = len(test_ids)
            variation = np.asarray([variation_map[x] for x in test_ids], dtype=np.float64)
            for target_far, threshold in thresholds.items():
                dev_far = float(np.mean(dev_impostor >= threshold))
                dev_tar = float(np.mean(dev_genuine >= threshold))
                test_accept_genuine = test_genuine >= threshold
                test_accept_impostor = test_impostor >= threshold
                test_tar = float(np.mean(test_accept_genuine))
                test_far = float(np.mean(test_accept_impostor))
                tar_by_id = rates_by_identity(
                    test_accept_genuine, test_protocol.probe_owner, n_test_identities
                )
                far_by_id = rates_by_identity(
                    test_accept_impostor, test_impostor_owner, n_test_identities
                )
                bootstrap_rng = np.random.default_rng(
                    stable_seed(seed, int(target_far * 1_000_000), 3)
                )
                tar_ci_low, tar_ci_high = bootstrap_mean_ci(
                    tar_by_id, config.bootstrap_repeats, bootstrap_rng
                )
                far_ci_low, far_ci_high = bootstrap_mean_ci(
                    far_by_id, config.bootstrap_repeats, bootstrap_rng
                )
                frr_by_id = 1.0 - tar_by_id
                pearson, spearman = correlation_safe(variation, frr_by_id)
                operating_rows.append(
                    {
                        "repeat": repeat,
                        "enrollment_size": enrollment_size,
                        "target_far": target_far,
                        "threshold_selected_on_development": threshold,
                        "development_observed_far": dev_far,
                        "development_tar": dev_tar,
                        "test_observed_far_micro": test_far,
                        "test_tar_micro": test_tar,
                        "test_frr_micro": 1.0 - test_tar,
                        "test_far_macro": float(np.nanmean(far_by_id)),
                        "test_far_macro_ci95_low": far_ci_low,
                        "test_far_macro_ci95_high": far_ci_high,
                        "test_tar_macro": float(np.nanmean(tar_by_id)),
                        "test_tar_macro_ci95_low": tar_ci_low,
                        "test_tar_macro_ci95_high": tar_ci_high,
                        "variation_frr_pearson": pearson,
                        "variation_frr_spearman": spearman,
                    }
                )
                for identity_index, identity in enumerate(test_ids):
                    per_identity_rows.append(
                        {
                            "repeat": repeat,
                            "enrollment_size": enrollment_size,
                            "target_far": target_far,
                            "identity": identity,
                            "variation_score": variation[identity_index],
                            "genuine_tar": tar_by_id[identity_index],
                            "genuine_frr": frr_by_id[identity_index],
                            "sampled_impostor_far": far_by_id[identity_index],
                        }
                    )

            if repeat == 0:
                key = f"k{enrollment_size}"
                canonical_scores[f"{key}_test_genuine"] = test_genuine
                canonical_scores[f"{key}_test_impostor"] = test_impostor
                strict_far = min(config.target_fars)
                strict_threshold = thresholds[strict_far]
                probe_repeat_zero_rows.append(
                    pd.DataFrame(
                        {
                            "enrollment_size": enrollment_size,
                            "identity": np.asarray(test_ids, dtype=object)[
                                test_protocol.probe_owner
                            ],
                            "image_name": test_protocol.probe_names,
                            "genuine_similarity": test_genuine,
                            "centroid_similarity": test_protocol.probe_centroid_similarity,
                            "target_far": strict_far,
                            "threshold": strict_threshold,
                            "false_rejection": test_genuine < strict_threshold,
                        }
                    )
                )

            del (
                test_protocol,
                dev_genuine,
                dev_impostor,
                dev_impostor_owner,
                test_genuine,
                test_impostor,
                test_impostor_owner,
            )
            gc.collect()

    run_df = pd.DataFrame(run_rows)
    operating_df = pd.DataFrame(operating_rows)
    per_identity_df = pd.DataFrame(per_identity_rows)
    probe_df = pd.concat(probe_repeat_zero_rows, ignore_index=True)
    np.savez_compressed(output_dir / "score_samples_repeat0.npz", **canonical_scores)
    probe_df.to_csv(
        output_dir / "probe_scores_repeat0.csv.gz", index=False, compression="gzip"
    )
    return run_df, operating_df, per_identity_df, canonical_scores


def aggregate_results(run_df: pd.DataFrame, operating_df: pd.DataFrame) -> pd.DataFrame:
    global_summary = (
        run_df.groupby("enrollment_size", as_index=False)
        .agg(
            test_auc_mean=("test_auc", "mean"),
            test_auc_std=("test_auc", "std"),
            test_eer_mean=("test_eer", "mean"),
            test_eer_std=("test_eer", "std"),
            test_genuine_mean=("test_genuine_mean", "mean"),
            test_impostor_mean=("test_impostor_mean", "mean"),
        )
    )
    operating_summary = (
        operating_df.groupby(["enrollment_size", "target_far"], as_index=False)
        .agg(
            threshold_mean=("threshold_selected_on_development", "mean"),
            threshold_std=("threshold_selected_on_development", "std"),
            test_far_micro_mean=("test_observed_far_micro", "mean"),
            test_far_micro_std=("test_observed_far_micro", "std"),
            test_tar_micro_mean=("test_tar_micro", "mean"),
            test_tar_micro_std=("test_tar_micro", "std"),
            test_tar_macro_mean=("test_tar_macro", "mean"),
            test_tar_macro_std=("test_tar_macro", "std"),
            variation_frr_spearman_mean=("variation_frr_spearman", "mean"),
            variation_frr_spearman_std=("variation_frr_spearman", "std"),
        )
    )
    return operating_summary.merge(global_summary, on="enrollment_size", how="left")


def plot_variation(identity_df: pd.DataFrame, image_df: pd.DataFrame, plots_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(identity_df["variation_score"], bins=40, color="#3B82F6", alpha=0.85)
    axes[0].set_title("Identity-level intra-personal variation")
    axes[0].set_xlabel("Variation score = 1 - mean cosine to centroid")
    axes[0].set_ylabel("Number of identities")
    axes[0].grid(alpha=0.2)
    axes[1].hist(
        image_df["centroid_similarity"], bins=60, color="#14B8A6", alpha=0.85
    )
    axes[1].set_title("Image-to-own-centroid similarity")
    axes[1].set_xlabel("Cosine similarity")
    axes[1].set_ylabel("Number of images")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(plots_dir / "01_variation_distributions.png", dpi=180)
    plt.close(fig)

    top = identity_df.head(20).sort_values("variation_score")
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(top["identity"], top["variation_score"], color="#EF4444")
    ax.set_title("20 identities with highest intra-personal variation")
    ax.set_xlabel("Variation score")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(plots_dir / "02_top_variable_identities.png", dpi=180)
    plt.close(fig)


def plot_verification(
    summary_df: pd.DataFrame,
    canonical_scores: dict[str, np.ndarray],
    enrollment_sizes: Iterable[int],
    plots_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for target_far, group in summary_df.groupby("target_far"):
        group = group.sort_values("enrollment_size")
        axes[0].errorbar(
            group["enrollment_size"],
            group["test_tar_micro_mean"],
            yerr=group["test_tar_micro_std"].fillna(0),
            marker="o",
            capsize=4,
            label=f"Target FAR={target_far:g}",
        )
        axes[1].errorbar(
            group["enrollment_size"],
            group["test_far_micro_mean"],
            yerr=group["test_far_micro_std"].fillna(0),
            marker="o",
            capsize=4,
            label=f"Target FAR={target_far:g}",
        )
    axes[0].set_title("Verification TAR vs enrollment size")
    axes[0].set_xlabel("Enrollment images (K)")
    axes[0].set_ylabel("Test TAR")
    axes[0].set_ylim(0, 1.01)
    axes[0].grid(alpha=0.2)
    axes[0].legend()
    axes[1].set_title("Observed test FAR vs enrollment size")
    axes[1].set_xlabel("Enrollment images (K)")
    axes[1].set_ylabel("Observed test FAR (log scale)")
    axes[1].set_yscale("log")
    axes[1].grid(alpha=0.2)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "03_enrollment_size_effect.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    for k in enrollment_sizes:
        genuine = canonical_scores[f"k{k}_test_genuine"]
        impostor = canonical_scores[f"k{k}_test_impostor"]
        labels = np.concatenate(
            [np.ones(len(genuine), dtype=np.uint8), np.zeros(len(impostor), dtype=np.uint8)]
        )
        scores = np.concatenate([genuine, impostor])
        fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=True)
        ax.plot(fpr, tpr, label=f"K={k}, AUC={roc_auc_score(labels, scores):.4f}")
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 1)
    ax.set_ylim(0, 1.01)
    ax.set_title("Test ROC - repeat 0")
    ax.set_xlabel("False Acceptance Rate")
    ax.set_ylabel("True Acceptance Rate")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "04_roc_by_enrollment_size.png", dpi=180)
    plt.close(fig)

    selected_sizes = sorted(set([min(enrollment_sizes), max(enrollment_sizes)]))
    fig, axes = plt.subplots(1, len(selected_sizes), figsize=(7 * len(selected_sizes), 5))
    if len(selected_sizes) == 1:
        axes = [axes]
    for ax, k in zip(axes, selected_sizes):
        genuine = canonical_scores[f"k{k}_test_genuine"]
        impostor = canonical_scores[f"k{k}_test_impostor"]
        ax.hist(genuine, bins=80, density=True, alpha=0.60, label="Genuine")
        ax.hist(impostor, bins=80, density=True, alpha=0.60, label="Impostor")
        ax.set_title(f"Score distributions, K={k}")
        ax.set_xlabel("Cosine similarity")
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(plots_dir / "05_score_distributions.png", dpi=180)
    plt.close(fig)


def plot_variation_vs_frr(
    per_identity_df: pd.DataFrame, target_far: float, plots_dir: Path
) -> None:
    subset = per_identity_df[
        (per_identity_df["repeat"] == 0)
        & (per_identity_df["target_far"] == target_far)
    ]
    enrollment_sizes = sorted(subset["enrollment_size"].unique())
    fig, axes = plt.subplots(1, len(enrollment_sizes), figsize=(5 * len(enrollment_sizes), 4.5))
    if len(enrollment_sizes) == 1:
        axes = [axes]
    for ax, k in zip(axes, enrollment_sizes):
        data = subset[subset["enrollment_size"] == k]
        rho = data[["variation_score", "genuine_frr"]].corr(method="spearman").iloc[0, 1]
        ax.scatter(data["variation_score"], data["genuine_frr"], s=12, alpha=0.45)
        ax.set_title(f"K={k}, Spearman rho={rho:.3f}")
        ax.set_xlabel("Variation score")
        ax.set_ylabel("Identity FRR")
        ax.grid(alpha=0.2)
    fig.suptitle(f"Intra-personal variation vs FRR at target FAR={target_far:g}")
    fig.tight_layout()
    fig.savefig(plots_dir / "06_variation_vs_frr.png", dpi=180)
    plt.close(fig)


def load_image_or_placeholder(path: Path, size: int = 112) -> Image.Image:
    try:
        with Image.open(path) as image:
            return ImageOps.fit(image.convert("RGB"), (size, size)).copy()
    except Exception:
        return Image.new("RGB", (size, size), color=(225, 225, 225))


def create_variation_contact_sheet(
    identity_df: pd.DataFrame,
    image_df: pd.DataFrame,
    dataset_dir: Path,
    output_path: Path,
    n_identities: int,
    images_per_identity: int,
) -> None:
    if n_identities <= 0 or not dataset_dir.is_dir():
        return
    selected_ids = identity_df.head(n_identities)["identity"].tolist()
    fig, axes = plt.subplots(
        n_identities,
        images_per_identity,
        figsize=(2.4 * images_per_identity, 2.2 * n_identities),
        squeeze=False,
    )
    for row_index, identity in enumerate(selected_ids):
        group = image_df[image_df["identity"] == identity].sort_values(
            "centroid_similarity"
        )
        # Uu tien cac outlier; cot cuoi la anh dai dien nhat.
        worst_count = max(1, images_per_identity - 1)
        selected = pd.concat([group.head(worst_count), group.tail(1)]).drop_duplicates(
            "image_name"
        )
        while len(selected) < images_per_identity and len(group) > len(selected):
            candidate = group.iloc[[len(selected)]]
            selected = pd.concat([selected, candidate]).drop_duplicates("image_name")
        for column_index, (_, row) in enumerate(selected.head(images_per_identity).iterrows()):
            ax = axes[row_index, column_index]
            path = dataset_dir / identity / str(row["image_name"])
            ax.imshow(load_image_or_placeholder(path))
            label = "representative" if column_index == images_per_identity - 1 else "outlier"
            ax.set_title(f"{identity} | {label}\ncos={row['centroid_similarity']:.3f}", fontsize=8)
            ax.axis("off")
        for column_index in range(len(selected), images_per_identity):
            axes[row_index, column_index].axis("off")
    fig.suptitle("Highest-variation identities: outliers and representative image", y=0.999)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def create_false_rejection_contact_sheet(
    probe_scores_path: Path,
    dataset_dir: Path,
    output_path: Path,
    max_images: int = 30,
) -> None:
    if not dataset_dir.is_dir() or not probe_scores_path.exists():
        return
    frame = pd.read_csv(probe_scores_path, compression="gzip")
    minimum_k = int(frame["enrollment_size"].min())
    rejected = frame[
        (frame["enrollment_size"] == minimum_k) & frame["false_rejection"]
    ].nsmallest(max_images, "genuine_similarity")
    if rejected.empty:
        return
    columns = 6
    rows = int(math.ceil(len(rejected) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(12, 2.2 * rows), squeeze=False)
    for ax, (_, row) in zip(axes.flat, rejected.iterrows()):
        path = dataset_dir / str(row["identity"]) / str(row["image_name"])
        ax.imshow(load_image_or_placeholder(path))
        ax.set_title(
            f"{row['identity']}\nscore={row['genuine_similarity']:.3f}", fontsize=8
        )
        ax.axis("off")
    for ax in axes.flat[len(rejected) :]:
        ax.axis("off")
    fig.suptitle(f"Lowest genuine scores among false rejections (K={minimum_k})")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def markdown_table(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    selected = frame[list(columns)].copy()
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = []
    for _, row in selected.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                values.append(f"{value:.6f}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join([header, separator, *rows])


def write_report(
    output_dir: Path,
    validation: dict,
    identity_df: pd.DataFrame,
    split_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    config: Config,
    elapsed_seconds: float,
) -> None:
    top_identities = identity_df.head(10)[
        [
            "identity",
            "n_images",
            "variation_score",
            "centroid_similarity_q05",
            "suspected_label_noise",
        ]
    ]
    summary_columns = [
        "enrollment_size",
        "target_far",
        "threshold_mean",
        "test_far_micro_mean",
        "test_tar_micro_mean",
        "test_eer_mean",
        "variation_frr_spearman_mean",
    ]
    report = f"""# Bao cao bien thien noi ca nhan trong xac thuc khuon mat

## Du lieu va kiem dinh

- Identities: {validation['identities']:,}
- Embeddings: {validation['embeddings']:,}
- So chieu: {validation['embedding_dimension']}
- So anh/identity: min={validation['images_per_identity_min']}, median={validation['images_per_identity_median']:.1f}, max={validation['images_per_identity_max']}
- Norm embedding: [{validation['embedding_norm_min']:.8f}, {validation['embedding_norm_max']:.8f}]
- Development identities: {(split_df['split'] == 'development').sum():,}
- Test identities: {(split_df['split'] == 'test').sum():,}
- Identities nghi sai nhan theo heuristic: {int(identity_df['suspected_label_noise'].sum()):,}
- Identities nghi co nhieu near-duplicate theo heuristic: {int(identity_df['suspected_heavy_near_duplicates'].sum()):,}

Threshold duoc chon tren development identities va ap dung nguyen ven sang test identities.
Moi cau hinh enrollment duoc lap {config.repeats} lan voi seed xac dinh.

## Ket qua enrollment-probe

{markdown_table(summary_df.sort_values(['target_far', 'enrollment_size']), summary_columns)}

`test_eer_mean` chi la chi so mo ta tren test. Tat ca ket qua tai operating point dung
`threshold_mean` duoc hoc tu development, khong chon threshold tren test.

## Identity co bien thien cao nhat

{markdown_table(top_identities, top_identities.columns.tolist())}

## Dien giai

- `variation_score = 1 - mean(cosine(image, own_centroid))`; gia tri cao hon nghia la embedding phan tan hon.
- `test_tar_micro_mean` la ty le chap nhan dung tren toan bo probe.
- `variation_frr_spearman_mean` do moi quan he don dieu giua bien thien va false rejection theo identity.
- Contact sheet can duoc kiem tra thu cong de tach bien thien that khoi sai nhan, anh mo/toi hoac near-duplicate.
- `suspected_label_noise` va `suspected_heavy_near_duplicates` chi la co heuristic de uu tien kiem tra, khong phai nhan ket luan.

## Tep quan trong

- `identity_variation_metrics.csv`: chi so theo identity.
- `image_variation_scores.csv.gz`: similarity tung anh voi centroid cua chinh identity.
- `identity_split.csv`: development/test split co dinh.
- `verification_runs.csv`: AUC/EER va thong ke tung lan lap.
- `operating_point_results.csv`: threshold hoc tren development va TAR/FAR tren test.
- `verification_summary_by_k.csv`: bang tong hop de dua vao bao cao.
- `per_identity_performance.csv.gz`: FRR/FAR theo identity.
- `probe_scores_repeat0.csv.gz`: probe-level errors de truy vet anh.
- `score_samples_repeat0.npz`: score genuine/impostor de ve lai bieu do.

Tong thoi gian chay: {elapsed_seconds / 60:.2f} phut.
"""
    (output_dir / "BAO_CAO_KET_QUA.md").write_text(report, encoding="utf-8")


def main() -> None:
    config = parse_args()
    output_dir = Path(config.output_dir).resolve()
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(output_dir)
    start_time = time.time()

    embeddings_path = Path(config.embeddings_path).resolve()
    dataset_path = Path(config.dataset_path).resolve()
    if not embeddings_path.is_file():
        raise FileNotFoundError(embeddings_path)

    LOGGER.info("CPU pipeline; GPU khong bat buoc.")
    identity_data, validation = load_and_validate_embeddings(embeddings_path)
    validation["embeddings_file_sha256"] = file_sha256(embeddings_path)
    validation["embeddings_file_bytes"] = embeddings_path.stat().st_size

    identity_df, image_df, centroids = analyze_variation(
        identity_data, config.exact_pairwise_variation, config.seed
    )
    identity_df.to_csv(output_dir / "identity_variation_metrics.csv", index=False)
    image_df.to_csv(
        output_dir / "image_variation_scores.csv.gz", index=False, compression="gzip"
    )
    identity_df.head(100).to_csv(output_dir / "top_100_variable_identities.csv", index=False)

    split_df = create_identity_split(identity_df, config.dev_fraction, config.seed)
    split_df.to_csv(output_dir / "identity_split.csv", index=False)
    identity_df = identity_df.merge(
        split_df[["identity", "split"]], on="identity", how="left", validate="one_to_one"
    )
    identity_df.to_csv(output_dir / "identity_variation_metrics.csv", index=False)

    plot_variation(identity_df, image_df, plots_dir)
    create_variation_contact_sheet(
        identity_df,
        image_df,
        dataset_path,
        plots_dir / "07_high_variation_contact_sheet.png",
        config.contact_sheet_identities,
        config.contact_sheet_images_per_identity,
    )

    run_df, operating_df, per_identity_df, canonical_scores = evaluate_protocols(
        identity_data,
        centroids,
        identity_df,
        split_df,
        config,
        output_dir,
    )
    run_df.to_csv(output_dir / "verification_runs.csv", index=False)
    operating_df.to_csv(output_dir / "operating_point_results.csv", index=False)
    per_identity_df.to_csv(
        output_dir / "per_identity_performance.csv.gz", index=False, compression="gzip"
    )
    summary_df = aggregate_results(run_df, operating_df)
    summary_df.to_csv(output_dir / "verification_summary_by_k.csv", index=False)

    plot_verification(summary_df, canonical_scores, config.enrollment_sizes, plots_dir)
    plot_variation_vs_frr(per_identity_df, min(config.target_fars), plots_dir)
    create_false_rejection_contact_sheet(
        output_dir / "probe_scores_repeat0.csv.gz",
        dataset_path,
        plots_dir / "08_false_rejection_contact_sheet.png",
    )

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_from_notebook": "InsightFace buffalo_l / ResNet50@WebFace600K / 512D",
        "config": asdict(config),
        "validation": validation,
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    elapsed = time.time() - start_time
    write_report(
        output_dir,
        validation,
        identity_df,
        split_df,
        summary_df,
        config,
        elapsed,
    )
    LOGGER.info("Hoan tat sau %.2f phut. Ket qua: %s", elapsed / 60, output_dir)
    LOGGER.info("\n%s", summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
