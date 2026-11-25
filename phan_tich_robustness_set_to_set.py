"""Robustness controls and set-to-set verification for cleaned_795.

This script extends ``phan_tich_second_order_variation.py`` with two experiments:

1. Robustness of covariance-only identity signatures across set size, PCA
   dimension, estimator, label shuffling, and near-duplicate removal.
2. Set-to-set verification where both enrollment and probe contain multiple
   images, comparing centroid, covariance, and dev-tuned score fusion.

Every transform, feature normalization, fusion weight, and deployable threshold
is learned from development identities only. Test-FAR-matched thresholds are
reported separately as post-hoc diagnostics and are never called deployable.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import wilcoxon

from phan_tich_bien_thien_noi_ca_nhan import (
    bootstrap_mean_ci,
    file_sha256,
    load_and_validate_embeddings,
    rates_by_identity,
    stable_seed,
    threshold_for_far,
)
from phan_tich_second_order_variation import (
    auc_eer,
    benjamini_hochberg,
    covariance_descriptor,
    identity_permutation,
    make_development_transform,
)


LOGGER = logging.getLogger("robustness_set_to_set")
SIGNATURE_METHODS = ["sample_covariance", "ledoit_wolf_covariance"]
SET_METHODS = [
    "centroid_cosine",
    "sample_covariance",
    "ledoit_wolf_covariance",
    "centroid_plus_sample_covariance",
    "centroid_plus_ledoit_wolf_covariance",
]
GROUP_ORDER = ["low", "medium", "high"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Robustness controls and set-to-set verification"
    )
    parser.add_argument("--embeddings", default="casia_webface_arcface_embeddings.pkl")
    parser.add_argument("--cleaned-results", default="ket_qua_cleaned_795")
    parser.add_argument("--output", default="ket_qua_robustness_set_to_set")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--pca-dimensions", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--signature-set-sizes", type=int, nargs="+", default=[5, 10, 15, 25, 50])
    parser.add_argument("--signature-methods", nargs="+", default=SIGNATURE_METHODS)
    parser.add_argument("--shuffle-repeats", type=int, default=20)
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.99)
    parser.add_argument("--set-pca-dimension", type=int, default=32)
    parser.add_argument("--enrollment-sizes", type=int, nargs="+", default=[3, 5, 10, 25])
    parser.add_argument("--probe-set-sizes", type=int, nargs="+", default=[1, 3, 5, 10, 25])
    parser.add_argument("--probe-blocks", type=int, default=3)
    parser.add_argument("--target-fars", type=float, nargs="+", default=[0.01, 0.001])
    parser.add_argument("--selection-far", type=float, default=0.001)
    parser.add_argument("--dev-impostor-pairs", type=int, default=100_000)
    parser.add_argument("--test-impostor-pairs", type=int, default=250_000)
    parser.add_argument("--pair-chunk-size", type=int, default=25_000)
    parser.add_argument("--bootstrap-repeats", type=int, default=2_000)
    parser.add_argument(
        "--fusion-grid",
        type=float,
        nargs="+",
        default=[0.0, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0],
    )
    args = parser.parse_args()
    args.pca_dimensions = sorted(set(args.pca_dimensions))
    args.signature_set_sizes = sorted(set(args.signature_set_sizes))
    args.enrollment_sizes = sorted(set(args.enrollment_sizes))
    args.probe_set_sizes = sorted(set(args.probe_set_sizes))
    args.target_fars = sorted(set(args.target_fars), reverse=True)
    if args.repeats < 1 or args.shuffle_repeats < 1:
        parser.error("repeats and shuffle-repeats must be positive")
    if any(method not in SIGNATURE_METHODS for method in args.signature_methods):
        parser.error(f"signature-methods must be in {SIGNATURE_METHODS}")
    if not 0.0 < args.near_duplicate_threshold < 1.0:
        parser.error("near-duplicate-threshold must be in (0,1)")
    return args


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    LOGGER.addHandler(console)
    file_handler = logging.FileHandler(output_dir / "pipeline.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(file_handler)


def add_projected_embeddings(identity_data: dict, transform: np.ndarray) -> None:
    for item in identity_data.values():
        embeddings = np.asarray(item["embeddings"], dtype=np.float32)
        item["projected_embeddings"] = (embeddings @ transform).astype(np.float32)


def normalize_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return (values / np.maximum(norms, 1e-8)).astype(np.float32)


def standardize_descriptors(
    values: np.ndarray, feature_mean: np.ndarray, feature_std: np.ndarray
) -> np.ndarray:
    standardized = (values - feature_mean) / np.maximum(feature_std, 1e-6)
    return normalize_rows(standardized)


def signature_descriptors(
    identity_data: dict,
    identity_ids: Sequence[str],
    repeat_seed: int,
    set_size: int,
    dimension: int,
    method: str,
    eligible_indices: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    triangle = np.triu_indices(dimension)
    first: list[np.ndarray] = []
    second: list[np.ndarray] = []
    shrinkages: list[float] = []
    for identity in identity_ids:
        projected = np.asarray(identity_data[identity]["projected_embeddings"][:, :dimension], dtype=np.float32)
        eligible = (
            np.arange(len(projected), dtype=np.int64)
            if eligible_indices is None
            else np.asarray(eligible_indices[identity], dtype=np.int64)
        )
        if len(eligible) < 2 * set_size:
            raise ValueError(f"{identity} has only {len(eligible)} eligible images")
        permutation = identity_permutation(identity, len(eligible), repeat_seed)
        chosen = eligible[permutation]
        descriptor_a, shrinkage_a = covariance_descriptor(
            projected[chosen[:set_size]], method, triangle
        )
        descriptor_b, shrinkage_b = covariance_descriptor(
            projected[chosen[set_size : 2 * set_size]], method, triangle
        )
        first.append(descriptor_a)
        second.append(descriptor_b)
        shrinkages.extend([shrinkage_a, shrinkage_b])
    return (
        np.stack(first).astype(np.float32),
        np.stack(second).astype(np.float32),
        np.asarray(shrinkages, dtype=np.float32),
    )


def signature_metrics(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    similarity = first @ second.T
    genuine = np.diag(similarity).copy()
    impostor = similarity[~np.eye(len(first), dtype=bool)]
    metrics = auc_eer(genuine, impostor)
    ranks = np.argsort(-similarity, axis=1)
    positions = np.empty(len(first), dtype=np.int32)
    for index in range(len(first)):
        positions[index] = int(np.flatnonzero(ranks[index] == index)[0]) + 1
    return {
        "auc": metrics["auc"],
        "eer": metrics["eer"],
        "rank1_accuracy": float(np.mean(positions == 1)),
        "rank5_accuracy": float(np.mean(positions <= 5)),
        "mean_reciprocal_rank": float(np.mean(1.0 / positions)),
        "genuine_similarity_mean": float(genuine.mean()),
        "impostor_similarity_mean": float(impostor.mean()),
    }


def evaluate_signature_robustness(
    identity_data: dict, split: pd.DataFrame, args: argparse.Namespace
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dev_ids = sorted(split.loc[split["split"] == "development", "identity"].astype(str))
    test_ids = sorted(split.loc[split["split"] == "test", "identity"].astype(str))
    rows: list[dict] = []
    shuffle_rows: list[dict] = []
    total = args.repeats * len(args.pca_dimensions) * len(args.signature_set_sizes) * len(args.signature_methods)
    job = 0
    for repeat in range(args.repeats):
        repeat_seed = stable_seed(args.seed, repeat, 6101)
        for dimension in args.pca_dimensions:
            for set_size in args.signature_set_sizes:
                for method in args.signature_methods:
                    job += 1
                    LOGGER.info(
                        "Signature robustness %d/%d: repeat=%d dim=%d set=%d method=%s",
                        job,
                        total,
                        repeat,
                        dimension,
                        set_size,
                        method,
                    )
                    dev_a, dev_b, dev_shrinkage = signature_descriptors(
                        identity_data, dev_ids, repeat_seed, set_size, dimension, method
                    )
                    pooled = np.concatenate([dev_a, dev_b], axis=0)
                    feature_mean = pooled.mean(axis=0)
                    feature_std = np.maximum(pooled.std(axis=0), 1e-6)
                    test_a, test_b, test_shrinkage = signature_descriptors(
                        identity_data, test_ids, repeat_seed, set_size, dimension, method
                    )
                    test_a = standardize_descriptors(test_a, feature_mean, feature_std)
                    test_b = standardize_descriptors(test_b, feature_mean, feature_std)
                    metrics = signature_metrics(test_a, test_b)
                    rows.append(
                        {
                            "repeat": repeat,
                            "pca_dimension": dimension,
                            "set_size": set_size,
                            "descriptor_method": method,
                            "test_identities": len(test_ids),
                            "descriptor_dimension": test_a.shape[1],
                            "mean_shrinkage_dev": float(dev_shrinkage.mean()),
                            "mean_shrinkage_test": float(test_shrinkage.mean()),
                            **metrics,
                        }
                    )
                    if dimension == 32 and set_size == 25 and method == "sample_covariance":
                        rng = np.random.default_rng(stable_seed(args.seed, repeat, 6119))
                        expected = np.arange(len(test_ids))
                        for shuffle_index in range(args.shuffle_repeats):
                            permutation = rng.permutation(len(test_ids))
                            while np.any(permutation == expected):
                                permutation = rng.permutation(len(test_ids))
                            shuffled = signature_metrics(test_a, test_b[permutation])
                            shuffle_rows.append(
                                {
                                    "repeat": repeat,
                                    "shuffle_index": shuffle_index,
                                    "pca_dimension": dimension,
                                    "set_size": set_size,
                                    "descriptor_method": method,
                                    "test_identities": len(test_ids),
                                    **shuffled,
                                }
                            )
                    del dev_a, dev_b, pooled, test_a, test_b
                    gc.collect()
    return pd.DataFrame(rows), pd.DataFrame(shuffle_rows)


def aggregate_signature_robustness(runs: pd.DataFrame) -> pd.DataFrame:
    return (
        runs.groupby(["pca_dimension", "set_size", "descriptor_method"], as_index=False)
        .agg(
            repeats=("repeat", "nunique"),
            test_identities=("test_identities", "first"),
            descriptor_dimension=("descriptor_dimension", "first"),
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            eer_mean=("eer", "mean"),
            eer_std=("eer", "std"),
            rank1_accuracy_mean=("rank1_accuracy", "mean"),
            rank1_accuracy_std=("rank1_accuracy", "std"),
            rank5_accuracy_mean=("rank5_accuracy", "mean"),
            mean_reciprocal_rank_mean=("mean_reciprocal_rank", "mean"),
            mean_shrinkage_test=("mean_shrinkage_test", "mean"),
        )
        .sort_values(["descriptor_method", "pca_dimension", "set_size"])
        .reset_index(drop=True)
    )


def make_near_duplicate_index(
    identity_data: dict, threshold: float
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    eligible: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    identities = sorted(identity_data)
    for position, identity in enumerate(identities, start=1):
        embeddings = np.asarray(identity_data[identity]["embeddings"], dtype=np.float32)
        similarity = embeddings @ embeddings.T
        upper = similarity[np.triu_indices(len(embeddings), k=1)]
        selected: list[int] = []
        for candidate in range(len(embeddings)):
            if not selected or np.all(similarity[candidate, selected] < threshold):
                selected.append(candidate)
        eligible[identity] = np.asarray(selected, dtype=np.int64)
        rows.append(
            {
                "identity": identity,
                "n_images": len(embeddings),
                "n_images_after_filter": len(selected),
                "removed_images": len(embeddings) - len(selected),
                "removed_fraction": (len(embeddings) - len(selected)) / len(embeddings),
                "near_duplicate_pair_fraction": float(np.mean(upper >= threshold)),
                "max_off_diagonal_similarity": float(upper.max()),
                "threshold": threshold,
            }
        )
        if position % 100 == 0 or position == len(identities):
            LOGGER.info("Near-duplicate audit %d/%d", position, len(identities))
        del similarity
    return eligible, pd.DataFrame(rows)


def evaluate_near_duplicate_control(
    identity_data: dict,
    split: pd.DataFrame,
    eligible: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> pd.DataFrame:
    dimension = 32
    set_size = 25
    method = "sample_covariance"
    dev_all = sorted(split.loc[split["split"] == "development", "identity"].astype(str))
    test_all = sorted(split.loc[split["split"] == "test", "identity"].astype(str))
    dev_ids = [identity for identity in dev_all if len(eligible[identity]) >= 2 * set_size]
    test_ids = [identity for identity in test_all if len(eligible[identity]) >= 2 * set_size]
    if len(dev_ids) < 50 or len(test_ids) < 100:
        raise ValueError("Too few identities remain after near-duplicate filtering")
    rows: list[dict] = []
    for repeat in range(args.repeats):
        repeat_seed = stable_seed(args.seed, repeat, 6201)
        for control, index_map in [("unfiltered_same_identities", None), ("near_duplicate_filtered", eligible)]:
            dev_a, dev_b, _ = signature_descriptors(
                identity_data, dev_ids, repeat_seed, set_size, dimension, method, index_map
            )
            pooled = np.concatenate([dev_a, dev_b], axis=0)
            mean = pooled.mean(axis=0)
            std = np.maximum(pooled.std(axis=0), 1e-6)
            test_a, test_b, _ = signature_descriptors(
                identity_data, test_ids, repeat_seed, set_size, dimension, method, index_map
            )
            test_a = standardize_descriptors(test_a, mean, std)
            test_b = standardize_descriptors(test_b, mean, std)
            rows.append(
                {
                    "repeat": repeat,
                    "control": control,
                    "pca_dimension": dimension,
                    "set_size": set_size,
                    "descriptor_method": method,
                    "development_identities": len(dev_ids),
                    "test_identities": len(test_ids),
                    **signature_metrics(test_a, test_b),
                }
            )
    return pd.DataFrame(rows)


def aggregate_control(runs: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    return (
        runs.groupby(group_columns, as_index=False)
        .agg(
            runs=("auc", "size"),
            test_identities=("test_identities", "first"),
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
            eer_mean=("eer", "mean"),
            rank1_accuracy_mean=("rank1_accuracy", "mean"),
            rank1_accuracy_std=("rank1_accuracy", "std"),
            rank5_accuracy_mean=("rank5_accuracy", "mean"),
            mean_reciprocal_rank_mean=("mean_reciprocal_rank", "mean"),
        )
        .reset_index(drop=True)
    )


def set_centroid(values: np.ndarray) -> np.ndarray:
    mean = values.mean(axis=0, dtype=np.float64).astype(np.float32)
    return mean / max(float(np.linalg.norm(mean)), 1e-8)


def build_enrollment_sets(
    identity_data: dict,
    identity_ids: Sequence[str],
    repeat_seed: int,
    enrollment_size: int,
    dimension: int,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    triangle = np.triu_indices(dimension)
    centroids: list[np.ndarray] = []
    sample: list[np.ndarray] = []
    ledoit: list[np.ndarray] = []
    for identity in identity_ids:
        item = identity_data[identity]
        raw = np.asarray(item["embeddings"], dtype=np.float32)
        projected = np.asarray(item["projected_embeddings"][:, :dimension], dtype=np.float32)
        permutation = identity_permutation(identity, len(raw), repeat_seed)
        chosen = permutation[:enrollment_size]
        centroids.append(set_centroid(raw[chosen]))
        sample.append(covariance_descriptor(projected[chosen], "sample_covariance", triangle)[0])
        ledoit.append(covariance_descriptor(projected[chosen], "ledoit_wolf_covariance", triangle)[0])
    return (
        np.stack(centroids).astype(np.float32),
        {"sample_covariance": np.stack(sample).astype(np.float32), "ledoit_wolf_covariance": np.stack(ledoit).astype(np.float32)},
        {"identity": np.asarray(identity_ids, dtype=object)},
    )


def build_probe_sets(
    identity_data: dict,
    identity_ids: Sequence[str],
    repeat_seed: int,
    max_enrollment: int,
    probe_set_size: int,
    probe_blocks: int,
    max_probe_set: int,
    dimension: int,
) -> tuple[np.ndarray, dict[str, np.ndarray] | None, np.ndarray, np.ndarray]:
    triangle = np.triu_indices(dimension)
    centroids: list[np.ndarray] = []
    sample: list[np.ndarray] = []
    ledoit: list[np.ndarray] = []
    owners: list[int] = []
    block_ids: list[int] = []
    for owner, identity in enumerate(identity_ids):
        item = identity_data[identity]
        raw = np.asarray(item["embeddings"], dtype=np.float32)
        projected = np.asarray(item["projected_embeddings"][:, :dimension], dtype=np.float32)
        permutation = identity_permutation(identity, len(raw), repeat_seed)
        required = max_enrollment + probe_blocks * max_probe_set
        if len(permutation) < required:
            raise ValueError(f"{identity} needs {required} images, found {len(permutation)}")
        for block in range(probe_blocks):
            start = max_enrollment + block * max_probe_set
            chosen = permutation[start : start + probe_set_size]
            centroids.append(set_centroid(raw[chosen]))
            owners.append(owner)
            block_ids.append(block)
            if probe_set_size >= 2:
                sample.append(covariance_descriptor(projected[chosen], "sample_covariance", triangle)[0])
                ledoit.append(covariance_descriptor(projected[chosen], "ledoit_wolf_covariance", triangle)[0])
    descriptors = None
    if probe_set_size >= 2:
        descriptors = {
            "sample_covariance": np.stack(sample).astype(np.float32),
            "ledoit_wolf_covariance": np.stack(ledoit).astype(np.float32),
        }
    return (
        np.stack(centroids).astype(np.float32),
        descriptors,
        np.asarray(owners, dtype=np.int32),
        np.asarray(block_ids, dtype=np.int16),
    )


def sample_impostor_pairs(
    owners: np.ndarray, n_identities: int, n_pairs: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    rows = rng.integers(0, len(owners), size=n_pairs, dtype=np.int64)
    source = owners[rows]
    targets = rng.integers(0, n_identities - 1, size=n_pairs, dtype=np.int32)
    targets += targets >= source
    return rows, targets


def paired_dot(
    probes: np.ndarray,
    enrollment: np.ndarray,
    rows: np.ndarray,
    targets: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    result = np.empty(len(rows), dtype=np.float32)
    for start in range(0, len(rows), chunk_size):
        end = min(start + chunk_size, len(rows))
        result[start:end] = np.einsum(
            "ij,ij->i", probes[rows[start:end]], enrollment[targets[start:end]], optimize=True
        )
    return result


def genuine_dot(probes: np.ndarray, enrollment: np.ndarray, owners: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", probes, enrollment[owners], optimize=True).astype(np.float32)


def score_standardization(
    dev_genuine: np.ndarray,
    dev_impostor: np.ndarray,
    test_genuine: np.ndarray,
    test_impostor: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = float(dev_impostor.mean())
    std = max(float(dev_impostor.std()), 1e-8)
    return tuple(((values - mean) / std).astype(np.float32) for values in [dev_genuine, dev_impostor, test_genuine, test_impostor])


def select_fusion_weight(
    centroid_genuine: np.ndarray,
    centroid_impostor: np.ndarray,
    covariance_genuine: np.ndarray,
    covariance_impostor: np.ndarray,
    weights: Sequence[float],
    target_far: float,
) -> tuple[float, pd.DataFrame]:
    rows: list[dict] = []
    for weight in weights:
        genuine = centroid_genuine + float(weight) * covariance_genuine
        impostor = centroid_impostor + float(weight) * covariance_impostor
        threshold = threshold_for_far(impostor, target_far)
        rows.append(
            {
                "fusion_weight": float(weight),
                "development_tar": float(np.mean(genuine >= threshold)),
                "development_far": float(np.mean(impostor >= threshold)),
                "threshold": threshold,
            }
        )
    candidates = pd.DataFrame(rows).sort_values(
        ["development_tar", "fusion_weight"], ascending=[False, True]
    )
    best = float(candidates.iloc[0]["fusion_weight"])
    candidates["selected"] = candidates["fusion_weight"] == best
    return best, candidates.sort_values("fusion_weight").reset_index(drop=True)


def evaluate_score_method(
    method: str,
    repeat: int,
    enrollment_size: int,
    probe_set_size: int,
    dev_genuine: np.ndarray,
    dev_impostor: np.ndarray,
    test_genuine: np.ndarray,
    test_impostor: np.ndarray,
    owners: np.ndarray,
    identity_ids: Sequence[str],
    variation_map: dict[str, float],
    group_map: dict[str, str],
    selected_weight: float,
    target_fars: Sequence[float],
) -> tuple[dict, list[dict], list[dict]]:
    metrics = auc_eer(test_genuine, test_impostor)
    run = {
        "repeat": repeat,
        "method": method,
        "enrollment_size": enrollment_size,
        "probe_set_size": probe_set_size,
        "test_auc": metrics["auc"],
        "test_eer": metrics["eer"],
        "selected_fusion_weight": selected_weight,
        "test_genuine_sets": len(test_genuine),
        "test_impostor_pairs": len(test_impostor),
    }
    operating: list[dict] = []
    per_identity: list[dict] = []
    for target_far in target_fars:
        thresholds = {
            "development_threshold": threshold_for_far(dev_impostor, target_far),
            "test_far_matched_diagnostic": threshold_for_far(test_impostor, target_far),
        }
        for mode, threshold in thresholds.items():
            far = float(np.mean(test_impostor >= threshold))
            tar = float(np.mean(test_genuine >= threshold))
            operating.append(
                {
                    "repeat": repeat,
                    "method": method,
                    "enrollment_size": enrollment_size,
                    "probe_set_size": probe_set_size,
                    "threshold_mode": mode,
                    "target_far": target_far,
                    "threshold": threshold,
                    "test_far": far,
                    "test_tar": tar,
                    "test_frr": 1.0 - tar,
                    "selected_fusion_weight": selected_weight,
                }
            )
            frr = rates_by_identity(test_genuine < threshold, owners, len(identity_ids))
            for index, identity in enumerate(identity_ids):
                per_identity.append(
                    {
                        "repeat": repeat,
                        "method": method,
                        "enrollment_size": enrollment_size,
                        "probe_set_size": probe_set_size,
                        "threshold_mode": mode,
                        "target_far": target_far,
                        "identity": identity,
                        "variation_group": group_map[identity],
                        "variation_score": variation_map[identity],
                        "frr": frr[index],
                    }
                )
    return run, operating, per_identity


def evaluate_set_to_set(
    identity_data: dict,
    split: pd.DataFrame,
    metrics: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dev_ids = sorted(split.loc[split["split"] == "development", "identity"].astype(str))
    test_ids = sorted(split.loc[split["split"] == "test", "identity"].astype(str))
    variation_map = metrics.set_index("identity")["variation_score"].to_dict()
    group_map = metrics.set_index("identity")["variation_group"].to_dict()
    max_k = max(args.enrollment_sizes)
    max_l = max(args.probe_set_sizes)
    dimension = args.set_pca_dimension
    run_rows: list[dict] = []
    operating_rows: list[dict] = []
    per_identity_rows: list[dict] = []
    tuning_rows: list[pd.DataFrame] = []
    total = args.repeats * len(args.enrollment_sizes) * len(args.probe_set_sizes)
    job = 0

    for repeat in range(args.repeats):
        repeat_seed = stable_seed(args.seed, repeat, 7101)
        rng = np.random.default_rng(stable_seed(args.seed, repeat, 7117))
        probe_cache: dict[tuple[str, int], tuple] = {}
        for cohort, ids in [("development", dev_ids), ("test", test_ids)]:
            for probe_size in args.probe_set_sizes:
                probe_cache[(cohort, probe_size)] = build_probe_sets(
                    identity_data,
                    ids,
                    repeat_seed,
                    max_k,
                    probe_size,
                    args.probe_blocks,
                    max_l,
                    dimension,
                )
        dev_owners = probe_cache[("development", args.probe_set_sizes[0])][2]
        test_owners = probe_cache[("test", args.probe_set_sizes[0])][2]
        dev_pairs = sample_impostor_pairs(dev_owners, len(dev_ids), args.dev_impostor_pairs, rng)
        test_pairs = sample_impostor_pairs(test_owners, len(test_ids), args.test_impostor_pairs, rng)

        for enrollment_size in args.enrollment_sizes:
            dev_enroll_centroid, dev_enroll_cov, _ = build_enrollment_sets(
                identity_data, dev_ids, repeat_seed, enrollment_size, dimension
            )
            test_enroll_centroid, test_enroll_cov, _ = build_enrollment_sets(
                identity_data, test_ids, repeat_seed, enrollment_size, dimension
            )
            for probe_size in args.probe_set_sizes:
                job += 1
                LOGGER.info(
                    "Set-to-set %d/%d: repeat=%d K=%d L=%d",
                    job,
                    total,
                    repeat,
                    enrollment_size,
                    probe_size,
                )
                dev_probe_centroid, dev_probe_cov, dev_owner, _ = probe_cache[("development", probe_size)]
                test_probe_centroid, test_probe_cov, test_owner, _ = probe_cache[("test", probe_size)]
                dev_centroid_g = genuine_dot(dev_probe_centroid, dev_enroll_centroid, dev_owner)
                test_centroid_g = genuine_dot(test_probe_centroid, test_enroll_centroid, test_owner)
                dev_centroid_i = paired_dot(
                    dev_probe_centroid, dev_enroll_centroid, *dev_pairs, args.pair_chunk_size
                )
                test_centroid_i = paired_dot(
                    test_probe_centroid, test_enroll_centroid, *test_pairs, args.pair_chunk_size
                )
                score_sets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = {
                    "centroid_cosine": (
                        dev_centroid_g,
                        dev_centroid_i,
                        test_centroid_g,
                        test_centroid_i,
                        0.0,
                    )
                }

                if probe_size >= 2 and dev_probe_cov is not None and test_probe_cov is not None:
                    centroid_std = score_standardization(
                        dev_centroid_g, dev_centroid_i, test_centroid_g, test_centroid_i
                    )
                    for covariance_method in ["sample_covariance", "ledoit_wolf_covariance"]:
                        pooled_dev = np.concatenate(
                            [dev_enroll_cov[covariance_method], dev_probe_cov[covariance_method]], axis=0
                        )
                        feature_mean = pooled_dev.mean(axis=0)
                        feature_std = np.maximum(pooled_dev.std(axis=0), 1e-6)
                        dev_enroll_norm = standardize_descriptors(
                            dev_enroll_cov[covariance_method], feature_mean, feature_std
                        )
                        dev_probe_norm = standardize_descriptors(
                            dev_probe_cov[covariance_method], feature_mean, feature_std
                        )
                        test_enroll_norm = standardize_descriptors(
                            test_enroll_cov[covariance_method], feature_mean, feature_std
                        )
                        test_probe_norm = standardize_descriptors(
                            test_probe_cov[covariance_method], feature_mean, feature_std
                        )
                        dev_cov_g = genuine_dot(dev_probe_norm, dev_enroll_norm, dev_owner)
                        test_cov_g = genuine_dot(test_probe_norm, test_enroll_norm, test_owner)
                        dev_cov_i = paired_dot(
                            dev_probe_norm, dev_enroll_norm, *dev_pairs, args.pair_chunk_size
                        )
                        test_cov_i = paired_dot(
                            test_probe_norm, test_enroll_norm, *test_pairs, args.pair_chunk_size
                        )
                        score_sets[covariance_method] = (
                            dev_cov_g,
                            dev_cov_i,
                            test_cov_g,
                            test_cov_i,
                            0.0,
                        )
                        covariance_std = score_standardization(
                            dev_cov_g, dev_cov_i, test_cov_g, test_cov_i
                        )
                        best_weight, candidates = select_fusion_weight(
                            centroid_std[0],
                            centroid_std[1],
                            covariance_std[0],
                            covariance_std[1],
                            args.fusion_grid,
                            args.selection_far,
                        )
                        fusion_method = f"centroid_plus_{covariance_method}"
                        candidates.insert(0, "repeat", repeat)
                        candidates.insert(1, "enrollment_size", enrollment_size)
                        candidates.insert(2, "probe_set_size", probe_size)
                        candidates.insert(3, "method", fusion_method)
                        tuning_rows.append(candidates)
                        score_sets[fusion_method] = (
                            centroid_std[0] + best_weight * covariance_std[0],
                            centroid_std[1] + best_weight * covariance_std[1],
                            centroid_std[2] + best_weight * covariance_std[2],
                            centroid_std[3] + best_weight * covariance_std[3],
                            best_weight,
                        )

                for method, score_tuple in score_sets.items():
                    run, operating, per_identity = evaluate_score_method(
                        method,
                        repeat,
                        enrollment_size,
                        probe_size,
                        *score_tuple[:4],
                        test_owner,
                        test_ids,
                        variation_map,
                        group_map,
                        score_tuple[4],
                        args.target_fars,
                    )
                    run_rows.append(run)
                    operating_rows.extend(operating)
                    per_identity_rows.extend(per_identity)
                del score_sets
                gc.collect()
        del probe_cache
        gc.collect()
    tuning = pd.concat(tuning_rows, ignore_index=True) if tuning_rows else pd.DataFrame()
    return (
        pd.DataFrame(run_rows),
        pd.DataFrame(operating_rows),
        pd.DataFrame(per_identity_rows),
        tuning,
    )


def aggregate_set_to_set(runs: pd.DataFrame, operating: pd.DataFrame) -> pd.DataFrame:
    run_summary = (
        runs.groupby(["method", "enrollment_size", "probe_set_size"], as_index=False)
        .agg(
            repeats=("repeat", "nunique"),
            test_auc_mean=("test_auc", "mean"),
            test_auc_std=("test_auc", "std"),
            test_eer_mean=("test_eer", "mean"),
            test_eer_std=("test_eer", "std"),
            selected_fusion_weight_mean=("selected_fusion_weight", "mean"),
        )
    )
    operating_summary = (
        operating.groupby(
            ["method", "enrollment_size", "probe_set_size", "threshold_mode", "target_far"],
            as_index=False,
        )
        .agg(
            threshold_mean=("threshold", "mean"),
            test_far_mean=("test_far", "mean"),
            test_far_std=("test_far", "std"),
            test_tar_mean=("test_tar", "mean"),
            test_tar_std=("test_tar", "std"),
            test_frr_mean=("test_frr", "mean"),
            test_frr_std=("test_frr", "std"),
        )
    )
    return operating_summary.merge(run_summary, on=["method", "enrollment_size", "probe_set_size"])


def summarize_paired_gains(
    per_identity: pd.DataFrame, bootstrap_repeats: int, seed: int
) -> pd.DataFrame:
    comparisons = [
        ("centroid_cosine", "centroid_plus_sample_covariance"),
        ("centroid_cosine", "centroid_plus_ledoit_wolf_covariance"),
    ]
    pivot = per_identity.pivot(
        index=[
            "repeat",
            "enrollment_size",
            "probe_set_size",
            "threshold_mode",
            "target_far",
            "identity",
            "variation_group",
            "variation_score",
        ],
        columns="method",
        values="frr",
    ).reset_index()
    rows: list[dict] = []
    for baseline, candidate in comparisons:
        if baseline not in pivot or candidate not in pivot:
            continue
        valid = pivot.dropna(subset=[baseline, candidate]).copy()
        valid["gain"] = valid[baseline] - valid[candidate]
        for keys, frame in valid.groupby(
            ["enrollment_size", "probe_set_size", "threshold_mode", "target_far"]
        ):
            k, l, mode, target_far = keys
            for group in ["all", *GROUP_ORDER]:
                subset = frame if group == "all" else frame[frame["variation_group"] == group]
                identity_gain = subset.groupby("identity")["gain"].mean().to_numpy()
                if len(identity_gain) == 0:
                    continue
                ci_low, ci_high = bootstrap_mean_ci(
                    identity_gain,
                    bootstrap_repeats,
                    np.random.default_rng(stable_seed(seed, int(k), int(l), len(rows), 7301)),
                )
                nonzero = identity_gain[np.abs(identity_gain) > 1e-12]
                if len(nonzero):
                    try:
                        p_value = float(wilcoxon(nonzero, alternative="greater").pvalue)
                    except ValueError:
                        p_value = 1.0
                else:
                    p_value = 1.0
                rows.append(
                    {
                        "comparison": f"{candidate}_vs_{baseline}",
                        "enrollment_size": int(k),
                        "probe_set_size": int(l),
                        "threshold_mode": mode,
                        "target_far": float(target_far),
                        "variation_group": group,
                        "identities": len(identity_gain),
                        "mean_frr_reduction": float(identity_gain.mean()),
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                        "fraction_improved": float(np.mean(identity_gain > 1e-12)),
                        "fraction_unchanged": float(np.mean(np.abs(identity_gain) <= 1e-12)),
                        "fraction_worsened": float(np.mean(identity_gain < -1e-12)),
                        "wilcoxon_p_one_sided": p_value,
                    }
                )
    summary = pd.DataFrame(rows)
    summary["wilcoxon_p_bh"] = np.nan
    for _, indices in summary.groupby(["threshold_mode", "target_far"]).groups.items():
        summary.loc[indices, "wilcoxon_p_bh"] = benjamini_hochberg(
            summary.loc[indices, "wilcoxon_p_one_sided"]
        )
    return summary.sort_values(
        ["threshold_mode", "target_far", "enrollment_size", "probe_set_size", "comparison", "variation_group"]
    ).reset_index(drop=True)


def configure_plots() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "figure.facecolor": "white",
        }
    )


def plot_signature_robustness(summary: pd.DataFrame, plots_dir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True, sharey=True)
    colors = {"sample_covariance": "#0F766E", "ledoit_wolf_covariance": "#D97706"}
    for column, dimension in enumerate([16, 32, 64]):
        for row, metric in enumerate(["auc_mean", "rank1_accuracy_mean"]):
            ax = axes[row, column]
            for method in SIGNATURE_METHODS:
                data = summary[(summary["pca_dimension"] == dimension) & (summary["descriptor_method"] == method)]
                ax.plot(data["set_size"], data[metric], marker="o", color=colors[method], label=method)
            ax.set_title(f"PCA {dimension}D")
            ax.grid(alpha=0.25)
            if row == 1:
                ax.set_xlabel("Images per covariance set")
            if column == 0:
                ax.set_ylabel("AUC" if row == 0 else "Rank-1 accuracy")
    axes[0, 2].legend(fontsize=8)
    fig.suptitle("Robustness of covariance identity signatures")
    fig.tight_layout()
    fig.savefig(plots_dir / "01_signature_robustness.png", dpi=180)
    plt.close(fig)


def plot_controls(
    shuffle_summary: pd.DataFrame, near_summary: pd.DataFrame, plots_dir: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(["Label shuffle"], shuffle_summary["auc_mean"], color="#64748B")
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=1)
    axes[0].set_ylim(0.45, max(0.55, float(shuffle_summary["auc_mean"].max()) + 0.03))
    axes[0].set_ylabel("AUC")
    axes[0].set_title("Negative control")
    axes[0].grid(axis="y", alpha=0.25)
    near = near_summary.sort_values("control")
    axes[1].bar(near["control"], near["auc_mean"], color=["#0F766E", "#94A3B8"])
    axes[1].set_ylabel("AUC")
    axes[1].set_title("Near-duplicate sensitivity")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "02_negative_controls.png", dpi=180)
    plt.close(fig)


def plot_set_to_set(summary: pd.DataFrame, plots_dir: Path) -> None:
    strict_far = float(summary["target_far"].min())
    data = summary[
        (summary["threshold_mode"] == "test_far_matched_diagnostic")
        & (summary["target_far"] == strict_far)
    ]
    methods = [
        "centroid_cosine",
        "centroid_plus_sample_covariance",
        "centroid_plus_ledoit_wolf_covariance",
    ]
    labels = {
        "centroid_cosine": "Centroid",
        "centroid_plus_sample_covariance": "Centroid + sample covariance",
        "centroid_plus_ledoit_wolf_covariance": "Centroid + LW covariance",
    }
    colors = ["#2563EB", "#0F766E", "#D97706"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for ax, k in zip(axes.ravel(), sorted(data["enrollment_size"].unique())):
        for method, color in zip(methods, colors):
            rows = data[(data["enrollment_size"] == k) & (data["method"] == method)].sort_values("probe_set_size")
            ax.plot(rows["probe_set_size"], rows["test_tar_mean"], marker="o", label=labels[method], color=color)
        ax.set_title(f"Enrollment K={k}")
        ax.set_xlabel("Probe set size L")
        ax.set_ylabel("TAR")
        ax.grid(alpha=0.25)
    axes[0, 1].legend(fontsize=8)
    fig.suptitle(f"Set-to-set verification at matched test FAR={strict_far:g}")
    fig.tight_layout()
    fig.savefig(plots_dir / "03_set_to_set_tar.png", dpi=180)
    plt.close(fig)


def markdown_table(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in frame[list(columns)].iterrows():
        values: list[str] = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.6f}" if isinstance(value, (float, np.floating)) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(
    output_dir: Path,
    robustness_summary: pd.DataFrame,
    shuffle_summary: pd.DataFrame,
    near_summary: pd.DataFrame,
    audit: pd.DataFrame,
    set_summary: pd.DataFrame,
    paired_summary: pd.DataFrame,
    args: argparse.Namespace,
    transform_metadata: dict,
    elapsed: float,
) -> None:
    reference = robustness_summary[
        (robustness_summary["pca_dimension"] == 32)
        & (robustness_summary["set_size"] == 25)
    ]
    strict_far = float(set_summary["target_far"].min())
    key_set = set_summary[
        (set_summary["threshold_mode"] == "test_far_matched_diagnostic")
        & (set_summary["target_far"] == strict_far)
        & (set_summary["enrollment_size"] == max(args.enrollment_sizes))
        & (set_summary["probe_set_size"].isin([1, 3, 5, 10, 25]))
        & (set_summary["method"].isin(["centroid_cosine", "centroid_plus_sample_covariance", "centroid_plus_ledoit_wolf_covariance"]))
    ].sort_values(["probe_set_size", "method"])
    key_gain = paired_summary[
        (paired_summary["threshold_mode"] == "test_far_matched_diagnostic")
        & (paired_summary["target_far"] == strict_far)
        & (paired_summary["enrollment_size"] == max(args.enrollment_sizes))
        & (paired_summary["variation_group"] == "all")
    ]
    report = f"""# Robustness và xác thực set-to-set

## Mục tiêu

1. Kiểm tra tín hiệu identity trong covariance có bền theo số ảnh, số chiều PCA, estimator và các negative control hay không.
2. Kiểm tra covariance có hữu ích hơn khi cả enrollment và probe đều là tập nhiều ảnh hay không.

## Giao thức chống rò rỉ dữ liệu

- Cohort: `cleaned_795`, gồm 243 development và 552 test identity.
- PCA whitening tối đa {max(args.pca_dimensions)} chiều chỉ học từ residual của development identities; tỷ lệ within-class variance giữ lại là {transform_metadata['explained_within_variation_ratio']:.6f}.
- Chuẩn hóa descriptor, trọng số fusion và threshold vận hành chỉ học từ development identities.
- Mỗi identity dùng enrollment ở đầu permutation và ba probe block không giao nhau ở phần sau.
- Mọi phương pháp trong cùng một cấu hình dùng đúng cùng impostor pairs.
- `test_far_matched_diagnostic` là hậu kiểm để so khả năng phân biệt ở cùng test FAR, không phải threshold triển khai.
- Với probe L=1, covariance-to-covariance không xác định vì một ảnh không ước lượng được covariance; chỉ centroid được báo cáo.

## Robustness tại cấu hình tham chiếu PCA=32, set=25

{markdown_table(reference, ['descriptor_method', 'auc_mean', 'auc_std', 'eer_mean', 'rank1_accuracy_mean', 'rank5_accuracy_mean'])}

## Label-shuffle negative control

{markdown_table(shuffle_summary, ['runs', 'test_identities', 'auc_mean', 'auc_std', 'rank1_accuracy_mean', 'rank5_accuracy_mean'])}

Chance Rank-1 là {1.0 / 552:.6f}.

## Kiểm soát near-duplicate

- Threshold cosine để coi là near-duplicate: {args.near_duplicate_threshold:.4f}.
- Tổng ảnh bị loại bởi greedy filter: {int(audit['removed_images'].sum()):,}/{int(audit['n_images'].sum()):,} ({audit['removed_images'].sum() / audit['n_images'].sum():.4%}).
- Identity còn đủ ít nhất 50 ảnh sau lọc: {int((audit['n_images_after_filter'] >= 50).sum())}/795.

{markdown_table(near_summary, ['control', 'test_identities', 'auc_mean', 'auc_std', 'eer_mean', 'rank1_accuracy_mean'])}

## Set-to-set tại K={max(args.enrollment_sizes)}, matched test FAR={strict_far:g}

{markdown_table(key_set, ['probe_set_size', 'method', 'test_far_mean', 'test_tar_mean', 'test_tar_std', 'test_eer_mean', 'selected_fusion_weight_mean'])}

## Paired FRR gain của fusion so với centroid tại K={max(args.enrollment_sizes)}

{markdown_table(key_gain, ['probe_set_size', 'comparison', 'mean_frr_reduction', 'ci95_low', 'ci95_high', 'fraction_improved', 'wilcoxon_p_bh'])}

## Quy tắc diễn giải

- Label shuffle phải đưa AUC về gần 0.5 và Rank-1 về gần chance; nếu không, pipeline có lỗi hoặc confound cấu trúc.
- Nếu tín hiệu vẫn mạnh sau near-duplicate filter, kết quả không thể giải thích chủ yếu bằng ảnh lặp/gần lặp.
- Chỉ coi covariance có giá trị xác thực khi fusion cải thiện centroid ở cùng FAR, có CI hợp lý và không chỉ xuất hiện với threshold test hậu kiểm.
- Nếu covariance giúp khi L>=3 nhưng không giúp L=1, kết luận phù hợp là second-order variation hữu ích cho multi-shot/set-to-set, không phải single-image probe.
- Nếu fusion vẫn không cải thiện đáng kể, covariance chứa identity-correlated structure nhưng estimator/metric thống kê hiện tại chưa chuyển hóa nó thành lợi ích xác thực.

Tổng thời gian chạy: {elapsed / 60:.2f} phút.
"""
    (output_dir / "BAO_CAO_ROBUSTNESS_SET_TO_SET.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output).resolve()
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(output_dir)
    configure_plots()
    start = time.time()

    embeddings_path = Path(args.embeddings).resolve()
    cleaned_dir = Path(args.cleaned_results).resolve()
    split = pd.read_csv(cleaned_dir / "identity_split_cleaned.csv")
    metrics = pd.read_csv(cleaned_dir / "identity_variation_metrics_cleaned.csv")
    exclusions = pd.read_csv(cleaned_dir / "excluded_identities.csv")
    identity_data, validation = load_and_validate_embeddings(embeddings_path)
    excluded = set(exclusions["identity"].astype(str))
    identity_data = {identity: item for identity, item in identity_data.items() if identity not in excluded}
    retained = set(identity_data)
    split = split[split["identity"].isin(retained)].copy()
    metrics = metrics[metrics["identity"].isin(retained)].copy()
    if len(identity_data) != 795 or split["identity"].nunique() != 795:
        raise ValueError("cleaned_795 cohort is incomplete")
    required_images = max(args.enrollment_sizes) + args.probe_blocks * max(args.probe_set_sizes)
    if min(len(item["embeddings"]) for item in identity_data.values()) < required_images:
        raise ValueError(f"Set-to-set protocol requires at least {required_images} images per identity")
    if min(len(item["embeddings"]) for item in identity_data.values()) < 2 * max(args.signature_set_sizes):
        raise ValueError("Signature protocol does not have enough images")

    development_ids = sorted(split.loc[split["split"] == "development", "identity"].astype(str))
    max_dimension = max(max(args.pca_dimensions), args.set_pca_dimension)
    LOGGER.info("Fitting development-only residual PCA whitening (%dD)", max_dimension)
    transform, transform_metadata = make_development_transform(identity_data, development_ids, max_dimension)
    add_projected_embeddings(identity_data, transform)

    robustness_runs, shuffle_runs = evaluate_signature_robustness(identity_data, split, args)
    robustness_summary = aggregate_signature_robustness(robustness_runs)
    shuffle_summary = aggregate_control(shuffle_runs, ["pca_dimension", "set_size", "descriptor_method"])

    eligible, duplicate_audit = make_near_duplicate_index(identity_data, args.near_duplicate_threshold)
    near_runs = evaluate_near_duplicate_control(identity_data, split, eligible, args)
    near_summary = aggregate_control(near_runs, ["control"])

    set_runs, operating, per_identity, tuning = evaluate_set_to_set(identity_data, split, metrics, args)
    set_summary = aggregate_set_to_set(set_runs, operating)
    paired_summary = summarize_paired_gains(per_identity, args.bootstrap_repeats, args.seed)

    robustness_runs.to_csv(output_dir / "signature_robustness_runs.csv", index=False)
    robustness_summary.to_csv(output_dir / "signature_robustness_summary.csv", index=False)
    shuffle_runs.to_csv(output_dir / "label_shuffle_runs.csv", index=False)
    shuffle_summary.to_csv(output_dir / "label_shuffle_summary.csv", index=False)
    duplicate_audit.to_csv(output_dir / "near_duplicate_audit.csv", index=False)
    near_runs.to_csv(output_dir / "near_duplicate_control_runs.csv", index=False)
    near_summary.to_csv(output_dir / "near_duplicate_control_summary.csv", index=False)
    set_runs.to_csv(output_dir / "set_to_set_runs.csv", index=False)
    operating.to_csv(output_dir / "set_to_set_operating_points.csv", index=False)
    set_summary.to_csv(output_dir / "set_to_set_summary.csv", index=False)
    tuning.to_csv(output_dir / "set_to_set_hyperparameter_search.csv.gz", index=False, compression="gzip")
    per_identity.to_csv(output_dir / "set_to_set_per_identity_frr.csv.gz", index=False, compression="gzip")
    paired_summary.to_csv(output_dir / "set_to_set_paired_gain_summary.csv", index=False)

    plot_signature_robustness(robustness_summary, plots_dir)
    plot_controls(shuffle_summary, near_summary, plots_dir)
    plot_set_to_set(set_summary, plots_dir)

    elapsed = time.time() - start
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": "cleaned_795",
        "analysis": "covariance robustness controls and set-to-set verification",
        "config": vars(args),
        "transform": transform_metadata,
        "source_validation": validation,
        "inputs": {
            "embeddings": str(embeddings_path),
            "embeddings_sha256": file_sha256(embeddings_path),
            "cleaned_results": str(cleaned_dir),
        },
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "elapsed_seconds": elapsed,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    write_report(
        output_dir,
        robustness_summary,
        shuffle_summary,
        near_summary,
        duplicate_audit,
        set_summary,
        paired_summary,
        args,
        transform_metadata,
        elapsed,
    )
    LOGGER.info("Completed in %.2f minutes: %s", elapsed / 60, output_dir)


if __name__ == "__main__":
    main()
