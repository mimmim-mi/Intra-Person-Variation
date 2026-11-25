"""Second-order intra-personal variation analysis on cleaned_795.

This extension answers two distinct questions without training a new face backbone:

1. Do covariance/second-moment descriptors contain identity-specific information?
2. Does a personal shrinkage covariance improve one-to-one face verification beyond
   a centroid and a population covariance baseline?

All feature-space transforms and hyperparameters are learned from development
identities only. Test identities remain untouched until final evaluation.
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
import zlib
from dataclasses import dataclass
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
from scipy.stats import wilcoxon
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score, roc_curve

from phan_tich_bien_thien_noi_ca_nhan import (
    bootstrap_mean_ci,
    file_sha256,
    load_and_validate_embeddings,
    normalize_vector,
    rates_by_identity,
    stable_seed,
    threshold_for_far,
)


LOGGER = logging.getLogger("second_order_variation")
GROUP_ORDER = ["low", "medium", "high"]
VERIFY_METHODS = [
    "centroid_cosine",
    "global_mahalanobis",
    "personal_shrinkage",
    "centroid_plus_global",
    "centroid_plus_personal",
]
SIGNATURE_METHODS = [
    "diagonal_variance",
    "sample_covariance",
    "ledoit_wolf_covariance",
]


@dataclass
class SecondOrderProtocol:
    identity_ids: list[str]
    templates: np.ndarray
    raw_means: np.ndarray
    projected_means: np.ndarray
    enrollment_projected_residuals: list[np.ndarray]
    probes: np.ndarray
    probes_projected: np.ndarray
    probe_owner: np.ndarray
    probe_names: np.ndarray


@dataclass
class PersonalModel:
    directions: np.ndarray
    eigenvalues: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Second-order variation analysis")
    parser.add_argument("--embeddings", default="casia_webface_arcface_embeddings.pkl")
    parser.add_argument("--cleaned-results", default="ket_qua_cleaned_795")
    parser.add_argument("--output", default="ket_qua_second_order_variation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--pca-dimension", type=int, default=32)
    parser.add_argument("--signature-set-size", type=int, default=25)
    parser.add_argument(
        "--enrollment-sizes", type=int, nargs="+", default=[3, 5, 10]
    )
    parser.add_argument(
        "--target-fars", type=float, nargs="+", default=[0.01, 0.001]
    )
    parser.add_argument("--dev-impostor-pairs", type=int, default=100_000)
    parser.add_argument("--test-impostor-pairs", type=int, default=250_000)
    parser.add_argument("--pair-chunk-size", type=int, default=25_000)
    parser.add_argument("--bootstrap-repeats", type=int, default=2_000)
    parser.add_argument(
        "--shrinkage-grid",
        type=float,
        nargs="+",
        default=[0.10, 0.25, 0.50, 0.75, 0.90, 0.97, 1.00],
    )
    parser.add_argument(
        "--fusion-grid",
        type=float,
        nargs="+",
        default=[0.0, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0],
    )
    return parser.parse_args()


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    LOGGER.addHandler(console)
    file_handler = logging.FileHandler(
        output_dir / "pipeline.log", mode="w", encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(file_handler)


def identity_permutation(identity: str, count: int, repeat_seed: int) -> np.ndarray:
    identity_code = zlib.crc32(identity.encode("utf-8")) & 0xFFFFFFFF
    rng = np.random.default_rng(stable_seed(repeat_seed, identity_code, count))
    return rng.permutation(count)


def auc_eer(genuine: np.ndarray, impostor: np.ndarray) -> dict[str, float]:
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


def standardize(values: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, float, float]:
    mean = float(np.mean(reference))
    std = float(np.std(reference))
    std = max(std, 1e-8)
    return ((values - mean) / std).astype(np.float32), mean, std


def apply_standardization(values: np.ndarray, mean: float, std: float) -> np.ndarray:
    return ((values - mean) / max(std, 1e-8)).astype(np.float32)


def make_development_transform(
    identity_data: dict,
    development_ids: Sequence[str],
    dimension: int,
) -> tuple[np.ndarray, dict]:
    """Fit PCA whitening on within-identity residuals of development identities."""
    residual_blocks: list[np.ndarray] = []
    for identity in development_ids:
        embeddings = np.asarray(identity_data[identity]["embeddings"], dtype=np.float32)
        residual_blocks.append(embeddings - embeddings.mean(axis=0, keepdims=True))
    residuals = np.concatenate(residual_blocks, axis=0).astype(np.float32, copy=False)
    denominator = max(len(residuals) - len(development_ids), 1)
    covariance = (residuals.T @ residuals).astype(np.float64) / denominator
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    if dimension < 2 or dimension > eigenvectors.shape[1]:
        raise ValueError(f"pca_dimension khong hop le: {dimension}")
    selected_values = eigenvalues[:dimension]
    floor = max(float(selected_values[0]) * 1e-6, 1e-10)
    selected_values = np.maximum(selected_values, floor)
    transform = eigenvectors[:, :dimension] / np.sqrt(selected_values)[None, :]
    metadata = {
        "residual_samples": int(len(residuals)),
        "source_identities": int(len(development_ids)),
        "dimension": int(dimension),
        "explained_within_variation_ratio": float(
            eigenvalues[:dimension].sum() / max(eigenvalues.sum(), 1e-12)
        ),
        "largest_eigenvalue": float(eigenvalues[0]),
        "smallest_selected_eigenvalue": float(selected_values[-1]),
        "eigenvalue_floor": floor,
    }
    del residuals, residual_blocks, covariance, eigenvalues, eigenvectors
    gc.collect()
    return transform.astype(np.float32), metadata


def add_projected_embeddings(identity_data: dict, transform: np.ndarray) -> None:
    for item in identity_data.values():
        embeddings = np.asarray(item["embeddings"], dtype=np.float32)
        item["projected_embeddings"] = (embeddings @ transform).astype(
            np.float32, copy=False
        )


def build_protocol(
    identity_data: dict,
    identity_ids: Sequence[str],
    enrollment_size: int,
    max_enrollment: int,
    repeat_seed: int,
) -> SecondOrderProtocol:
    templates: list[np.ndarray] = []
    raw_means: list[np.ndarray] = []
    projected_means: list[np.ndarray] = []
    enrollment_residuals: list[np.ndarray] = []
    probe_raw: list[np.ndarray] = []
    probe_projected: list[np.ndarray] = []
    probe_owner: list[np.ndarray] = []
    probe_names: list[str] = []

    for owner, identity in enumerate(identity_ids):
        item = identity_data[identity]
        embeddings = np.asarray(item["embeddings"], dtype=np.float32)
        projected = np.asarray(item["projected_embeddings"], dtype=np.float32)
        permutation = identity_permutation(identity, len(embeddings), repeat_seed)
        enrollment_indices = permutation[:enrollment_size]
        probe_indices = permutation[max_enrollment:]
        enrollment = embeddings[enrollment_indices]
        enrollment_projected = projected[enrollment_indices]
        raw_mean = enrollment.mean(axis=0, dtype=np.float64).astype(np.float32)
        projected_mean = enrollment_projected.mean(axis=0, dtype=np.float64).astype(
            np.float32
        )
        templates.append(normalize_vector(raw_mean).astype(np.float32))
        raw_means.append(raw_mean)
        projected_means.append(projected_mean)
        enrollment_residuals.append(
            (enrollment_projected - projected_mean[None, :]).astype(np.float32)
        )
        probe_raw.append(embeddings[probe_indices])
        probe_projected.append(projected[probe_indices])
        probe_owner.append(np.full(len(probe_indices), owner, dtype=np.int32))
        names = item["image_names"]
        probe_names.extend(names[int(index)] for index in probe_indices)

    return SecondOrderProtocol(
        identity_ids=list(identity_ids),
        templates=np.stack(templates).astype(np.float32),
        raw_means=np.stack(raw_means).astype(np.float32),
        projected_means=np.stack(projected_means).astype(np.float32),
        enrollment_projected_residuals=enrollment_residuals,
        probes=np.concatenate(probe_raw).astype(np.float32, copy=False),
        probes_projected=np.concatenate(probe_projected).astype(np.float32, copy=False),
        probe_owner=np.concatenate(probe_owner),
        probe_names=np.asarray(probe_names, dtype=object),
    )


def sample_impostor_pairs(
    protocol: SecondOrderProtocol,
    n_pairs: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_identities = len(protocol.identity_ids)
    counts = np.bincount(protocol.probe_owner, minlength=n_identities)
    starts = np.cumsum(np.r_[0, counts[:-1]])
    source = rng.integers(0, n_identities, size=n_pairs, dtype=np.int32)
    local = np.floor(rng.random(n_pairs) * counts[source]).astype(np.int64)
    probe_index = starts[source] + local
    target = rng.integers(0, n_identities - 1, size=n_pairs, dtype=np.int32)
    target += target >= source
    return probe_index, source, target


def cosine_scores(
    protocol: SecondOrderProtocol,
    probe_indices: np.ndarray,
    targets: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    result = np.empty(len(probe_indices), dtype=np.float32)
    for start in range(0, len(result), chunk_size):
        end = min(start + chunk_size, len(result))
        result[start:end] = np.einsum(
            "ij,ij->i",
            protocol.probes[probe_indices[start:end]],
            protocol.templates[targets[start:end]],
            optimize=True,
        )
    return result


def global_log_likelihood_scores(
    protocol: SecondOrderProtocol,
    probe_indices: np.ndarray,
    targets: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    dimension = protocol.probes_projected.shape[1]
    result = np.empty(len(probe_indices), dtype=np.float32)
    for start in range(0, len(result), chunk_size):
        end = min(start + chunk_size, len(result))
        residual = (
            protocol.probes_projected[probe_indices[start:end]]
            - protocol.projected_means[targets[start:end]]
        )
        result[start:end] = -0.5 * np.sum(residual * residual, axis=1) / dimension
    return result


def make_personal_models(protocol: SecondOrderProtocol) -> list[PersonalModel]:
    models: list[PersonalModel] = []
    for residuals in protocol.enrollment_projected_residuals:
        if len(residuals) <= 1:
            models.append(
                PersonalModel(
                    directions=np.empty((0, residuals.shape[1]), dtype=np.float32),
                    eigenvalues=np.empty(0, dtype=np.float32),
                )
            )
            continue
        _, singular, vt = np.linalg.svd(residuals, full_matrices=False)
        eigenvalues = (singular * singular) / max(len(residuals) - 1, 1)
        keep = eigenvalues > 1e-8
        models.append(
            PersonalModel(
                directions=vt[keep].astype(np.float32, copy=False),
                eigenvalues=eigenvalues[keep].astype(np.float32, copy=False),
            )
        )
    return models


def personal_log_likelihood_matrix(
    protocol: SecondOrderProtocol,
    models: Sequence[PersonalModel],
    probe_indices: np.ndarray,
    targets: np.ndarray,
    alphas: np.ndarray,
) -> np.ndarray:
    """Return one personal Gaussian log-likelihood column per shrinkage alpha."""
    dimension = protocol.probes_projected.shape[1]
    result = np.empty((len(probe_indices), len(alphas)), dtype=np.float32)
    order = np.argsort(targets, kind="stable")
    sorted_targets = targets[order]
    boundaries = np.flatnonzero(np.r_[True, sorted_targets[1:] != sorted_targets[:-1], True])
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        positions = order[left:right]
        target = int(sorted_targets[left])
        residual = (
            protocol.probes_projected[probe_indices[positions]]
            - protocol.projected_means[target]
        ).astype(np.float64)
        base_norm = np.sum(residual * residual, axis=1)
        model = models[target]
        if len(model.eigenvalues):
            projections_sq = np.square(
                residual @ model.directions.astype(np.float64).T
            )
            eigenvalues = model.eigenvalues.astype(np.float64)
        else:
            projections_sq = np.empty((len(residual), 0), dtype=np.float64)
            eigenvalues = np.empty(0, dtype=np.float64)
        for alpha_index, alpha in enumerate(alphas):
            alpha = float(alpha)
            beta = 1.0 - alpha
            if len(eigenvalues):
                personal_eigenvalues = alpha + beta * eigenvalues
                correction = 1.0 / personal_eigenvalues - 1.0 / alpha
                quadratic = base_norm / alpha + projections_sq @ correction
                logdet = (
                    (dimension - len(eigenvalues)) * math.log(alpha)
                    + np.log(personal_eigenvalues).sum()
                )
            else:
                quadratic = base_norm / alpha
                logdet = dimension * math.log(alpha)
            result[positions, alpha_index] = (
                -0.5 * (quadratic + logdet) / dimension
            ).astype(np.float32)
    return result


def genuine_component_scores(
    protocol: SecondOrderProtocol,
    models: Sequence[PersonalModel],
    alphas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(len(protocol.probes), dtype=np.int64)
    cosine = cosine_scores(
        protocol, indices, protocol.probe_owner, chunk_size=max(len(indices), 1)
    )
    global_ll = global_log_likelihood_scores(
        protocol, indices, protocol.probe_owner, chunk_size=max(len(indices), 1)
    )
    personal_ll = personal_log_likelihood_matrix(
        protocol, models, indices, protocol.probe_owner, alphas
    )
    return cosine, global_ll, personal_ll


def impostor_component_scores(
    protocol: SecondOrderProtocol,
    models: Sequence[PersonalModel],
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray],
    alphas: np.ndarray,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probe_indices, _, targets = pairs
    cosine = cosine_scores(protocol, probe_indices, targets, chunk_size)
    global_ll = global_log_likelihood_scores(protocol, probe_indices, targets, chunk_size)
    personal_ll = personal_log_likelihood_matrix(
        protocol, models, probe_indices, targets, alphas
    )
    return cosine, global_ll, personal_ll


def make_standardized_components(
    dev_genuine: tuple[np.ndarray, np.ndarray, np.ndarray],
    dev_impostor: tuple[np.ndarray, np.ndarray, np.ndarray],
    test_genuine: tuple[np.ndarray, np.ndarray, np.ndarray],
    test_impostor: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    dev_g: dict[str, np.ndarray] = {}
    dev_i: dict[str, np.ndarray] = {}
    test_g: dict[str, np.ndarray] = {}
    test_i: dict[str, np.ndarray] = {}
    names = ["cosine", "global"]
    for component_index, name in enumerate(names):
        dev_i[name], mean, std = standardize(
            dev_impostor[component_index], dev_impostor[component_index]
        )
        dev_g[name] = apply_standardization(dev_genuine[component_index], mean, std)
        test_g[name] = apply_standardization(test_genuine[component_index], mean, std)
        test_i[name] = apply_standardization(test_impostor[component_index], mean, std)
    personal_dev_i = np.empty_like(dev_impostor[2])
    personal_dev_g = np.empty_like(dev_genuine[2])
    personal_test_i = np.empty_like(test_impostor[2])
    personal_test_g = np.empty_like(test_genuine[2])
    for index in range(dev_impostor[2].shape[1]):
        personal_dev_i[:, index], mean, std = standardize(
            dev_impostor[2][:, index], dev_impostor[2][:, index]
        )
        personal_dev_g[:, index] = apply_standardization(
            dev_genuine[2][:, index], mean, std
        )
        personal_test_i[:, index] = apply_standardization(
            test_impostor[2][:, index], mean, std
        )
        personal_test_g[:, index] = apply_standardization(
            test_genuine[2][:, index], mean, std
        )
    dev_g["personal"] = personal_dev_g
    dev_i["personal"] = personal_dev_i
    test_g["personal"] = personal_test_g
    test_i["personal"] = personal_test_i
    return dev_g, dev_i, test_g, test_i


def select_hyperparameters(
    dev_g: dict[str, np.ndarray],
    dev_i: dict[str, np.ndarray],
    alphas: np.ndarray,
    fusion_weights: np.ndarray,
    selection_far: float,
) -> tuple[dict[str, dict[str, float]], list[dict]]:
    selections: dict[str, dict[str, float]] = {}
    tuning_rows: list[dict] = []

    fixed = {
        "centroid_cosine": (dev_g["cosine"], dev_i["cosine"], 1.0, 0.0),
        "global_mahalanobis": (dev_g["global"], dev_i["global"], 1.0, 0.0),
    }
    for method, (genuine, impostor, alpha, weight) in fixed.items():
        threshold = threshold_for_far(impostor, selection_far)
        tar = float(np.mean(genuine >= threshold))
        selections[method] = {"alpha": alpha, "fusion_weight": weight}
        tuning_rows.append(
            {
                "method": method,
                "alpha": alpha,
                "fusion_weight": weight,
                "selection_far": selection_far,
                "development_tar": tar,
                "selected": True,
            }
        )

    global_candidates: list[dict] = []
    for weight in fusion_weights:
        genuine = dev_g["cosine"] + float(weight) * dev_g["global"]
        impostor = dev_i["cosine"] + float(weight) * dev_i["global"]
        threshold = threshold_for_far(impostor, selection_far)
        global_candidates.append(
            {
                "method": "centroid_plus_global",
                "alpha": 1.0,
                "fusion_weight": float(weight),
                "selection_far": selection_far,
                "development_tar": float(np.mean(genuine >= threshold)),
            }
        )
    global_candidates.sort(
        key=lambda row: (-row["development_tar"], row["fusion_weight"])
    )
    global_best = global_candidates[0]
    selections["centroid_plus_global"] = {
        "alpha": 1.0,
        "fusion_weight": global_best["fusion_weight"],
    }
    for row in global_candidates:
        row["selected"] = row is global_best
    tuning_rows.extend(global_candidates)

    personal_only_candidates: list[dict] = []
    for alpha_index, alpha in enumerate(alphas):
        genuine = dev_g["personal"][:, alpha_index]
        impostor = dev_i["personal"][:, alpha_index]
        threshold = threshold_for_far(impostor, selection_far)
        personal_only_candidates.append(
            {
                "method": "personal_shrinkage",
                "alpha": float(alpha),
                "fusion_weight": 0.0,
                "selection_far": selection_far,
                "development_tar": float(np.mean(genuine >= threshold)),
                "alpha_index": alpha_index,
            }
        )
    personal_only_candidates.sort(
        key=lambda row: (-row["development_tar"], -row["alpha"])
    )
    personal_only_best = personal_only_candidates[0]
    selections["personal_shrinkage"] = {
        "alpha": personal_only_best["alpha"],
        "fusion_weight": 0.0,
    }
    for row in personal_only_candidates:
        row["selected"] = row is personal_only_best
        row.pop("alpha_index", None)
    tuning_rows.extend(personal_only_candidates)

    personal_fusion_candidates: list[dict] = []
    for alpha_index, alpha in enumerate(alphas):
        for weight in fusion_weights:
            genuine = (
                dev_g["cosine"]
                + float(weight) * dev_g["personal"][:, alpha_index]
            )
            impostor = (
                dev_i["cosine"]
                + float(weight) * dev_i["personal"][:, alpha_index]
            )
            threshold = threshold_for_far(impostor, selection_far)
            personal_fusion_candidates.append(
                {
                    "method": "centroid_plus_personal",
                    "alpha": float(alpha),
                    "fusion_weight": float(weight),
                    "selection_far": selection_far,
                    "development_tar": float(np.mean(genuine >= threshold)),
                }
            )
    personal_fusion_candidates.sort(
        key=lambda row: (
            -row["development_tar"],
            -row["alpha"],
            row["fusion_weight"],
        )
    )
    personal_fusion_best = personal_fusion_candidates[0]
    selections["centroid_plus_personal"] = {
        "alpha": personal_fusion_best["alpha"],
        "fusion_weight": personal_fusion_best["fusion_weight"],
    }
    for row in personal_fusion_candidates:
        row["selected"] = row is personal_fusion_best
    tuning_rows.extend(personal_fusion_candidates)
    return selections, tuning_rows


def scores_for_selection(
    method: str,
    components: dict[str, np.ndarray],
    selection: dict[str, float],
    alphas: np.ndarray,
) -> np.ndarray:
    if method == "centroid_cosine":
        return components["cosine"]
    if method == "global_mahalanobis":
        return components["global"]
    if method == "centroid_plus_global":
        return components["cosine"] + selection["fusion_weight"] * components["global"]
    alpha_index = int(np.argmin(np.abs(alphas - selection["alpha"])))
    personal = components["personal"][:, alpha_index]
    if method == "personal_shrinkage":
        return personal
    if method == "centroid_plus_personal":
        return components["cosine"] + selection["fusion_weight"] * personal
    raise ValueError(f"Unknown method: {method}")


def evaluate_verification(
    identity_data: dict,
    metrics: pd.DataFrame,
    split: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, ...]:
    dev_ids = sorted(split.loc[split["split"] == "development", "identity"])
    test_ids = sorted(split.loc[split["split"] == "test", "identity"])
    metric_index = metrics.set_index("identity")
    test_groups = metric_index.loc[test_ids, "variation_group"].to_numpy(dtype=object)
    test_variation = metric_index.loc[test_ids, "variation_score"].to_numpy(dtype=float)
    max_k = max(args.enrollment_sizes)
    alphas = np.asarray(sorted(set(args.shrinkage_grid)), dtype=np.float64)
    fusion_weights = np.asarray(sorted(set(args.fusion_grid)), dtype=np.float64)
    if np.any(alphas <= 0) or np.any(alphas > 1):
        raise ValueError("Shrinkage alpha phai nam trong (0, 1].")

    run_rows: list[dict] = []
    operating_rows: list[dict] = []
    per_identity_rows: list[dict] = []
    group_rows: list[dict] = []
    tuning_rows: list[dict] = []
    repeat0_probe_rows: list[pd.DataFrame] = []

    for repeat in range(args.repeats):
        repeat_seed = stable_seed(args.seed, repeat, 1601)
        LOGGER.info("Verification repeat %d/%d", repeat + 1, args.repeats)
        dev_pair_reference: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        test_pair_reference: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        reference_probe_names: np.ndarray | None = None
        reference_probe_owners: np.ndarray | None = None

        for enrollment_size in args.enrollment_sizes:
            LOGGER.info("repeat=%d | K=%d", repeat, enrollment_size)
            dev_protocol = build_protocol(
                identity_data, dev_ids, enrollment_size, max_k, repeat_seed
            )
            test_protocol = build_protocol(
                identity_data, test_ids, enrollment_size, max_k, repeat_seed
            )
            if dev_pair_reference is None:
                dev_pair_reference = sample_impostor_pairs(
                    dev_protocol,
                    args.dev_impostor_pairs,
                    np.random.default_rng(stable_seed(repeat_seed, 1701)),
                )
                test_pair_reference = sample_impostor_pairs(
                    test_protocol,
                    args.test_impostor_pairs,
                    np.random.default_rng(stable_seed(repeat_seed, 1702)),
                )
                reference_probe_names = test_protocol.probe_names.copy()
                reference_probe_owners = test_protocol.probe_owner.copy()
            else:
                if not np.array_equal(reference_probe_names, test_protocol.probe_names):
                    raise AssertionError("Probe names changed across enrollment sizes")
                if not np.array_equal(reference_probe_owners, test_protocol.probe_owner):
                    raise AssertionError("Probe owners changed across enrollment sizes")
            assert dev_pair_reference is not None
            assert test_pair_reference is not None

            dev_models = make_personal_models(dev_protocol)
            test_models = make_personal_models(test_protocol)
            dev_genuine_components = genuine_component_scores(
                dev_protocol, dev_models, alphas
            )
            dev_impostor_components = impostor_component_scores(
                dev_protocol,
                dev_models,
                dev_pair_reference,
                alphas,
                args.pair_chunk_size,
            )
            test_genuine_components = genuine_component_scores(
                test_protocol, test_models, alphas
            )
            test_impostor_components = impostor_component_scores(
                test_protocol,
                test_models,
                test_pair_reference,
                alphas,
                args.pair_chunk_size,
            )
            dev_g, dev_i, test_g, test_i = make_standardized_components(
                dev_genuine_components,
                dev_impostor_components,
                test_genuine_components,
                test_impostor_components,
            )
            selection_far = min(args.target_fars)
            selections, candidates = select_hyperparameters(
                dev_g, dev_i, alphas, fusion_weights, selection_far
            )
            for row in candidates:
                tuning_rows.append(
                    {"repeat": repeat, "enrollment_size": enrollment_size, **row}
                )

            probe_owner = test_protocol.probe_owner
            impostor_source_owner = test_pair_reference[1]
            for method in VERIFY_METHODS:
                selection = selections[method]
                dev_genuine = scores_for_selection(method, dev_g, selection, alphas)
                dev_impostor = scores_for_selection(method, dev_i, selection, alphas)
                test_genuine = scores_for_selection(method, test_g, selection, alphas)
                test_impostor = scores_for_selection(method, test_i, selection, alphas)
                dev_global = auc_eer(dev_genuine, dev_impostor)
                test_global = auc_eer(test_genuine, test_impostor)
                run_rows.append(
                    {
                        "repeat": repeat,
                        "enrollment_size": enrollment_size,
                        "method": method,
                        "development_identities": len(dev_ids),
                        "test_identities": len(test_ids),
                        "common_probe_count": len(test_genuine),
                        "selected_alpha": selection["alpha"],
                        "selected_fusion_weight": selection["fusion_weight"],
                        "development_auc": dev_global["auc"],
                        "development_eer": dev_global["eer"],
                        "test_auc": test_global["auc"],
                        "test_eer": test_global["eer"],
                    }
                )
                strict_threshold = None
                for target_far in args.target_fars:
                    development_threshold = threshold_for_far(
                        dev_impostor, target_far
                    )
                    matched_test_threshold = threshold_for_far(
                        test_impostor, target_far
                    )
                    if target_far == selection_far:
                        strict_threshold = development_threshold
                    threshold_configs = [
                        ("development_threshold", development_threshold),
                        ("test_far_matched_diagnostic", matched_test_threshold),
                    ]
                    for threshold_mode, threshold in threshold_configs:
                        accept_genuine = test_genuine >= threshold
                        accept_impostor = test_impostor >= threshold
                        tar_by_id = rates_by_identity(
                            accept_genuine, probe_owner, len(test_ids)
                        )
                        far_by_id = rates_by_identity(
                            accept_impostor, impostor_source_owner, len(test_ids)
                        )
                        frr_by_id = 1.0 - tar_by_id
                        operating_rows.append(
                            {
                                "repeat": repeat,
                                "enrollment_size": enrollment_size,
                                "method": method,
                                "threshold_mode": threshold_mode,
                                "target_far": target_far,
                                "threshold": threshold,
                                "development_far": float(
                                    np.mean(dev_impostor >= threshold)
                                ),
                                "development_tar": float(
                                    np.mean(dev_genuine >= threshold)
                                ),
                                "test_far": float(np.mean(accept_impostor)),
                                "test_tar": float(np.mean(accept_genuine)),
                                "test_frr": float(np.mean(~accept_genuine)),
                            }
                        )
                        for identity_index, identity in enumerate(test_ids):
                            per_identity_rows.append(
                                {
                                    "repeat": repeat,
                                    "enrollment_size": enrollment_size,
                                    "method": method,
                                    "threshold_mode": threshold_mode,
                                    "target_far": target_far,
                                    "identity": identity,
                                    "variation_group": test_groups[identity_index],
                                    "variation_score": test_variation[identity_index],
                                    "genuine_tar": tar_by_id[identity_index],
                                    "genuine_frr": frr_by_id[identity_index],
                                    "sampled_impostor_far": far_by_id[identity_index],
                                }
                            )
                        for group in GROUP_ORDER:
                            identity_mask = test_groups == group
                            identity_indices = np.flatnonzero(identity_mask)
                            probe_mask = np.isin(probe_owner, identity_indices)
                            group_rows.append(
                                {
                                    "repeat": repeat,
                                    "enrollment_size": enrollment_size,
                                    "method": method,
                                    "threshold_mode": threshold_mode,
                                    "target_far": target_far,
                                    "variation_group": group,
                                    "identities": int(identity_mask.sum()),
                                    "variation_score_mean": float(
                                        test_variation[identity_mask].mean()
                                    ),
                                    "genuine_frr_macro": float(
                                        np.mean(frr_by_id[identity_mask])
                                    ),
                                    "genuine_tar_micro": float(
                                        np.mean(accept_genuine[probe_mask])
                                    ),
                                }
                            )
                if repeat == 0:
                    assert strict_threshold is not None
                    repeat0_probe_rows.append(
                        pd.DataFrame(
                            {
                                "identity": np.asarray(test_ids, dtype=object)[probe_owner],
                                "variation_group": test_groups[probe_owner],
                                "image_name": test_protocol.probe_names,
                                "enrollment_size": enrollment_size,
                                "method": method,
                                "threshold_mode": "development_threshold",
                                "score": test_genuine,
                                "threshold": strict_threshold,
                                "false_rejection": test_genuine < strict_threshold,
                            }
                        )
                    )

            del (
                dev_protocol,
                test_protocol,
                dev_models,
                test_models,
                dev_genuine_components,
                dev_impostor_components,
                test_genuine_components,
                test_impostor_components,
                dev_g,
                dev_i,
                test_g,
                test_i,
            )
            gc.collect()

    repeat0_probes = pd.concat(repeat0_probe_rows, ignore_index=True)
    return (
        pd.DataFrame(run_rows),
        pd.DataFrame(operating_rows),
        pd.DataFrame(per_identity_rows),
        pd.DataFrame(group_rows),
        pd.DataFrame(tuning_rows),
        repeat0_probes,
    )


def covariance_descriptor(
    projected: np.ndarray,
    method: str,
    triangle: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, float]:
    centered = projected - projected.mean(axis=0, keepdims=True)
    if method == "ledoit_wolf_covariance":
        estimator = LedoitWolf(assume_centered=True).fit(centered)
        covariance = estimator.covariance_
        shrinkage = float(estimator.shrinkage_)
    else:
        covariance = centered.T @ centered / max(len(centered) - 1, 1)
        shrinkage = 0.0
    if method == "diagonal_variance":
        descriptor = np.diag(covariance) - 1.0
    else:
        centered_covariance = covariance - np.eye(covariance.shape[0])
        descriptor = centered_covariance[triangle]
    return np.asarray(descriptor, dtype=np.float32), shrinkage


def make_signature_descriptors(
    identity_data: dict,
    identity_ids: Sequence[str],
    repeat_seed: int,
    set_size: int,
    method: str,
    triangle: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    first: list[np.ndarray] = []
    second: list[np.ndarray] = []
    shrinkages: list[float] = []
    for identity in identity_ids:
        projected = np.asarray(
            identity_data[identity]["projected_embeddings"], dtype=np.float32
        )
        if len(projected) < 2 * set_size:
            raise ValueError(f"{identity} khong du anh cho hai set covariance")
        permutation = identity_permutation(identity, len(projected), repeat_seed)
        descriptor_a, shrinkage_a = covariance_descriptor(
            projected[permutation[:set_size]], method, triangle
        )
        descriptor_b, shrinkage_b = covariance_descriptor(
            projected[permutation[set_size : 2 * set_size]], method, triangle
        )
        first.append(descriptor_a)
        second.append(descriptor_b)
        shrinkages.extend([shrinkage_a, shrinkage_b])
    return (
        np.stack(first).astype(np.float32),
        np.stack(second).astype(np.float32),
        np.asarray(shrinkages, dtype=np.float32),
    )


def normalize_descriptors(
    first: np.ndarray,
    second: np.ndarray,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    def transform(values: np.ndarray) -> np.ndarray:
        standardized = (values - feature_mean) / feature_std
        norms = np.linalg.norm(standardized, axis=1, keepdims=True)
        return (standardized / np.maximum(norms, 1e-8)).astype(np.float32)

    return transform(first), transform(second)


def evaluate_variation_signatures(
    identity_data: dict,
    split: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dev_ids = sorted(split.loc[split["split"] == "development", "identity"])
    test_ids = sorted(split.loc[split["split"] == "test", "identity"])
    dimension = args.pca_dimension
    triangle = np.triu_indices(dimension)
    run_rows: list[dict] = []
    identity_rows: list[dict] = []

    for repeat in range(args.repeats):
        repeat_seed = stable_seed(args.seed, repeat, 2601)
        LOGGER.info("Variation-signature repeat %d/%d", repeat + 1, args.repeats)
        for method in SIGNATURE_METHODS:
            dev_a, dev_b, dev_shrinkage = make_signature_descriptors(
                identity_data,
                dev_ids,
                repeat_seed,
                args.signature_set_size,
                method,
                triangle,
            )
            pooled_dev = np.concatenate([dev_a, dev_b], axis=0)
            feature_mean = pooled_dev.mean(axis=0)
            feature_std = pooled_dev.std(axis=0)
            feature_std = np.maximum(feature_std, 1e-6)
            test_a, test_b, test_shrinkage = make_signature_descriptors(
                identity_data,
                test_ids,
                repeat_seed,
                args.signature_set_size,
                method,
                triangle,
            )
            test_a, test_b = normalize_descriptors(
                test_a, test_b, feature_mean, feature_std
            )
            similarity = test_a @ test_b.T
            genuine = np.diag(similarity).copy()
            mask = ~np.eye(len(test_ids), dtype=bool)
            impostor = similarity[mask]
            metrics = auc_eer(genuine, impostor)
            ranks = np.argsort(-similarity, axis=1)
            positions = np.empty(len(test_ids), dtype=np.int32)
            for index in range(len(test_ids)):
                positions[index] = int(np.flatnonzero(ranks[index] == index)[0]) + 1
            run_rows.append(
                {
                    "repeat": repeat,
                    "descriptor_method": method,
                    "set_size": args.signature_set_size,
                    "test_identities": len(test_ids),
                    "descriptor_dimension": test_a.shape[1],
                    "auc": metrics["auc"],
                    "eer": metrics["eer"],
                    "rank1_accuracy": float(np.mean(positions == 1)),
                    "rank5_accuracy": float(np.mean(positions <= 5)),
                    "mean_reciprocal_rank": float(np.mean(1.0 / positions)),
                    "genuine_similarity_mean": float(genuine.mean()),
                    "impostor_similarity_mean": float(impostor.mean()),
                    "mean_ledoit_wolf_shrinkage_dev": float(dev_shrinkage.mean()),
                    "mean_ledoit_wolf_shrinkage_test": float(test_shrinkage.mean()),
                }
            )
            for index, identity in enumerate(test_ids):
                identity_rows.append(
                    {
                        "repeat": repeat,
                        "descriptor_method": method,
                        "identity": identity,
                        "genuine_similarity": genuine[index],
                        "retrieval_rank": positions[index],
                        "reciprocal_rank": 1.0 / positions[index],
                    }
                )
            del dev_a, dev_b, pooled_dev, test_a, test_b, similarity, impostor, ranks
            gc.collect()
    return pd.DataFrame(run_rows), pd.DataFrame(identity_rows)


def aggregate_verification(
    runs: pd.DataFrame, operating: pd.DataFrame
) -> pd.DataFrame:
    run_summary = (
        runs.groupby(["method", "enrollment_size"], as_index=False)
        .agg(
            test_auc_mean=("test_auc", "mean"),
            test_auc_std=("test_auc", "std"),
            test_eer_mean=("test_eer", "mean"),
            test_eer_std=("test_eer", "std"),
            selected_alpha_mean=("selected_alpha", "mean"),
            selected_fusion_weight_mean=("selected_fusion_weight", "mean"),
        )
    )
    operating_summary = (
        operating.groupby(
            ["method", "enrollment_size", "threshold_mode", "target_far"],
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
    return operating_summary.merge(run_summary, on=["method", "enrollment_size"])


def aggregate_groups(group_runs: pd.DataFrame) -> pd.DataFrame:
    return (
        group_runs.groupby(
            [
                "variation_group",
                "method",
                "enrollment_size",
                "threshold_mode",
                "target_far",
            ],
            as_index=False,
        )
        .agg(
            identities=("identities", "first"),
            variation_score_mean=("variation_score_mean", "mean"),
            genuine_frr_macro_mean=("genuine_frr_macro", "mean"),
            genuine_frr_macro_std=("genuine_frr_macro", "std"),
            genuine_tar_micro_mean=("genuine_tar_micro", "mean"),
            genuine_tar_micro_std=("genuine_tar_micro", "std"),
        )
        .sort_values(
            [
                "threshold_mode",
                "target_far",
                "enrollment_size",
                "variation_group",
                "method",
            ]
        )
        .reset_index(drop=True)
    )


def benjamini_hochberg(values: pd.Series) -> np.ndarray:
    p = values.to_numpy(dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted[order] = np.minimum(ranked, 1.0)
    return adjusted


def summarize_paired_method_gains(
    per_identity: pd.DataFrame,
    bootstrap_repeats: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    comparisons = [
        ("centroid_cosine", "centroid_plus_global"),
        ("centroid_cosine", "centroid_plus_personal"),
        ("centroid_plus_global", "centroid_plus_personal"),
    ]
    pivot = per_identity.pivot(
        index=[
            "repeat",
            "enrollment_size",
            "threshold_mode",
            "target_far",
            "identity",
            "variation_group",
            "variation_score",
        ],
        columns="method",
        values="genuine_frr",
    ).reset_index()
    detail_frames: list[pd.DataFrame] = []
    for baseline, candidate in comparisons:
        frame = pivot[
            [
                "repeat",
                "enrollment_size",
                "threshold_mode",
                "target_far",
                "identity",
                "variation_group",
                "variation_score",
            ]
        ].copy()
        frame["comparison"] = f"{candidate}_vs_{baseline}"
        frame["baseline_method"] = baseline
        frame["candidate_method"] = candidate
        frame["baseline_frr"] = pivot[baseline]
        frame["candidate_frr"] = pivot[candidate]
        frame["frr_reduction"] = pivot[baseline] - pivot[candidate]
        detail_frames.append(frame)
    detail = pd.concat(detail_frames, ignore_index=True)

    identity_average = (
        detail.groupby(
            [
                "enrollment_size",
                "threshold_mode",
                "target_far",
                "comparison",
                "baseline_method",
                "candidate_method",
                "identity",
                "variation_group",
            ],
            as_index=False,
        )["frr_reduction"]
        .mean()
    )
    rows: list[dict] = []
    for keys, frame in identity_average.groupby(
        [
            "enrollment_size",
            "threshold_mode",
            "target_far",
            "comparison",
            "baseline_method",
            "candidate_method",
        ]
    ):
        (
            enrollment_size,
            threshold_mode,
            target_far,
            comparison,
            baseline,
            candidate,
        ) = keys
        for group in [*GROUP_ORDER, "all"]:
            values = (
                frame["frr_reduction"].to_numpy(dtype=float)
                if group == "all"
                else frame.loc[
                    frame["variation_group"] == group, "frr_reduction"
                ].to_numpy(dtype=float)
            )
            ci_low, ci_high = bootstrap_mean_ci(
                values,
                bootstrap_repeats,
                np.random.default_rng(
                    stable_seed(
                        seed,
                        int(enrollment_size),
                        int(round(target_far * 1_000_000)),
                        zlib.crc32(str(comparison).encode("utf-8")),
                        zlib.crc32(group.encode("utf-8")),
                    )
                ),
            )
            nonzero = values[np.abs(values) > 1e-12]
            p_value = (
                float(wilcoxon(nonzero, alternative="greater").pvalue)
                if len(nonzero)
                else 1.0
            )
            rows.append(
                {
                    "enrollment_size": enrollment_size,
                    "threshold_mode": threshold_mode,
                    "target_far": target_far,
                    "comparison": comparison,
                    "baseline_method": baseline,
                    "candidate_method": candidate,
                    "variation_group": group,
                    "identities": len(values),
                    "mean_frr_reduction": float(np.mean(values)),
                    "median_frr_reduction": float(np.median(values)),
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "fraction_improved": float(np.mean(values > 1e-12)),
                    "fraction_unchanged": float(np.mean(np.abs(values) <= 1e-12)),
                    "fraction_worsened": float(np.mean(values < -1e-12)),
                    "wilcoxon_p_one_sided": p_value,
                }
            )
    summary = pd.DataFrame(rows)
    summary["wilcoxon_p_bh"] = np.nan
    for _, indices in summary.groupby(["threshold_mode", "target_far"]).groups.items():
        summary.loc[indices, "wilcoxon_p_bh"] = benjamini_hochberg(
            summary.loc[indices, "wilcoxon_p_one_sided"]
        )
    return detail, summary.sort_values(
        [
            "threshold_mode",
            "target_far",
            "enrollment_size",
            "comparison",
            "variation_group",
        ]
    ).reset_index(drop=True)


def aggregate_signature_runs(runs: pd.DataFrame) -> pd.DataFrame:
    return (
        runs.groupby("descriptor_method", as_index=False)
        .agg(
            repeats=("repeat", "nunique"),
            set_size=("set_size", "first"),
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
            genuine_similarity_mean=("genuine_similarity_mean", "mean"),
            impostor_similarity_mean=("impostor_similarity_mean", "mean"),
            mean_ledoit_wolf_shrinkage=(
                "mean_ledoit_wolf_shrinkage_test",
                "mean",
            ),
        )
        .sort_values("auc_mean", ascending=False)
        .reset_index(drop=True)
    )


def configure_plots() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "figure.facecolor": "white",
        }
    )


def plot_verification(summary: pd.DataFrame, plots_dir: Path) -> None:
    strict_far = summary["target_far"].min()
    rows = summary[summary["target_far"] == strict_far]
    labels = {
        "centroid_cosine": "Centroid",
        "global_mahalanobis": "Global covariance",
        "personal_shrinkage": "Personal covariance",
        "centroid_plus_global": "Centroid + global",
        "centroid_plus_personal": "Centroid + personal",
    }
    modes = [
        ("development_threshold", "Development-derived threshold"),
        ("test_far_matched_diagnostic", "Matched test FAR diagnostic"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    for ax, (mode, title) in zip(axes, modes):
        mode_rows = rows[rows["threshold_mode"] == mode]
        for method in VERIFY_METHODS:
            subset = mode_rows[mode_rows["method"] == method].sort_values(
                "enrollment_size"
            )
            ax.errorbar(
                subset["enrollment_size"],
                subset["test_tar_mean"],
                yerr=subset["test_tar_std"],
                marker="o",
                capsize=3,
                label=labels[method],
            )
        ax.set_xlabel("Enrollment size K")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Test TAR")
    axes[1].legend(ncol=1, fontsize=9)
    fig.suptitle(f"Second-order verification comparison, target FAR={strict_far:g}")
    fig.tight_layout()
    fig.savefig(plots_dir / "01_second_order_verification_tar.png", dpi=180)
    plt.close(fig)


def plot_signature(summary: pd.DataFrame, plots_dir: Path) -> None:
    labels = {
        "diagonal_variance": "Diagonal variance",
        "sample_covariance": "Sample covariance",
        "ledoit_wolf_covariance": "Ledoit-Wolf covariance",
    }
    rows = summary.sort_values("auc_mean", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    x = np.arange(len(rows))
    axes[0].bar(
        x,
        rows["auc_mean"] - 0.5,
        bottom=0.5,
        yerr=rows["auc_std"],
        capsize=4,
        color=["#0F766E", "#D97706", "#2563EB"],
    )
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=1)
    axes[0].set_xticks(x, [labels[value] for value in rows["descriptor_method"]], rotation=18)
    axes[0].set_ylabel("Covariance-only AUC")
    axes[0].set_title("Identity signal in second moments")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(
        x,
        rows["rank1_accuracy_mean"],
        color=["#0F766E", "#D97706", "#2563EB"],
    )
    chance = 1.0 / float(rows["test_identities"].iloc[0])
    axes[1].axhline(chance, color="black", linestyle="--", linewidth=1, label="Chance")
    axes[1].set_xticks(x, [labels[value] for value in rows["descriptor_method"]], rotation=18)
    axes[1].set_ylabel("Rank-1 retrieval accuracy")
    axes[1].set_title("Covariance-only identity retrieval")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "02_variation_signature.png", dpi=180)
    plt.close(fig)


def plot_paired_gains(summary: pd.DataFrame, plots_dir: Path) -> None:
    strict_far = summary["target_far"].min()
    comparison = "centroid_plus_personal_vs_centroid_cosine"
    rows = summary[
        (summary["target_far"] == strict_far)
        & (summary["threshold_mode"] == "test_far_matched_diagnostic")
        & (summary["comparison"] == comparison)
        & (summary["variation_group"] == "all")
    ].sort_values("enrollment_size")
    error_low = rows["mean_frr_reduction"] - rows["ci95_low"]
    error_high = rows["ci95_high"] - rows["mean_frr_reduction"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.bar(
        rows["enrollment_size"].astype(str),
        rows["mean_frr_reduction"],
        yerr=np.vstack([error_low, error_high]),
        capsize=5,
        color="#0F766E",
    )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("Enrollment size K")
    ax.set_ylabel("Paired FRR reduction")
    ax.set_title(f"Centroid + personal covariance versus centroid, FAR={strict_far:g}")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "03_personal_covariance_frr_gain.png", dpi=180)
    plt.close(fig)


def plot_group_gains(summary: pd.DataFrame, plots_dir: Path) -> None:
    strict_far = summary["target_far"].min()
    comparison = "centroid_plus_personal_vs_centroid_cosine"
    max_k = int(summary["enrollment_size"].max())
    rows = summary[
        (summary["target_far"] == strict_far)
        & (summary["threshold_mode"] == "test_far_matched_diagnostic")
        & (summary["comparison"] == comparison)
        & (summary["enrollment_size"] == max_k)
        & (summary["variation_group"].isin(GROUP_ORDER))
    ].copy()
    rows["variation_group"] = pd.Categorical(
        rows["variation_group"], categories=GROUP_ORDER, ordered=True
    )
    rows = rows.sort_values("variation_group")
    error_low = rows["mean_frr_reduction"] - rows["ci95_low"]
    error_high = rows["ci95_high"] - rows["mean_frr_reduction"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.bar(
        rows["variation_group"].astype(str),
        rows["mean_frr_reduction"],
        yerr=np.vstack([error_low, error_high]),
        capsize=5,
        color=["#16A34A", "#D97706", "#DC2626"],
    )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("Variation group")
    ax.set_ylabel("Paired FRR reduction")
    ax.set_title(f"Personal covariance gain by variation group, K={max_k}")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "04_personal_covariance_gain_by_group.png", dpi=180)
    plt.close(fig)


def markdown_table(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame[list(columns)].iterrows():
        values: list[str] = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.6f}" if isinstance(value, (float, np.floating)) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(
    output_dir: Path,
    verification_summary: pd.DataFrame,
    paired_summary: pd.DataFrame,
    signature_summary: pd.DataFrame,
    transform_metadata: dict,
    elapsed: float,
) -> None:
    strict_far = verification_summary["target_far"].min()
    max_k = int(verification_summary["enrollment_size"].max())
    verification_operational = verification_summary[
        (verification_summary["target_far"] == strict_far)
        & (verification_summary["enrollment_size"] == max_k)
        & (verification_summary["threshold_mode"] == "development_threshold")
    ].copy()
    verification_matched = verification_summary[
        (verification_summary["target_far"] == strict_far)
        & (verification_summary["enrollment_size"] == max_k)
        & (
            verification_summary["threshold_mode"]
            == "test_far_matched_diagnostic"
        )
    ].copy()
    gain_main = paired_summary[
        (paired_summary["target_far"] == strict_far)
        & (paired_summary["enrollment_size"] == max_k)
        & (
            paired_summary["threshold_mode"]
            == "test_far_matched_diagnostic"
        )
        & (
            paired_summary["comparison"]
            == "centroid_plus_personal_vs_centroid_cosine"
        )
        & (paired_summary["variation_group"].isin([*GROUP_ORDER, "all"]))
    ].copy()
    report = f"""# Phân tích moment bậc hai của biến thiên nội cá nhân

## Câu hỏi nghiên cứu

1. Covariance sau khi loại mean có còn chứa tín hiệu nhận dạng identity hay không?
2. Covariance cá nhân có shrinkage có cải thiện xác thực so với centroid và covariance toàn cục hay không?

## Giao thức

- Cohort: `cleaned_795`; development=243 và test=552 identity.
- PCA whitening {transform_metadata['dimension']} chiều chỉ được học từ residual của development identities.
- Không dùng mean trong variation-signature test.
- Mỗi covariance signature được ước lượng từ hai tập ảnh độc lập, mỗi tập {int(signature_summary['set_size'].iloc[0])} ảnh.
- Verification dùng cùng probe và cùng impostor pairs giữa các phương pháp.
- Shrinkage alpha và fusion weight chỉ được chọn trên development tại FAR={strict_far:g}.
- Threshold của từng phương pháp chỉ được học trên development.

## Tín hiệu danh tính trong covariance

{markdown_table(signature_summary, ['descriptor_method', 'auc_mean', 'auc_std', 'eer_mean', 'rank1_accuracy_mean', 'rank5_accuracy_mean', 'mean_reciprocal_rank_mean'])}

## Hiệu năng vận hành tại K={max_k}, threshold học từ development

{markdown_table(verification_operational, ['method', 'test_far_mean', 'test_tar_mean', 'test_tar_std', 'test_eer_mean', 'selected_alpha_mean', 'selected_fusion_weight_mean'])}

## Diagnostic tại K={max_k}, các phương pháp được so ở cùng test FAR={strict_far:g}

{markdown_table(verification_matched, ['method', 'test_far_mean', 'test_tar_mean', 'test_tar_std', 'test_eer_mean', 'selected_alpha_mean', 'selected_fusion_weight_mean'])}

## Mức giảm FRR ghép cặp của centroid + personal covariance

{markdown_table(gain_main, ['variation_group', 'identities', 'mean_frr_reduction', 'ci95_low', 'ci95_high', 'fraction_improved', 'wilcoxon_p_bh'])}

## Cách diễn giải

- Covariance-only AUC lớn hơn 0.5 và retrieval cao hơn chance cho thấy second moment chứa tín hiệu identity sau khi đã loại mean.
- Bảng threshold development phản ánh khả năng triển khai nhưng có thể xuất hiện FAR drift giữa development và test.
- Bảng matched-test-FAR chỉ là diagnostic hậu kiểm để so khả năng phân biệt công bằng; không được dùng như threshold triển khai.
- Personal covariance chỉ có giá trị vận hành nếu `centroid_plus_personal` cải thiện có ý nghĩa so với `centroid_cosine` và `centroid_plus_global` mà không đánh đổi bằng FAR cao hơn.
- Nếu signature test dương nhưng verification không cải thiện, tín hiệu covariance tồn tại nhưng chưa đủ ổn định để giúp một-probe verification với số ảnh enrollment hiện có.
- Covariance signature có thể phản ánh cả trạng thái khuôn mặt và các yếu tố thu nhận ảnh tương quan với identity; không nên diễn giải toàn bộ tín hiệu là đặc điểm sinh học nội tại.
- Đây là mô hình thống kê trên embedding ArcFace cố định, không phải một backbone mới và không phải “M2-Learned”.

Tổng thời gian chạy: {elapsed / 60:.2f} phút.
"""
    (output_dir / "BAO_CAO_SECOND_ORDER_VARIATION.md").write_text(
        report, encoding="utf-8"
    )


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
    metrics = pd.read_csv(cleaned_dir / "identity_variation_metrics_cleaned.csv")
    split = pd.read_csv(cleaned_dir / "identity_split_cleaned.csv")
    exclusions = pd.read_csv(cleaned_dir / "excluded_identities.csv")
    identity_data, validation = load_and_validate_embeddings(embeddings_path)
    excluded_ids = set(exclusions["identity"].astype(str))
    identity_data = {
        identity: item
        for identity, item in identity_data.items()
        if identity not in excluded_ids
    }
    retained = set(identity_data)
    metrics = metrics[metrics["identity"].isin(retained)].copy()
    split = split[split["identity"].isin(retained)].copy()
    if len(identity_data) != 795:
        raise ValueError(f"Expected 795 retained identities, got {len(identity_data)}")
    if split["identity"].nunique() != 795:
        raise ValueError("Split does not cover all retained identities")
    if min(len(item["embeddings"]) for item in identity_data.values()) < max(
        max(args.enrollment_sizes) + 1, 2 * args.signature_set_size
    ):
        raise ValueError("Insufficient images for the requested protocol")

    development_ids = sorted(
        split.loc[split["split"] == "development", "identity"].tolist()
    )
    LOGGER.info("Fitting development-only within-class PCA whitening")
    transform, transform_metadata = make_development_transform(
        identity_data, development_ids, args.pca_dimension
    )
    LOGGER.info(
        "PCA dimension=%d | explained within-class variance=%.4f",
        args.pca_dimension,
        transform_metadata["explained_within_variation_ratio"],
    )
    add_projected_embeddings(identity_data, transform)

    signature_runs, signature_identity = evaluate_variation_signatures(
        identity_data, split, args
    )
    signature_summary = aggregate_signature_runs(signature_runs)
    (
        verification_runs,
        operating_points,
        per_identity,
        group_runs,
        tuning_candidates,
        repeat0_probes,
    ) = evaluate_verification(identity_data, metrics, split, args)
    verification_summary = aggregate_verification(
        verification_runs, operating_points
    )
    group_summary = aggregate_groups(group_runs)
    paired_detail, paired_summary = summarize_paired_method_gains(
        per_identity, args.bootstrap_repeats, args.seed
    )

    signature_runs.to_csv(output_dir / "variation_signature_runs.csv", index=False)
    signature_summary.to_csv(
        output_dir / "variation_signature_summary.csv", index=False
    )
    signature_identity.to_csv(
        output_dir / "variation_signature_identity_results.csv.gz",
        index=False,
        compression="gzip",
    )
    verification_runs.to_csv(
        output_dir / "second_order_verification_runs.csv", index=False
    )
    operating_points.to_csv(output_dir / "second_order_operating_points.csv", index=False)
    verification_summary.to_csv(
        output_dir / "second_order_verification_summary.csv", index=False
    )
    per_identity.to_csv(
        output_dir / "second_order_per_identity.csv.gz",
        index=False,
        compression="gzip",
    )
    group_runs.to_csv(output_dir / "second_order_group_runs.csv", index=False)
    group_summary.to_csv(
        output_dir / "second_order_group_summary.csv", index=False
    )
    tuning_candidates.to_csv(
        output_dir / "second_order_hyperparameter_search.csv.gz",
        index=False,
        compression="gzip",
    )
    paired_detail.to_csv(
        output_dir / "second_order_paired_identity_gains.csv.gz",
        index=False,
        compression="gzip",
    )
    paired_summary.to_csv(
        output_dir / "second_order_paired_gain_summary.csv", index=False
    )
    repeat0_probes.to_csv(
        output_dir / "second_order_probe_scores_repeat0.csv.gz",
        index=False,
        compression="gzip",
    )

    plot_verification(verification_summary, plots_dir)
    plot_signature(signature_summary, plots_dir)
    plot_paired_gains(paired_summary, plots_dir)
    plot_group_gains(paired_summary, plots_dir)

    elapsed = time.time() - start
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": "cleaned_795",
        "analysis": "development-only second-order variation modeling",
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
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    write_report(
        output_dir,
        verification_summary,
        paired_summary,
        signature_summary,
        transform_metadata,
        elapsed,
    )
    LOGGER.info("Completed in %.2f minutes: %s", elapsed / 60, output_dir)
    LOGGER.info("\n%s", signature_summary.to_string(index=False))
    LOGGER.info("\n%s", verification_summary.to_string(index=False))


if __name__ == "__main__":
    main()
