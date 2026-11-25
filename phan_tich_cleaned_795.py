"""Phan tich chinh tren cohort cleaned_795 sau khi loai 126 identity nhiem nhan.

Pipeline nay khong sua/xoa embedding goc. Danh sach loai tru duoc doc tu
``ket_qua_phan_tich_bo_sung/curation_manifest.csv`` va duoc dong bang thanh
``excluded_identities.csv`` trong thu muc ket qua.

Nguyen tac chong ro ri du lieu:
- giu nguyen development/test split cua pipeline goc;
- nguong xac thuc chi hoc tren development;
- moc chia low/medium/high variation chi hoc tren development;
- tat ca ket qua cuoi cung duoc bao cao tren test identities.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn

from phan_tich_bien_thien_noi_ca_nhan import (
    auc_eer,
    bootstrap_mean_ci,
    build_protocol_data,
    correlation_safe,
    create_false_rejection_contact_sheet,
    file_sha256,
    genuine_scores,
    load_and_validate_embeddings,
    normalize_vector,
    rates_by_identity,
    sample_impostor_scores,
    stable_seed,
    threshold_for_far,
)


LOGGER = logging.getLogger("cleaned_795_analysis")
PRIMARY_METRIC = "variation_score"
VARIATION_METRICS = [
    "variation_score",
    "centroid_similarity_std",
    "centroid_tail_distance_q95",
    "genuine_similarity_std",
    "pairwise_tail_distance_q95",
    "genuine_similarity_below_0_2_fraction",
]
GROUP_ORDER = ["low", "medium", "high"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phan tich bien thien noi ca nhan tren cohort cleaned_795."
    )
    parser.add_argument("--embeddings", default="casia_webface_arcface_embeddings.pkl")
    parser.add_argument("--dataset", default=str(Path("archive") / "webface_112x112"))
    parser.add_argument(
        "--main-results", default="ket_qua_bien_thien_noi_ca_nhan"
    )
    parser.add_argument(
        "--curation-manifest",
        default=str(Path("ket_qua_phan_tich_bo_sung") / "curation_manifest.csv"),
    )
    parser.add_argument("--output", default="ket_qua_cleaned_795")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--enrollment-sizes", type=int, nargs="+", default=[1, 3, 5, 10])
    parser.add_argument("--target-fars", type=float, nargs="+", default=[0.01, 0.001])
    parser.add_argument("--dev-impostor-pairs", type=int, default=200_000)
    parser.add_argument("--test-impostor-pairs", type=int, default=500_000)
    parser.add_argument("--pair-chunk-size", type=int, default=25_000)
    parser.add_argument("--bootstrap-repeats", type=int, default=2_000)
    args = parser.parse_args()
    args.enrollment_sizes = tuple(sorted(set(args.enrollment_sizes)))
    args.target_fars = tuple(sorted(set(args.target_fars), reverse=True))
    if args.repeats < 1:
        parser.error("--repeats phai >= 1")
    if any(k < 1 for k in args.enrollment_sizes):
        parser.error("Moi enrollment size phai >= 1")
    if any(not 0 < far < 1 for far in args.target_fars):
        parser.error("Moi target FAR phai nam trong (0, 1)")
    return args


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(output_dir / "pipeline.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(stream)
    LOGGER.addHandler(file_handler)


def sha256_text(values: Iterable[str]) -> str:
    payload = "\n".join(sorted(values)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest().upper()


def add_derived_variation_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["centroid_tail_distance_q95"] = 1.0 - result["centroid_similarity_q05"]
    result["pairwise_tail_distance_q95"] = 1.0 - result["genuine_similarity_q05"]
    missing = [column for column in VARIATION_METRICS if column not in result.columns]
    if missing:
        raise ValueError(f"Thieu variation metrics: {missing}")
    return result


def assign_variation_groups(
    metrics: pd.DataFrame, split: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    # File metrics cua pipeline goc da co the chua cot split. Luon dung file
    # identity_split.csv lam nguon duy nhat de tranh split_x/split_y.
    result = metrics.drop(columns=["split"], errors="ignore").merge(
        split[["identity", "split"]], on="identity", how="left", validate="one_to_one"
    )
    if result["split"].isna().any():
        missing = result.loc[result["split"].isna(), "identity"].tolist()[:10]
        raise ValueError(f"Identity khong co split: {missing}")
    development = result.loc[result["split"] == "development", PRIMARY_METRIC]
    q33, q67 = development.quantile([1 / 3, 2 / 3]).to_numpy(dtype=float)

    def label(value: float) -> str:
        if value <= q33:
            return "low"
        if value <= q67:
            return "medium"
        return "high"

    result["variation_group"] = result[PRIMARY_METRIC].map(label)
    protocol = {
        "primary_metric": PRIMARY_METRIC,
        "cutoff_source": "cleaned development identities only",
        "low_max_inclusive": float(q33),
        "medium_max_inclusive": float(q67),
        "labels": GROUP_ORDER,
    }
    return result, protocol


def make_centroids(identity_data: dict) -> dict[str, np.ndarray]:
    centroids: dict[str, np.ndarray] = {}
    for identity, item in identity_data.items():
        embeddings = np.asarray(item["embeddings"], dtype=np.float32)
        centroids[str(identity)] = normalize_vector(
            embeddings.mean(axis=0, dtype=np.float64)
        ).astype(np.float32, copy=False)
    return centroids


def aggregate_main_results(
    runs: pd.DataFrame, operating: pd.DataFrame
) -> pd.DataFrame:
    global_summary = (
        runs.groupby("enrollment_size", as_index=False)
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
        operating.groupby(["enrollment_size", "target_far"], as_index=False)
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


def aggregate_group_results(group_runs: pd.DataFrame) -> pd.DataFrame:
    return (
        group_runs.groupby(
            ["variation_group", "enrollment_size", "target_far"], as_index=False
        )
        .agg(
            test_identities=("test_identities", "first"),
            variation_score_mean=("variation_score_mean", "first"),
            test_tar_micro_mean=("test_tar_micro", "mean"),
            test_tar_micro_std=("test_tar_micro", "std"),
            test_frr_micro_mean=("test_frr_micro", "mean"),
            test_frr_micro_std=("test_frr_micro", "std"),
            test_frr_macro_mean=("test_frr_macro", "mean"),
            test_frr_macro_std=("test_frr_macro", "std"),
            test_frr_macro_ci95_low_mean=("test_frr_macro_ci95_low", "mean"),
            test_frr_macro_ci95_high_mean=("test_frr_macro_ci95_high", "mean"),
        )
        .sort_values(
            ["target_far", "variation_group", "enrollment_size"], ignore_index=True
        )
    )


def aggregate_correlations(correlations: pd.DataFrame) -> pd.DataFrame:
    return (
        correlations.groupby(
            ["variation_metric", "enrollment_size", "target_far"], as_index=False
        )
        .agg(
            pearson_mean=("pearson", "mean"),
            pearson_std=("pearson", "std"),
            spearman_mean=("spearman", "mean"),
            spearman_std=("spearman", "std"),
        )
        .sort_values(["target_far", "variation_metric", "enrollment_size"])
    )


def evaluate_cleaned(
    identity_data: dict,
    centroids: dict[str, np.ndarray],
    metrics: pd.DataFrame,
    split: pd.DataFrame,
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[pd.DataFrame, ...]:
    dev_ids = sorted(split.loc[split["split"] == "development", "identity"].tolist())
    test_ids = sorted(split.loc[split["split"] == "test", "identity"].tolist())
    metric_index = metrics.set_index("identity")
    test_metric_values = {
        name: metric_index.loc[test_ids, name].to_numpy(dtype=np.float64)
        for name in VARIATION_METRICS
    }
    test_groups = metric_index.loc[test_ids, "variation_group"].to_numpy(dtype=object)

    run_rows: list[dict] = []
    operating_rows: list[dict] = []
    per_identity_rows: list[dict] = []
    group_rows: list[dict] = []
    correlation_rows: list[dict] = []
    probe_frames: list[pd.DataFrame] = []
    canonical_scores: dict[str, np.ndarray] = {}

    total_jobs = args.repeats * len(args.enrollment_sizes)
    job = 0
    for repeat in range(args.repeats):
        for enrollment_size in args.enrollment_sizes:
            job += 1
            LOGGER.info(
                "Verification %d/%d | repeat=%d | K=%d",
                job,
                total_jobs,
                repeat,
                enrollment_size,
            )
            # Namespace 701 trung voi cohort da loc trong phan tich bo sung.
            seed = stable_seed(args.seed, repeat, enrollment_size, 701)
            dev_protocol = build_protocol_data(
                identity_data, centroids, dev_ids, enrollment_size, seed
            )
            dev_genuine = genuine_scores(dev_protocol)
            dev_impostor, _ = sample_impostor_scores(
                dev_protocol,
                args.dev_impostor_pairs,
                np.random.default_rng(stable_seed(seed, 1)),
                args.pair_chunk_size,
            )
            thresholds = {
                far: threshold_for_far(dev_impostor, far) for far in args.target_fars
            }
            dev_global = auc_eer(dev_genuine, dev_impostor)
            del dev_protocol
            gc.collect()

            test_protocol = build_protocol_data(
                identity_data, centroids, test_ids, enrollment_size, seed
            )
            test_genuine = genuine_scores(test_protocol)
            test_impostor, test_impostor_owner = sample_impostor_scores(
                test_protocol,
                args.test_impostor_pairs,
                np.random.default_rng(stable_seed(seed, 2)),
                args.pair_chunk_size,
            )
            test_global = auc_eer(test_genuine, test_impostor)
            run_rows.append(
                {
                    "repeat": repeat,
                    "enrollment_size": enrollment_size,
                    "development_identities": len(dev_ids),
                    "test_identities": len(test_ids),
                    "development_genuine_count": len(dev_genuine),
                    "development_impostor_count": len(dev_impostor),
                    "development_auc": dev_global["auc"],
                    "development_eer": dev_global["eer"],
                    "test_genuine_count": len(test_genuine),
                    "test_impostor_count": len(test_impostor),
                    "test_auc": test_global["auc"],
                    "test_eer": test_global["eer"],
                    "test_genuine_mean": float(test_genuine.mean()),
                    "test_genuine_std": float(test_genuine.std()),
                    "test_impostor_mean": float(test_impostor.mean()),
                    "test_impostor_std": float(test_impostor.std()),
                }
            )

            n_test = len(test_ids)
            for target_far, threshold in thresholds.items():
                accept_genuine = test_genuine >= threshold
                accept_impostor = test_impostor >= threshold
                tar_by_id = rates_by_identity(
                    accept_genuine, test_protocol.probe_owner, n_test
                )
                far_by_id = rates_by_identity(
                    accept_impostor, test_impostor_owner, n_test
                )
                frr_by_id = 1.0 - tar_by_id
                bootstrap_rng = np.random.default_rng(
                    stable_seed(seed, int(target_far * 1_000_000), 3)
                )
                tar_ci_low, tar_ci_high = bootstrap_mean_ci(
                    tar_by_id, args.bootstrap_repeats, bootstrap_rng
                )
                far_ci_low, far_ci_high = bootstrap_mean_ci(
                    far_by_id, args.bootstrap_repeats, bootstrap_rng
                )
                pearson, spearman = correlation_safe(
                    test_metric_values[PRIMARY_METRIC], frr_by_id
                )
                operating_rows.append(
                    {
                        "repeat": repeat,
                        "enrollment_size": enrollment_size,
                        "target_far": target_far,
                        "threshold_selected_on_development": threshold,
                        "development_observed_far": float(np.mean(dev_impostor >= threshold)),
                        "development_tar": float(np.mean(dev_genuine >= threshold)),
                        "test_observed_far_micro": float(np.mean(accept_impostor)),
                        "test_tar_micro": float(np.mean(accept_genuine)),
                        "test_frr_micro": float(np.mean(~accept_genuine)),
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

                for metric_name, metric_values in test_metric_values.items():
                    corr_pearson, corr_spearman = correlation_safe(
                        metric_values, frr_by_id
                    )
                    correlation_rows.append(
                        {
                            "repeat": repeat,
                            "enrollment_size": enrollment_size,
                            "target_far": target_far,
                            "variation_metric": metric_name,
                            "pearson": corr_pearson,
                            "spearman": corr_spearman,
                        }
                    )

                for group in GROUP_ORDER:
                    identity_mask = test_groups == group
                    identity_indices = np.flatnonzero(identity_mask)
                    probe_mask = np.isin(test_protocol.probe_owner, identity_indices)
                    group_frr = frr_by_id[identity_mask]
                    group_ci_low, group_ci_high = bootstrap_mean_ci(
                        group_frr,
                        args.bootstrap_repeats,
                        np.random.default_rng(
                            stable_seed(
                                seed,
                                int(target_far * 1_000_000),
                                GROUP_ORDER.index(group) + 10,
                            )
                        ),
                    )
                    group_rows.append(
                        {
                            "repeat": repeat,
                            "enrollment_size": enrollment_size,
                            "target_far": target_far,
                            "variation_group": group,
                            "test_identities": int(identity_mask.sum()),
                            "variation_score_mean": float(
                                test_metric_values[PRIMARY_METRIC][identity_mask].mean()
                            ),
                            "test_tar_micro": float(accept_genuine[probe_mask].mean()),
                            "test_frr_micro": float((~accept_genuine[probe_mask]).mean()),
                            "test_frr_macro": float(np.nanmean(group_frr)),
                            "test_frr_macro_ci95_low": group_ci_low,
                            "test_frr_macro_ci95_high": group_ci_high,
                        }
                    )

                for identity_index, identity in enumerate(test_ids):
                    row = {
                        "repeat": repeat,
                        "enrollment_size": enrollment_size,
                        "target_far": target_far,
                        "identity": identity,
                        "variation_group": test_groups[identity_index],
                        "genuine_tar": tar_by_id[identity_index],
                        "genuine_frr": frr_by_id[identity_index],
                        "sampled_impostor_far": far_by_id[identity_index],
                    }
                    for metric_name, metric_values in test_metric_values.items():
                        row[metric_name] = metric_values[identity_index]
                    per_identity_rows.append(row)

            if repeat == 0:
                key = f"k{enrollment_size}"
                canonical_scores[f"{key}_test_genuine"] = test_genuine
                canonical_scores[f"{key}_test_impostor"] = test_impostor
                strict_far = min(args.target_fars)
                strict_threshold = thresholds[strict_far]
                owner_groups = test_groups[test_protocol.probe_owner]
                owner_variation = test_metric_values[PRIMARY_METRIC][
                    test_protocol.probe_owner
                ]
                probe_frames.append(
                    pd.DataFrame(
                        {
                            "enrollment_size": enrollment_size,
                            "identity": np.asarray(test_ids, dtype=object)[
                                test_protocol.probe_owner
                            ],
                            "variation_group": owner_groups,
                            "variation_score": owner_variation,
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
                test_genuine,
                test_impostor,
                test_impostor_owner,
            )
            gc.collect()

    np.savez_compressed(output_dir / "score_samples_repeat0.npz", **canonical_scores)
    pd.concat(probe_frames, ignore_index=True).to_csv(
        output_dir / "probe_scores_repeat0.csv.gz", index=False, compression="gzip"
    )
    return (
        pd.DataFrame(run_rows),
        pd.DataFrame(operating_rows),
        pd.DataFrame(per_identity_rows),
        pd.DataFrame(group_rows),
        pd.DataFrame(correlation_rows),
    )


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_variation_distribution(metrics: pd.DataFrame, plots_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(metrics["variation_score"], bins=35, color="#2563EB", alpha=0.85)
    axes[0].set_title("Cleaned identities: variation score")
    axes[0].set_xlabel("Variation score")
    axes[0].set_ylabel("Identity count")
    data = [
        metrics.loc[metrics["variation_group"] == group, "variation_score"]
        for group in GROUP_ORDER
    ]
    axes[1].boxplot(data, tick_labels=GROUP_ORDER, showfliers=False)
    axes[1].set_title("Development-defined variation groups")
    axes[1].set_xlabel("Variation group")
    axes[1].set_ylabel("Variation score")
    fig.tight_layout()
    fig.savefig(plots_dir / "01_cleaned_variation_distribution.png", dpi=180)
    plt.close(fig)


def plot_overall_enrollment(summary: pd.DataFrame, plots_dir: Path) -> None:
    fars = sorted(summary["target_far"].unique())
    fig, axes = plt.subplots(1, len(fars), figsize=(6 * len(fars), 4.5), squeeze=False)
    for ax, far in zip(axes.flat, fars):
        subset = summary[summary["target_far"] == far].sort_values("enrollment_size")
        ax.errorbar(
            subset["enrollment_size"],
            subset["test_tar_micro_mean"],
            yerr=subset["test_tar_micro_std"].fillna(0),
            marker="o",
            capsize=4,
            color="#0F766E",
        )
        ax.set_title(f"Cleaned_795, target FAR={far:g}")
        ax.set_xlabel("Enrollment size K")
        ax.set_ylabel("Test TAR")
        ax.set_xticks(subset["enrollment_size"])
        ax.set_ylim(0.90, 1.0)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(plots_dir / "02_overall_enrollment_effect.png", dpi=180)
    plt.close(fig)


def plot_group_frr(group_summary: pd.DataFrame, plots_dir: Path) -> None:
    fars = sorted(group_summary["target_far"].unique())
    colors = {"low": "#16A34A", "medium": "#D97706", "high": "#DC2626"}
    fig, axes = plt.subplots(1, len(fars), figsize=(6 * len(fars), 4.5), squeeze=False)
    for ax, far in zip(axes.flat, fars):
        subset = group_summary[group_summary["target_far"] == far]
        for group in GROUP_ORDER:
            rows = subset[subset["variation_group"] == group].sort_values(
                "enrollment_size"
            )
            ax.errorbar(
                rows["enrollment_size"],
                rows["test_frr_macro_mean"],
                yerr=rows["test_frr_macro_std"].fillna(0),
                marker="o",
                capsize=3,
                label=group,
                color=colors[group],
            )
        ax.set_title(f"FRR by variation group, FAR={far:g}")
        ax.set_xlabel("Enrollment size K")
        ax.set_ylabel("Macro FRR")
        ax.grid(alpha=0.2)
        ax.legend(title="Variation")
    fig.tight_layout()
    fig.savefig(plots_dir / "03_variation_group_frr.png", dpi=180)
    plt.close(fig)


def plot_variation_vs_frr(per_identity: pd.DataFrame, plots_dir: Path) -> None:
    strict_far = per_identity["target_far"].min()
    averaged = (
        per_identity[per_identity["target_far"] == strict_far]
        .groupby(["identity", "enrollment_size"], as_index=False)
        .agg(variation_score=("variation_score", "first"), genuine_frr=("genuine_frr", "mean"))
    )
    chosen_k = [min(averaged["enrollment_size"]), max(averaged["enrollment_size"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, k in zip(axes, chosen_k):
        rows = averaged[averaged["enrollment_size"] == k]
        ax.scatter(rows["variation_score"], rows["genuine_frr"], s=13, alpha=0.35)
        if rows["variation_score"].nunique() > 1:
            slope, intercept = np.polyfit(
                rows["variation_score"], rows["genuine_frr"], 1
            )
            x = np.linspace(rows["variation_score"].min(), rows["variation_score"].max(), 100)
            ax.plot(x, slope * x + intercept, color="#DC2626", linewidth=2)
        ax.set_title(f"Variation score vs FRR, K={k}, FAR={strict_far:g}")
        ax.set_xlabel("Variation score")
        ax.set_ylabel("Mean identity FRR")
        ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(plots_dir / "04_variation_vs_frr.png", dpi=180)
    plt.close(fig)


def plot_metric_correlations(correlation_summary: pd.DataFrame, plots_dir: Path) -> None:
    strict_far = correlation_summary["target_far"].min()
    subset = correlation_summary[correlation_summary["target_far"] == strict_far]
    pivot = subset.pivot(
        index="variation_metric", columns="enrollment_size", values="spearman_mean"
    ).reindex(VARIATION_METRICS)
    fig, ax = plt.subplots(figsize=(9, 5))
    image = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="RdYlBu_r", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(pivot.columns)), labels=[str(x) for x in pivot.columns])
    ax.set_yticks(np.arange(len(pivot.index)), labels=pivot.index)
    ax.set_xlabel("Enrollment size K")
    ax.set_title(f"Spearman correlation with identity FRR, FAR={strict_far:g}")
    for row in range(len(pivot.index)):
        for column in range(len(pivot.columns)):
            value = pivot.iloc[row, column]
            ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(image, ax=ax, label="Spearman rho")
    fig.tight_layout()
    fig.savefig(plots_dir / "05_metric_frr_correlations.png", dpi=180)
    plt.close(fig)


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame[columns].iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                values.append(f"{value:.6f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(
    output_dir: Path,
    metrics: pd.DataFrame,
    split: pd.DataFrame,
    summary: pd.DataFrame,
    group_summary: pd.DataFrame,
    correlation_summary: pd.DataFrame,
    group_protocol: dict,
    excluded_count: int,
    elapsed: float,
) -> None:
    strict_far = float(summary["target_far"].min())
    main_summary = summary[summary["target_far"] == strict_far].sort_values(
        "enrollment_size"
    )
    group_main = group_summary[group_summary["target_far"] == strict_far].copy()
    group_main["variation_group"] = pd.Categorical(
        group_main["variation_group"], categories=GROUP_ORDER, ordered=True
    )
    group_main = group_main.sort_values(["variation_group", "enrollment_size"])
    corr_main = correlation_summary[
        (correlation_summary["target_far"] == strict_far)
        & (correlation_summary["variation_metric"] == PRIMARY_METRIC)
    ].sort_values("enrollment_size")
    quantile_values = metrics["variation_score"].quantile([0.05, 0.5, 0.95])
    report = f"""# Ket qua chinh: bien thien noi ca nhan tren cleaned_795

## Cohort va giao thuc

- Identity ban dau: {len(metrics) + excluded_count:,}
- Identity loai do label noise: {excluded_count:,}
- Identity giu lai: {len(metrics):,}
- Development identities: {(split['split'] == 'development').sum():,}
- Test identities: {(split['split'] == 'test').sum():,}
- Variation-score Q05 / median / Q95: {quantile_values.loc[0.05]:.4f} / {quantile_values.loc[0.5]:.4f} / {quantile_values.loc[0.95]:.4f}
- Moc low/medium: <= {group_protocol['low_max_inclusive']:.6f}
- Moc medium/high: <= {group_protocol['medium_max_inclusive']:.6f}

Moc variation group duoc hoc chi tren development identities. Threshold xac thuc
duoc chon tren development impostor scores va ap dung nguyen ven sang test.

## Hieu nang tong the tai target FAR={strict_far:g}

{markdown_table(main_summary, ['enrollment_size', 'threshold_mean', 'test_far_micro_mean', 'test_tar_micro_mean', 'test_eer_mean', 'variation_frr_spearman_mean'])}

## FRR theo nhom bien thien tai target FAR={strict_far:g}

{markdown_table(group_main, ['variation_group', 'enrollment_size', 'test_identities', 'variation_score_mean', 'test_frr_macro_mean', 'test_frr_macro_std'])}

## Tuong quan variation score va FRR

{markdown_table(corr_main, ['enrollment_size', 'pearson_mean', 'spearman_mean', 'spearman_std'])}

## Dien giai

- `variation_score` cao hon nghia la embedding cua identity phan tan hon quanh centroid.
- `centroid_tail_distance_q95` va `pairwise_tail_distance_q95` nhan manh phan duoi kho cua phan phoi thay vi chi dung trung binh.
- So sanh low/medium/high cho biet enrollment nhieu anh co giam FRR manh hon o identity co bien thien cao hay khong.
- Ket qua raw 921 identities nen giu lam sensitivity analysis; cleaned_795 la cohort chinh theo quyet dinh kiem soat chat luong.
- Buffalo_l la pretrained model; ket qua nay danh gia bieu dien va giao thuc verification, khong phai thu nghiem train model tu dau.

## Tep ket qua chinh

- `excluded_identities.csv`: danh sach 126 identity bi loai.
- `identity_variation_metrics_cleaned.csv`: chi so bien thien va variation group.
- `verification_summary_by_k.csv`: TAR/FAR/EER tong the.
- `variation_group_performance.csv`: FRR/TAR theo low/medium/high va enrollment size.
- `variation_frr_correlation_summary.csv`: tuong quan cua nhieu variation metric voi FRR.
- `per_identity_performance.csv.gz`: FRR theo identity va repeat.

Tong thoi gian: {elapsed / 60:.2f} phut.
"""
    (output_dir / "BAO_CAO_CLEANED_795.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output).resolve()
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(output_dir)
    configure_plot_style()
    start = time.time()

    embeddings_path = Path(args.embeddings).resolve()
    dataset_path = Path(args.dataset).resolve()
    main_results = Path(args.main_results).resolve()
    manifest_path = Path(args.curation_manifest).resolve()
    for required in [embeddings_path, manifest_path]:
        if not required.is_file():
            raise FileNotFoundError(required)

    manifest = pd.read_csv(manifest_path)
    excluded_ids = set(manifest["identity"].astype(str))
    if len(excluded_ids) != 126:
        raise ValueError(f"Ky vong 126 excluded identities, nhan duoc {len(excluded_ids)}")
    excluded = manifest.copy()
    excluded["exclusion_decision"] = "exclude_identity"
    excluded["exclusion_reason"] = (
        "researcher decision after automatic flagging and direct folder checks found label noise"
    )
    excluded.to_csv(output_dir / "excluded_identities.csv", index=False)

    LOGGER.info("Nap va kiem dinh embedding goc...")
    all_identity_data, full_validation = load_and_validate_embeddings(embeddings_path)
    identity_data = {
        str(identity): item
        for identity, item in all_identity_data.items()
        if str(identity) not in excluded_ids
    }
    if len(identity_data) != 795:
        raise ValueError(f"Ky vong cleaned cohort 795 identities, nhan duoc {len(identity_data)}")
    del all_identity_data
    gc.collect()

    raw_metrics = pd.read_csv(main_results / "identity_variation_metrics.csv")
    metrics = raw_metrics[~raw_metrics["identity"].isin(excluded_ids)].copy()
    metrics = add_derived_variation_metrics(metrics)
    raw_split = pd.read_csv(main_results / "identity_split.csv")
    split = raw_split[~raw_split["identity"].isin(excluded_ids)].copy()
    if set(metrics["identity"]) != set(identity_data) or set(split["identity"]) != set(
        identity_data
    ):
        raise ValueError("Identity set khong khop giua embedding, metrics va split")
    metrics, group_protocol = assign_variation_groups(metrics, split)
    metrics = metrics.sort_values("variation_score", ascending=False, ignore_index=True)
    split = split.sort_values(["split", "identity"], ignore_index=True)
    metrics.to_csv(output_dir / "identity_variation_metrics_cleaned.csv", index=False)
    split.to_csv(output_dir / "identity_split_cleaned.csv", index=False)
    (output_dir / "variation_group_protocol.json").write_text(
        json.dumps(group_protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    image_scores_path = main_results / "image_variation_scores.csv.gz"
    image_scores = pd.read_csv(image_scores_path)
    image_scores = image_scores[~image_scores["identity"].isin(excluded_ids)]
    image_scores.to_csv(
        output_dir / "image_variation_scores_cleaned.csv.gz",
        index=False,
        compression="gzip",
    )
    del image_scores, raw_metrics, raw_split
    gc.collect()

    centroids = make_centroids(identity_data)
    (
        runs,
        operating,
        per_identity,
        group_runs,
        correlations,
    ) = evaluate_cleaned(identity_data, centroids, metrics, split, args, output_dir)

    summary = aggregate_main_results(runs, operating)
    group_summary = aggregate_group_results(group_runs)
    correlation_summary = aggregate_correlations(correlations)
    runs.to_csv(output_dir / "verification_runs.csv", index=False)
    operating.to_csv(output_dir / "operating_point_results.csv", index=False)
    per_identity.to_csv(
        output_dir / "per_identity_performance.csv.gz", index=False, compression="gzip"
    )
    group_runs.to_csv(output_dir / "variation_group_runs.csv", index=False)
    correlations.to_csv(output_dir / "variation_frr_correlations.csv", index=False)
    summary.to_csv(output_dir / "verification_summary_by_k.csv", index=False)
    group_summary.to_csv(output_dir / "variation_group_performance.csv", index=False)
    correlation_summary.to_csv(
        output_dir / "variation_frr_correlation_summary.csv", index=False
    )

    plot_variation_distribution(metrics, plots_dir)
    plot_overall_enrollment(summary, plots_dir)
    plot_group_frr(group_summary, plots_dir)
    plot_variation_vs_frr(per_identity, plots_dir)
    plot_metric_correlations(correlation_summary, plots_dir)
    create_false_rejection_contact_sheet(
        output_dir / "probe_scores_repeat0.csv.gz",
        dataset_path,
        plots_dir / "06_false_rejection_contact_sheet.png",
    )

    cleaned_embedding_count = int(
        sum(len(item["image_names"]) for item in identity_data.values())
    )
    validation_cleaned = {
        "identities": len(identity_data),
        "embeddings": cleaned_embedding_count,
        "embedding_dimension": full_validation["embedding_dimension"],
        "development_identities": int((split["split"] == "development").sum()),
        "test_identities": int((split["split"] == "test").sum()),
        "excluded_identities": len(excluded_ids),
        "excluded_identity_list_sha256": sha256_text(excluded_ids),
    }
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": "cleaned_795",
        "model_from_notebook": "InsightFace buffalo_l / ResNet50@WebFace600K / 512D",
        "data_policy": "126 flagged identities excluded; source embeddings preserved",
        "config": vars(args),
        "full_input_validation": full_validation,
        "cleaned_validation": validation_cleaned,
        "inputs": {
            "embeddings": str(embeddings_path),
            "embeddings_sha256": file_sha256(embeddings_path),
            "curation_manifest": str(manifest_path),
            "curation_manifest_sha256": file_sha256(manifest_path),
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
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    elapsed = time.time() - start
    write_report(
        output_dir,
        metrics,
        split,
        summary,
        group_summary,
        correlation_summary,
        group_protocol,
        len(excluded_ids),
        elapsed,
    )
    LOGGER.info("Hoan tat sau %.2f phut. Ket qua: %s", elapsed / 60, output_dir)
    LOGGER.info("\n%s", summary.to_string(index=False))
    LOGGER.info("\n%s", group_summary.to_string(index=False))


if __name__ == "__main__":
    main()
