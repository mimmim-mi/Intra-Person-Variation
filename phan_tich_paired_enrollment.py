"""Paired/nested enrollment analysis on the cleaned_795 cohort.

For every identity and repeat, one deterministic image permutation is created.
The first 10 images form a nested enrollment pool and every K uses the same
probe images after position 10. Impostor pair sampling is also held fixed across
K within a repeat. Development data selects thresholds; test data is only used
for final evaluation.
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
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import wilcoxon

from phan_tich_bien_thien_noi_ca_nhan import (
    ProtocolData,
    auc_eer,
    bootstrap_mean_ci,
    create_enrollment_template,
    file_sha256,
    genuine_scores,
    load_and_validate_embeddings,
    load_image_or_placeholder,
    normalize_vector,
    rates_by_identity,
    sample_impostor_scores,
    stable_seed,
    threshold_for_far,
)


LOGGER = logging.getLogger("paired_enrollment")
GROUP_ORDER = ["low", "medium", "high"]
TRANSITIONS = [(1, 3), (3, 5), (5, 10), (1, 10)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paired nested enrollment analysis")
    parser.add_argument("--embeddings", default="casia_webface_arcface_embeddings.pkl")
    parser.add_argument("--dataset", default=str(Path("archive") / "webface_112x112"))
    parser.add_argument("--cleaned-results", default="ket_qua_cleaned_795")
    parser.add_argument("--output", default="ket_qua_paired_enrollment")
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
    if args.enrollment_sizes != (1, 3, 5, 10):
        parser.error("Paired protocol nay yeu cau enrollment sizes 1 3 5 10")
    if args.repeats < 1:
        parser.error("--repeats phai >= 1")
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


def make_centroids(identity_data: dict) -> dict[str, np.ndarray]:
    return {
        identity: normalize_vector(
            np.asarray(item["embeddings"], dtype=np.float32).mean(
                axis=0, dtype=np.float64
            )
        ).astype(np.float32, copy=False)
        for identity, item in identity_data.items()
    }


def identity_permutation(identity: str, count: int, repeat_seed: int) -> np.ndarray:
    identity_code = zlib.crc32(identity.encode("utf-8")) & 0xFFFFFFFF
    rng = np.random.default_rng(stable_seed(repeat_seed, identity_code, 811))
    return rng.permutation(count)


def build_nested_protocol(
    identity_data: dict,
    centroids: dict[str, np.ndarray],
    identity_ids: list[str],
    enrollment_size: int,
    max_enrollment_size: int,
    repeat_seed: int,
) -> ProtocolData:
    templates: list[np.ndarray] = []
    probes: list[np.ndarray] = []
    owners: list[np.ndarray] = []
    names: list[str] = []
    centroid_scores: list[np.ndarray] = []
    for owner, identity in enumerate(identity_ids):
        item = identity_data[identity]
        embeddings = np.asarray(item["embeddings"], dtype=np.float32)
        if embeddings.shape[0] <= max_enrollment_size:
            raise ValueError(f"{identity} khong du anh cho max K={max_enrollment_size}")
        permutation = identity_permutation(identity, embeddings.shape[0], repeat_seed)
        enrollment_indices = permutation[:enrollment_size]
        probe_indices = permutation[max_enrollment_size:]
        templates.append(create_enrollment_template(embeddings[enrollment_indices]))
        probes.append(embeddings[probe_indices])
        owners.append(np.full(len(probe_indices), owner, dtype=np.int32))
        image_names = item["image_names"]
        names.extend(image_names[int(index)] for index in probe_indices)
        centroid_scores.append(
            (embeddings[probe_indices] @ centroids[identity]).astype(np.float32)
        )
    return ProtocolData(
        identity_ids=identity_ids,
        templates=np.stack(templates).astype(np.float32, copy=False),
        probes=np.concatenate(probes).astype(np.float32, copy=False),
        probe_owner=np.concatenate(owners),
        probe_names=np.asarray(names, dtype=object),
        probe_centroid_similarity=np.concatenate(centroid_scores),
    )


def aggregate_overall(runs: pd.DataFrame, operating: pd.DataFrame) -> pd.DataFrame:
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
            threshold_mean=("threshold", "mean"),
            threshold_std=("threshold", "std"),
            test_far_mean=("test_far", "mean"),
            test_far_std=("test_far", "std"),
            test_tar_mean=("test_tar", "mean"),
            test_tar_std=("test_tar", "std"),
            test_frr_mean=("test_frr", "mean"),
            test_frr_std=("test_frr", "std"),
        )
    )
    return operating_summary.merge(global_summary, on="enrollment_size", how="left")


def aggregate_group(group_runs: pd.DataFrame) -> pd.DataFrame:
    return (
        group_runs.groupby(
            ["variation_group", "enrollment_size", "target_far"], as_index=False
        )
        .agg(
            test_identities=("test_identities", "first"),
            variation_score_mean=("variation_score_mean", "first"),
            test_frr_macro_mean=("test_frr_macro", "mean"),
            test_frr_macro_std=("test_frr_macro", "std"),
            test_tar_micro_mean=("test_tar_micro", "mean"),
            test_tar_micro_std=("test_tar_micro", "std"),
        )
        .sort_values(["target_far", "variation_group", "enrollment_size"])
    )


def benjamini_hochberg(values: pd.Series) -> np.ndarray:
    p = values.to_numpy(dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def summarize_paired_gains(
    paired_rows: pd.DataFrame, bootstrap_repeats: int, seed: int
) -> pd.DataFrame:
    identity_means = (
        paired_rows.groupby(
            ["target_far", "transition", "from_k", "to_k", "identity", "variation_group"],
            as_index=False,
        )
        .agg(frr_reduction=("frr_reduction", "mean"))
    )
    summary_rows: list[dict] = []
    for keys, frame in identity_means.groupby(
        ["target_far", "transition", "from_k", "to_k"], sort=True
    ):
        target_far, transition, from_k, to_k = keys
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
                        int(target_far * 1_000_000),
                        int(from_k),
                        int(to_k),
                        GROUP_ORDER.index(group) if group in GROUP_ORDER else 9,
                    )
                ),
            )
            nonzero = values[~np.isclose(values, 0.0, atol=1e-12)]
            if nonzero.size == 0:
                p_value = 1.0
            else:
                p_value = float(
                    wilcoxon(
                        nonzero,
                        alternative="greater",
                        zero_method="wilcox",
                        method="auto",
                    ).pvalue
                )
            summary_rows.append(
                {
                    "target_far": target_far,
                    "transition": transition,
                    "from_k": from_k,
                    "to_k": to_k,
                    "variation_group": group,
                    "identities": len(values),
                    "mean_frr_reduction": float(np.mean(values)),
                    "median_frr_reduction": float(np.median(values)),
                    "std_frr_reduction": float(np.std(values, ddof=1)),
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "fraction_improved": float(np.mean(values > 1e-12)),
                    "fraction_unchanged": float(np.mean(np.isclose(values, 0.0, atol=1e-12))),
                    "fraction_worsened": float(np.mean(values < -1e-12)),
                    "wilcoxon_p_one_sided": p_value,
                }
            )
    summary = pd.DataFrame(summary_rows)
    summary["wilcoxon_p_bh"] = np.nan
    for far, index in summary.groupby("target_far").groups.items():
        summary.loc[index, "wilcoxon_p_bh"] = benjamini_hochberg(
            summary.loc[index, "wilcoxon_p_one_sided"]
        )
    return summary.sort_values(
        ["target_far", "transition", "variation_group"], ignore_index=True
    )


def summarize_probe_transitions(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(["target_far", "transition", "variation_group"], as_index=False)
        .agg(
            probes=("probes", "first"),
            from_rejected_mean=("from_rejected", "mean"),
            rescued_mean=("rescued", "mean"),
            worsened_mean=("worsened", "mean"),
            rescue_rate_mean=("rescue_rate", "mean"),
            rescue_rate_std=("rescue_rate", "std"),
            worsened_rate_mean=("worsened_rate", "mean"),
            net_reduction_rate_mean=("net_reduction_rate", "mean"),
        )
        .sort_values(["target_far", "transition", "variation_group"])
    )


def evaluate(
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
    test_groups = metric_index.loc[test_ids, "variation_group"].to_numpy(dtype=object)
    test_variation = metric_index.loc[test_ids, "variation_score"].to_numpy(dtype=float)
    max_k = max(args.enrollment_sizes)

    run_rows: list[dict] = []
    operating_rows: list[dict] = []
    per_identity_rows: list[dict] = []
    group_rows: list[dict] = []
    probe_transition_rows: list[dict] = []
    repeat_zero_wide: pd.DataFrame | None = None

    for repeat in range(args.repeats):
        LOGGER.info("Paired repeat %d/%d", repeat + 1, args.repeats)
        repeat_seed = stable_seed(args.seed, repeat, 801)
        test_scores: dict[int, np.ndarray] = {}
        test_decisions: dict[float, dict[int, np.ndarray]] = {
            far: {} for far in args.target_fars
        }
        thresholds_by_far: dict[float, dict[int, float]] = {
            far: {} for far in args.target_fars
        }
        reference_names: np.ndarray | None = None
        reference_owners: np.ndarray | None = None
        reference_centroid_similarity: np.ndarray | None = None

        for enrollment_size in args.enrollment_sizes:
            LOGGER.info("repeat=%d | K=%d", repeat, enrollment_size)
            dev_protocol = build_nested_protocol(
                identity_data,
                centroids,
                dev_ids,
                enrollment_size,
                max_k,
                repeat_seed,
            )
            dev_genuine = genuine_scores(dev_protocol)
            dev_impostor, _ = sample_impostor_scores(
                dev_protocol,
                args.dev_impostor_pairs,
                np.random.default_rng(stable_seed(repeat_seed, 901)),
                args.pair_chunk_size,
            )
            thresholds = {
                far: threshold_for_far(dev_impostor, far) for far in args.target_fars
            }
            dev_global = auc_eer(dev_genuine, dev_impostor)
            del dev_protocol
            gc.collect()

            test_protocol = build_nested_protocol(
                identity_data,
                centroids,
                test_ids,
                enrollment_size,
                max_k,
                repeat_seed,
            )
            if reference_names is None:
                reference_names = test_protocol.probe_names.copy()
                reference_owners = test_protocol.probe_owner.copy()
                reference_centroid_similarity = test_protocol.probe_centroid_similarity.copy()
            else:
                if not np.array_equal(reference_names, test_protocol.probe_names):
                    raise AssertionError("Probe names changed across K")
                if not np.array_equal(reference_owners, test_protocol.probe_owner):
                    raise AssertionError("Probe owners changed across K")

            test_genuine = genuine_scores(test_protocol)
            test_impostor, test_impostor_owner = sample_impostor_scores(
                test_protocol,
                args.test_impostor_pairs,
                np.random.default_rng(stable_seed(repeat_seed, 902)),
                args.pair_chunk_size,
            )
            test_global = auc_eer(test_genuine, test_impostor)
            test_scores[enrollment_size] = test_genuine.copy()
            run_rows.append(
                {
                    "repeat": repeat,
                    "enrollment_size": enrollment_size,
                    "development_identities": len(dev_ids),
                    "test_identities": len(test_ids),
                    "common_probe_count": len(test_genuine),
                    "development_auc": dev_global["auc"],
                    "development_eer": dev_global["eer"],
                    "test_auc": test_global["auc"],
                    "test_eer": test_global["eer"],
                    "test_genuine_mean": float(test_genuine.mean()),
                    "test_impostor_mean": float(test_impostor.mean()),
                }
            )

            n_test = len(test_ids)
            for target_far, threshold in thresholds.items():
                thresholds_by_far[target_far][enrollment_size] = threshold
                accept_genuine = test_genuine >= threshold
                accept_impostor = test_impostor >= threshold
                rejected = ~accept_genuine
                test_decisions[target_far][enrollment_size] = rejected.copy()
                tar_by_id = rates_by_identity(
                    accept_genuine, test_protocol.probe_owner, n_test
                )
                far_by_id = rates_by_identity(
                    accept_impostor, test_impostor_owner, n_test
                )
                frr_by_id = 1.0 - tar_by_id
                operating_rows.append(
                    {
                        "repeat": repeat,
                        "enrollment_size": enrollment_size,
                        "target_far": target_far,
                        "threshold": threshold,
                        "development_far": float(np.mean(dev_impostor >= threshold)),
                        "development_tar": float(np.mean(dev_genuine >= threshold)),
                        "test_far": float(np.mean(accept_impostor)),
                        "test_tar": float(np.mean(accept_genuine)),
                        "test_frr": float(np.mean(rejected)),
                    }
                )
                for group in GROUP_ORDER:
                    identity_mask = test_groups == group
                    identity_indices = np.flatnonzero(identity_mask)
                    probe_mask = np.isin(test_protocol.probe_owner, identity_indices)
                    group_rows.append(
                        {
                            "repeat": repeat,
                            "enrollment_size": enrollment_size,
                            "target_far": target_far,
                            "variation_group": group,
                            "test_identities": int(identity_mask.sum()),
                            "variation_score_mean": float(test_variation[identity_mask].mean()),
                            "test_frr_macro": float(np.mean(frr_by_id[identity_mask])),
                            "test_tar_micro": float(np.mean(accept_genuine[probe_mask])),
                        }
                    )
                for index, identity in enumerate(test_ids):
                    per_identity_rows.append(
                        {
                            "repeat": repeat,
                            "enrollment_size": enrollment_size,
                            "target_far": target_far,
                            "identity": identity,
                            "variation_group": test_groups[index],
                            "variation_score": test_variation[index],
                            "genuine_tar": tar_by_id[index],
                            "genuine_frr": frr_by_id[index],
                            "sampled_impostor_far": far_by_id[index],
                        }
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

        assert reference_names is not None
        assert reference_owners is not None
        assert reference_centroid_similarity is not None
        probe_groups = test_groups[reference_owners]
        for target_far in args.target_fars:
            decisions = test_decisions[target_far]
            for from_k, to_k in TRANSITIONS:
                transition = f"K{from_k}_to_K{to_k}"
                from_rejected = decisions[from_k]
                to_rejected = decisions[to_k]
                for group in [*GROUP_ORDER, "all"]:
                    mask = (
                        np.ones(len(probe_groups), dtype=bool)
                        if group == "all"
                        else probe_groups == group
                    )
                    source_rejected = from_rejected[mask]
                    destination_rejected = to_rejected[mask]
                    rescued = source_rejected & ~destination_rejected
                    worsened = ~source_rejected & destination_rejected
                    rejected_count = int(source_rejected.sum())
                    accepted_count = int((~source_rejected).sum())
                    probe_transition_rows.append(
                        {
                            "repeat": repeat,
                            "target_far": target_far,
                            "transition": transition,
                            "from_k": from_k,
                            "to_k": to_k,
                            "variation_group": group,
                            "probes": int(mask.sum()),
                            "from_rejected": rejected_count,
                            "rescued": int(rescued.sum()),
                            "worsened": int(worsened.sum()),
                            "rescue_rate": float(rescued.sum() / max(rejected_count, 1)),
                            "worsened_rate": float(worsened.sum() / max(accepted_count, 1)),
                            "net_reduction_rate": float(
                                (source_rejected.sum() - destination_rejected.sum())
                                / max(mask.sum(), 1)
                            ),
                        }
                    )

        if repeat == 0:
            strict_far = min(args.target_fars)
            repeat_zero_wide = pd.DataFrame(
                {
                    "identity": np.asarray(test_ids, dtype=object)[reference_owners],
                    "variation_group": probe_groups,
                    "variation_score": test_variation[reference_owners],
                    "image_name": reference_names,
                    "centroid_similarity": reference_centroid_similarity,
                }
            )
            for enrollment_size in args.enrollment_sizes:
                repeat_zero_wide[f"genuine_score_k{enrollment_size}"] = test_scores[
                    enrollment_size
                ]
                repeat_zero_wide[f"threshold_k{enrollment_size}"] = thresholds_by_far[
                    strict_far
                ][enrollment_size]
                repeat_zero_wide[f"false_rejection_k{enrollment_size}"] = test_decisions[
                    strict_far
                ][enrollment_size]
            repeat_zero_wide["rescued_k1_to_k3"] = (
                repeat_zero_wide["false_rejection_k1"]
                & ~repeat_zero_wide["false_rejection_k3"]
            )
            repeat_zero_wide["still_rejected_k10"] = repeat_zero_wide[
                "false_rejection_k10"
            ]

    per_identity = pd.DataFrame(per_identity_rows)
    pivot = per_identity.pivot(
        index=["repeat", "target_far", "identity", "variation_group", "variation_score"],
        columns="enrollment_size",
        values="genuine_frr",
    ).reset_index()
    paired_frames: list[pd.DataFrame] = []
    for from_k, to_k in TRANSITIONS:
        frame = pivot[
            ["repeat", "target_far", "identity", "variation_group", "variation_score"]
        ].copy()
        frame["transition"] = f"K{from_k}_to_K{to_k}"
        frame["from_k"] = from_k
        frame["to_k"] = to_k
        frame["frr_from"] = pivot[from_k]
        frame["frr_to"] = pivot[to_k]
        frame["frr_reduction"] = pivot[from_k] - pivot[to_k]
        paired_frames.append(frame)
    paired = pd.concat(paired_frames, ignore_index=True)
    paired_summary = summarize_paired_gains(
        paired, args.bootstrap_repeats, args.seed
    )
    probe_transitions = pd.DataFrame(probe_transition_rows)
    probe_summary = summarize_probe_transitions(probe_transitions)

    if repeat_zero_wide is None:
        raise RuntimeError("Khong tao duoc paired probe file")
    repeat_zero_wide.to_csv(
        output_dir / "paired_probe_scores_repeat0.csv.gz",
        index=False,
        compression="gzip",
    )
    return (
        pd.DataFrame(run_rows),
        pd.DataFrame(operating_rows),
        per_identity,
        pd.DataFrame(group_rows),
        paired,
        paired_summary,
        probe_transitions,
        probe_summary,
        repeat_zero_wide,
    )


def configure_plots() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_overall(summary: pd.DataFrame, plots_dir: Path) -> None:
    fars = sorted(summary["target_far"].unique())
    fig, axes = plt.subplots(1, len(fars), figsize=(6 * len(fars), 4.5), squeeze=False)
    for ax, far in zip(axes.flat, fars):
        rows = summary[summary["target_far"] == far].sort_values("enrollment_size")
        ax.errorbar(
            rows["enrollment_size"],
            rows["test_tar_mean"],
            yerr=rows["test_tar_std"].fillna(0),
            marker="o",
            capsize=4,
            color="#0F766E",
        )
        ax.set_title(f"Paired common-probe TAR, FAR={far:g}")
        ax.set_xlabel("Enrollment size K")
        ax.set_ylabel("Test TAR")
        ax.set_xticks(rows["enrollment_size"])
        ax.set_ylim(0.90, 1.0)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(plots_dir / "01_paired_overall_tar.png", dpi=180)
    plt.close(fig)


def plot_group_frr(group_summary: pd.DataFrame, plots_dir: Path) -> None:
    strict_far = group_summary["target_far"].min()
    colors = {"low": "#16A34A", "medium": "#D97706", "high": "#DC2626"}
    fig, ax = plt.subplots(figsize=(7, 5))
    for group in GROUP_ORDER:
        rows = group_summary[
            (group_summary["target_far"] == strict_far)
            & (group_summary["variation_group"] == group)
        ].sort_values("enrollment_size")
        ax.errorbar(
            rows["enrollment_size"],
            rows["test_frr_macro_mean"],
            yerr=rows["test_frr_macro_std"].fillna(0),
            marker="o",
            capsize=3,
            label=group,
            color=colors[group],
        )
    ax.set_title(f"Paired macro FRR by variation group, FAR={strict_far:g}")
    ax.set_xlabel("Enrollment size K")
    ax.set_ylabel("Macro FRR")
    ax.set_xticks([1, 3, 5, 10])
    ax.grid(alpha=0.2)
    ax.legend(title="Variation")
    fig.tight_layout()
    fig.savefig(plots_dir / "02_paired_group_frr.png", dpi=180)
    plt.close(fig)


def plot_frr_reduction(summary: pd.DataFrame, plots_dir: Path) -> None:
    strict_far = summary["target_far"].min()
    rows = summary[
        (summary["target_far"] == strict_far)
        & (summary["variation_group"].isin(GROUP_ORDER))
    ].copy()
    transitions = [f"K{a}_to_K{b}" for a, b in TRANSITIONS]
    x = np.arange(len(transitions))
    width = 0.24
    colors = {"low": "#16A34A", "medium": "#D97706", "high": "#DC2626"}
    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, group in enumerate(GROUP_ORDER):
        group_rows = rows[rows["variation_group"] == group].set_index("transition").loc[
            transitions
        ]
        means = group_rows["mean_frr_reduction"].to_numpy()
        yerr = np.vstack(
            [
                means - group_rows["ci95_low"].to_numpy(),
                group_rows["ci95_high"].to_numpy() - means,
            ]
        )
        ax.bar(
            x + (offset - 1) * width,
            means,
            width,
            yerr=yerr,
            capsize=3,
            label=group,
            color=colors[group],
        )
    ax.axhline(0, color="#374151", linewidth=1)
    ax.set_xticks(x, labels=[x.replace("_", " ") for x in transitions])
    ax.set_ylabel("Mean paired FRR reduction")
    ax.set_title(f"Paired FRR reduction with 95% bootstrap CI, FAR={strict_far:g}")
    ax.legend(title="Variation")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(plots_dir / "03_paired_frr_reduction.png", dpi=180)
    plt.close(fig)


def plot_rescue_rates(summary: pd.DataFrame, plots_dir: Path) -> None:
    strict_far = summary["target_far"].min()
    rows = summary[
        (summary["target_far"] == strict_far)
        & (summary["variation_group"].isin(GROUP_ORDER))
    ]
    transitions = [f"K{a}_to_K{b}" for a, b in TRANSITIONS]
    x = np.arange(len(transitions))
    width = 0.24
    colors = {"low": "#16A34A", "medium": "#D97706", "high": "#DC2626"}
    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, group in enumerate(GROUP_ORDER):
        values = (
            rows[rows["variation_group"] == group]
            .set_index("transition")
            .loc[transitions, "rescue_rate_mean"]
            .to_numpy()
        )
        ax.bar(
            x + (offset - 1) * width,
            values,
            width,
            label=group,
            color=colors[group],
        )
    ax.set_xticks(x, labels=[x.replace("_", " ") for x in transitions])
    ax.set_ylabel("Rescue rate among probes rejected at source K")
    ax.set_title(f"Probe rescue rate, FAR={strict_far:g}")
    ax.set_ylim(0, 1)
    ax.legend(title="Variation")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(plots_dir / "04_probe_rescue_rates.png", dpi=180)
    plt.close(fig)


def plot_identity_scatter(
    paired: pd.DataFrame, plots_dir: Path
) -> None:
    strict_far = paired["target_far"].min()
    rows = (
        paired[
            (paired["target_far"] == strict_far)
            & (paired["transition"] == "K1_to_K3")
        ]
        .groupby(["identity", "variation_group"], as_index=False)
        .agg(frr_k1=("frr_from", "mean"), frr_k3=("frr_to", "mean"))
    )
    colors = {"low": "#16A34A", "medium": "#D97706", "high": "#DC2626"}
    fig, ax = plt.subplots(figsize=(6, 6))
    for group in GROUP_ORDER:
        group_rows = rows[rows["variation_group"] == group]
        ax.scatter(
            group_rows["frr_k1"],
            group_rows["frr_k3"],
            s=16,
            alpha=0.5,
            label=group,
            color=colors[group],
        )
    limit = max(rows["frr_k1"].max(), rows["frr_k3"].max())
    ax.plot([0, limit], [0, limit], linestyle="--", color="#374151")
    ax.set_xlabel("Identity FRR at K=1")
    ax.set_ylabel("Identity FRR at K=3")
    ax.set_title(f"Paired identity FRR: K=1 vs K=3, FAR={strict_far:g}")
    ax.legend(title="Variation")
    ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(plots_dir / "05_identity_frr_k1_vs_k3.png", dpi=180)
    plt.close(fig)


def create_probe_contact_sheet(
    frame: pd.DataFrame,
    dataset_dir: Path,
    output_path: Path,
    title: str,
    sort_column: str,
    limit: int = 20,
) -> None:
    selected = frame.sort_values(sort_column, ascending=True).head(limit)
    if selected.empty:
        return
    columns = 5
    rows = math.ceil(len(selected) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(15, 3.4 * rows))
    axes = np.asarray(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for ax, (_, row) in zip(axes, selected.iterrows()):
        image = load_image_or_placeholder(
            dataset_dir / str(row["identity"]) / str(row["image_name"])
        )
        ax.imshow(image)
        ax.set_title(
            f"{row['identity']} | {row['variation_group']}\n"
            f"K1={row['genuine_score_k1']:.3f}, K3={row['genuine_score_k3']:.3f}, "
            f"K10={row['genuine_score_k10']:.3f}",
            fontsize=8,
        )
        ax.axis("off")
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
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
            values.append(f"{value:.6f}" if isinstance(value, (float, np.floating)) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(
    output_dir: Path,
    summary: pd.DataFrame,
    paired_summary: pd.DataFrame,
    probe_summary: pd.DataFrame,
    elapsed: float,
) -> None:
    strict_far = summary["target_far"].min()
    main = summary[summary["target_far"] == strict_far].sort_values("enrollment_size")
    gains = paired_summary[
        (paired_summary["target_far"] == strict_far)
        & (paired_summary["transition"] == "K1_to_K3")
        & (paired_summary["variation_group"].isin(GROUP_ORDER))
    ].copy()
    gains["variation_group"] = pd.Categorical(
        gains["variation_group"], categories=GROUP_ORDER, ordered=True
    )
    gains = gains.sort_values("variation_group")
    rescue = probe_summary[
        (probe_summary["target_far"] == strict_far)
        & (probe_summary["transition"] == "K1_to_K3")
        & (probe_summary["variation_group"].isin(GROUP_ORDER))
    ].copy()
    rescue["variation_group"] = pd.Categorical(
        rescue["variation_group"], categories=GROUP_ORDER, ordered=True
    )
    rescue = rescue.sort_values("variation_group")
    report = f"""# Phân tích enrollment ghép cặp và lồng nhau

## Giao thức

- Cohort: `cleaned_795`, gồm 243 identity development và 552 identity test.
- Mỗi identity trong mỗi lần lặp dùng một thứ tự ảnh cố định.
- 10 ảnh đầu là enrollment pool; các template K=1/3/5/10 được lồng nhau.
- Mọi K dùng cùng tập probe nằm sau vị trí 10.
- Cùng các cặp impostor được dùng giữa các K trong một lần lặp.
- Threshold của mỗi K chỉ được học từ development, không dùng test để tinh chỉnh.

## Hiệu năng tổng thể tại target FAR={strict_far:g}

{markdown_table(main, ['enrollment_size', 'threshold_mean', 'test_far_mean', 'test_tar_mean', 'test_eer_mean'])}

## Mức giảm FRR ghép cặp khi chuyển từ K=1 sang K=3

{markdown_table(gains, ['variation_group', 'identities', 'mean_frr_reduction', 'ci95_low', 'ci95_high', 'fraction_improved', 'wilcoxon_p_bh'])}

## Probe được cứu khi chuyển từ K=1 sang K=3

{markdown_table(rescue, ['variation_group', 'probes', 'from_rejected_mean', 'rescued_mean', 'rescue_rate_mean', 'worsened_rate_mean', 'net_reduction_rate_mean'])}

## Diễn giải và quyết định

- `mean_frr_reduction > 0` nghĩa là tăng enrollment làm giảm false rejection trên cùng probe.
- Khoảng tin cậy bootstrap được tính theo identity sau khi lấy trung bình qua các lần lặp.
- Wilcoxon một phía kiểm định FRR reduction > 0; p-value được hiệu chỉnh Benjamini–Hochberg trong từng target FAR.
- Rescue rate là tỷ lệ probe bị reject ở K nguồn nhưng được accept ở K đích.
- Kết quả ghép cặp tách ảnh hưởng của enrollment size khỏi ảnh hưởng do thay đổi probe set.
- K=3 là lựa chọn thực dụng: thu được gần như toàn bộ lợi ích, còn mức cải thiện từ K=3 lên K=5 hoặc K=10 rất nhỏ.
- Bước tiếp theo phù hợp là so sánh thêm một hoặc hai mô hình pretrained dưới đúng protocol đã khóa này; chưa cần huấn luyện mô hình mới từ đầu.

Tổng thời gian chạy: {elapsed / 60:.2f} phút.
"""
    (output_dir / "BAO_CAO_PAIRED_ENROLLMENT.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output).resolve()
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(output_dir)
    configure_plots()
    start = time.time()

    embeddings_path = Path(args.embeddings).resolve()
    dataset_dir = Path(args.dataset).resolve()
    cleaned_dir = Path(args.cleaned_results).resolve()
    metrics = pd.read_csv(cleaned_dir / "identity_variation_metrics_cleaned.csv")
    split = pd.read_csv(cleaned_dir / "identity_split_cleaned.csv")
    exclusions = pd.read_csv(cleaned_dir / "excluded_identities.csv")
    excluded_ids = set(exclusions["identity"].astype(str))

    all_identity_data, validation = load_and_validate_embeddings(embeddings_path)
    identity_data = {
        str(identity): item
        for identity, item in all_identity_data.items()
        if str(identity) not in excluded_ids
    }
    del all_identity_data
    if len(identity_data) != 795:
        raise ValueError(f"Ky vong 795 identities, nhan duoc {len(identity_data)}")
    if set(identity_data) != set(metrics["identity"]) or set(identity_data) != set(
        split["identity"]
    ):
        raise ValueError("Identity set khong khop")
    centroids = make_centroids(identity_data)

    (
        runs,
        operating,
        per_identity,
        group_runs,
        paired,
        paired_summary,
        probe_transitions,
        probe_summary,
        repeat_zero_wide,
    ) = evaluate(identity_data, centroids, metrics, split, args, output_dir)

    summary = aggregate_overall(runs, operating)
    group_summary = aggregate_group(group_runs)
    runs.to_csv(output_dir / "paired_verification_runs.csv", index=False)
    operating.to_csv(output_dir / "paired_operating_points.csv", index=False)
    per_identity.to_csv(
        output_dir / "paired_per_identity_performance.csv.gz",
        index=False,
        compression="gzip",
    )
    group_runs.to_csv(output_dir / "paired_group_runs.csv", index=False)
    paired.to_csv(
        output_dir / "paired_identity_frr_gain.csv.gz", index=False, compression="gzip"
    )
    paired_summary.to_csv(output_dir / "paired_frr_gain_summary.csv", index=False)
    probe_transitions.to_csv(output_dir / "probe_transition_runs.csv", index=False)
    probe_summary.to_csv(output_dir / "probe_transition_summary.csv", index=False)
    summary.to_csv(output_dir / "paired_verification_summary.csv", index=False)
    group_summary.to_csv(output_dir / "paired_group_performance.csv", index=False)

    independent = pd.read_csv(cleaned_dir / "verification_summary_by_k.csv")
    comparison = summary.merge(
        independent[
            [
                "enrollment_size",
                "target_far",
                "test_tar_micro_mean",
                "test_far_micro_mean",
            ]
        ],
        on=["enrollment_size", "target_far"],
        how="left",
        validate="one_to_one",
    )
    comparison["paired_minus_independent_tar"] = (
        comparison["test_tar_mean"] - comparison["test_tar_micro_mean"]
    )
    comparison["paired_minus_independent_far"] = (
        comparison["test_far_mean"] - comparison["test_far_micro_mean"]
    )
    comparison.to_csv(output_dir / "protocol_comparison.csv", index=False)

    plot_overall(summary, plots_dir)
    plot_group_frr(group_summary, plots_dir)
    plot_frr_reduction(paired_summary, plots_dir)
    plot_rescue_rates(probe_summary, plots_dir)
    plot_identity_scatter(paired, plots_dir)
    create_probe_contact_sheet(
        repeat_zero_wide[repeat_zero_wide["rescued_k1_to_k3"]],
        dataset_dir,
        plots_dir / "06_rescued_k1_to_k3_contact_sheet.png",
        "Probes rejected at K=1 and accepted at K=3",
        "genuine_score_k1",
    )
    create_probe_contact_sheet(
        repeat_zero_wide[repeat_zero_wide["still_rejected_k10"]],
        dataset_dir,
        plots_dir / "07_still_rejected_k10_contact_sheet.png",
        "Hard probes still rejected at K=10",
        "genuine_score_k10",
    )

    elapsed = time.time() - start
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": "cleaned_795",
        "protocol": "paired nested enrollment with common probes and common impostor pairs",
        "config": vars(args),
        "validation": validation,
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
    write_report(output_dir, summary, paired_summary, probe_summary, elapsed)
    LOGGER.info("Hoan tat sau %.2f phut: %s", elapsed / 60, output_dir)
    LOGGER.info("\n%s", summary.to_string(index=False))
    LOGGER.info("\n%s", paired_summary.to_string(index=False))


if __name__ == "__main__":
    main()
