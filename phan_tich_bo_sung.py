"""Phan tich bo sung: template robustness va sensitivity voi label noise.

Script nay su dung split co dinh cua pipeline chinh va tao hai phan:
1. Tren raw cohort: so sanh mean, medoid, trimmed_mean.
2. So sanh raw voi heuristic_filtered cohort bang mean template.

Heuristic-filtered chi la sensitivity analysis, KHONG phai ground-truth clean.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phan_tich_bien_thien_noi_ca_nhan import (
    auc_eer,
    build_protocol_data,
    create_variation_contact_sheet,
    genuine_scores,
    load_and_validate_embeddings,
    sample_impostor_scores,
    stable_seed,
    threshold_for_far,
)


LOGGER = logging.getLogger("supplementary_analysis")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", default="casia_webface_arcface_embeddings.pkl")
    parser.add_argument("--dataset", default=str(Path("archive") / "webface_112x112"))
    parser.add_argument(
        "--main-results", default="ket_qua_bien_thien_noi_ca_nhan"
    )
    parser.add_argument("--output", default="ket_qua_phan_tich_bo_sung")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--dev-impostor-pairs", type=int, default=200_000)
    parser.add_argument("--test-impostor-pairs", type=int, default=500_000)
    parser.add_argument("--pair-chunk-size", type=int, default=25_000)
    parser.add_argument("--target-fars", type=float, nargs="+", default=[0.01, 0.001])
    return parser.parse_args()


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    LOGGER.setLevel(logging.INFO)
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(output_dir / "pipeline.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    LOGGER.handlers.clear()
    LOGGER.addHandler(stream)
    LOGGER.addHandler(file_handler)


def build_curation_manifest(
    metrics: pd.DataFrame, output_dir: Path
) -> tuple[pd.DataFrame, set[str]]:
    flagged = metrics[metrics["suspected_label_noise"]].copy()
    flagged["automatic_reason"] = np.where(
        flagged["centroid_similarity_q05"] < 0.10,
        "centroid_q05_below_0.10",
        "at_least_10pct_genuine_pairs_below_0.10",
    )
    flagged["suggested_priority"] = pd.cut(
        flagged["variation_score"],
        bins=[-np.inf, 0.35, 0.40, np.inf],
        labels=["medium", "high", "critical"],
    ).astype(str)
    flagged["manual_decision"] = ""
    flagged["manual_notes"] = ""
    columns = [
        "identity",
        "n_images",
        "variation_score",
        "centroid_similarity_q05",
        "genuine_similarity_below_0_1_fraction",
        "most_atypical_image",
        "most_representative_image",
        "automatic_reason",
        "suggested_priority",
        "manual_decision",
        "manual_notes",
    ]
    manifest = flagged[columns].sort_values(
        ["variation_score", "identity"], ascending=[False, True]
    )
    manifest.to_csv(output_dir / "curation_manifest.csv", index=False)
    return manifest, set(manifest["identity"])


def create_review_contact_sheets(
    manifest: pd.DataFrame,
    metrics: pd.DataFrame,
    image_scores: pd.DataFrame,
    dataset_dir: Path,
    output_dir: Path,
    identities_per_page: int = 12,
) -> None:
    pages_dir = output_dir / "review_contact_sheets"
    pages_dir.mkdir(parents=True, exist_ok=True)
    existing_pages = list(pages_dir.glob("review_page_*_of_*.png"))
    if existing_pages:
        LOGGER.info("Da co %d review contact sheets; bo qua tao lai.", len(existing_pages))
        return
    ordered_ids = manifest["identity"].tolist()
    metrics_indexed = metrics.set_index("identity", drop=False)
    total_pages = math.ceil(len(ordered_ids) / identities_per_page)
    for page_index, start in enumerate(
        range(0, len(ordered_ids), identities_per_page), start=1
    ):
        chunk_ids = ordered_ids[start : start + identities_per_page]
        chunk_metrics = metrics_indexed.loc[chunk_ids].reset_index(drop=True)
        create_variation_contact_sheet(
            chunk_metrics,
            image_scores,
            dataset_dir,
            pages_dir / f"review_page_{page_index:02d}_of_{total_pages:02d}.png",
            len(chunk_ids),
            5,
        )


def run_one_configuration(
    identity_data: dict,
    centroids: dict[str, np.ndarray],
    dev_ids: list[str],
    test_ids: list[str],
    cohort: str,
    strategy: str,
    enrollment_size: int,
    repeat: int,
    args: argparse.Namespace,
) -> list[dict]:
    # Khong dua strategy vao seed: ba strategy phai nhan dung cung enrollment,
    # probe va impostor pair de tao paired comparison cong bang. Raw cohort dung
    # seed 700 giong pipeline chinh de baseline co the tai lap chinh xac.
    seed = stable_seed(
        args.seed,
        repeat,
        enrollment_size,
        700 if cohort == "raw" else 701,
    )
    dev = build_protocol_data(
        identity_data,
        centroids,
        dev_ids,
        enrollment_size,
        seed,
        template_strategy=strategy,
    )
    dev_genuine = genuine_scores(dev)
    dev_impostor, _ = sample_impostor_scores(
        dev,
        args.dev_impostor_pairs,
        np.random.default_rng(stable_seed(seed, 1)),
        args.pair_chunk_size,
    )
    thresholds = {
        far: threshold_for_far(dev_impostor, far) for far in args.target_fars
    }
    dev_global = auc_eer(dev_genuine, dev_impostor)
    del dev
    gc.collect()

    test = build_protocol_data(
        identity_data,
        centroids,
        test_ids,
        enrollment_size,
        seed,
        template_strategy=strategy,
    )
    test_genuine = genuine_scores(test)
    test_impostor, _ = sample_impostor_scores(
        test,
        args.test_impostor_pairs,
        np.random.default_rng(stable_seed(seed, 2)),
        args.pair_chunk_size,
    )
    test_global = auc_eer(test_genuine, test_impostor)
    rows: list[dict] = []
    for far, threshold in thresholds.items():
        rows.append(
            {
                "cohort": cohort,
                "template_strategy": strategy,
                "repeat": repeat,
                "enrollment_size": enrollment_size,
                "target_far": far,
                "development_identities": len(dev_ids),
                "test_identities": len(test_ids),
                "threshold": threshold,
                "development_far": float(np.mean(dev_impostor >= threshold)),
                "development_tar": float(np.mean(dev_genuine >= threshold)),
                "test_far": float(np.mean(test_impostor >= threshold)),
                "test_tar": float(np.mean(test_genuine >= threshold)),
                "test_frr": float(np.mean(test_genuine < threshold)),
                "development_auc": dev_global["auc"],
                "development_eer": dev_global["eer"],
                "test_auc": test_global["auc"],
                "test_eer": test_global["eer"],
                "test_genuine_mean": float(test_genuine.mean()),
                "test_impostor_mean": float(test_impostor.mean()),
            }
        )
    del test, test_genuine, test_impostor, dev_genuine, dev_impostor
    gc.collect()
    return rows


def aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    return (
        runs.groupby(
            ["cohort", "template_strategy", "enrollment_size", "target_far"],
            as_index=False,
        )
        .agg(
            development_identities=("development_identities", "first"),
            test_identities=("test_identities", "first"),
            threshold_mean=("threshold", "mean"),
            threshold_std=("threshold", "std"),
            test_far_mean=("test_far", "mean"),
            test_far_std=("test_far", "std"),
            test_tar_mean=("test_tar", "mean"),
            test_tar_std=("test_tar", "std"),
            test_eer_mean=("test_eer", "mean"),
            test_eer_std=("test_eer", "std"),
            test_auc_mean=("test_auc", "mean"),
            test_genuine_mean=("test_genuine_mean", "mean"),
        )
        .sort_values(
            ["cohort", "target_far", "enrollment_size", "template_strategy"],
            ignore_index=True,
        )
    )


def plot_template_strategies(summary: pd.DataFrame, output_dir: Path) -> None:
    raw = summary[summary["cohort"] == "raw"]
    fars = sorted(raw["target_far"].unique())
    fig, axes = plt.subplots(1, len(fars), figsize=(7 * len(fars), 5), squeeze=False)
    for ax, far in zip(axes.flat, fars):
        subset = raw[raw["target_far"] == far]
        for strategy, group in subset.groupby("template_strategy"):
            group = group.sort_values("enrollment_size")
            ax.errorbar(
                group["enrollment_size"],
                group["test_tar_mean"],
                yerr=group["test_tar_std"].fillna(0),
                marker="o",
                capsize=4,
                label=strategy,
            )
        ax.set_title(f"Raw cohort, target FAR={far:g}")
        ax.set_xlabel("Enrollment size K")
        ax.set_ylabel("Test TAR")
        ax.set_ylim(0.85, 1.0)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "01_template_strategy_comparison.png", dpi=180)
    plt.close(fig)


def plot_filter_sensitivity(summary: pd.DataFrame, output_dir: Path) -> None:
    mean_only = summary[summary["template_strategy"] == "mean"]
    fars = sorted(mean_only["target_far"].unique())
    fig, axes = plt.subplots(1, len(fars), figsize=(7 * len(fars), 5), squeeze=False)
    for ax, far in zip(axes.flat, fars):
        subset = mean_only[mean_only["target_far"] == far]
        for cohort, group in subset.groupby("cohort"):
            group = group.sort_values("enrollment_size")
            ax.errorbar(
                group["enrollment_size"],
                group["test_tar_mean"],
                yerr=group["test_tar_std"].fillna(0),
                marker="o",
                capsize=4,
                label=cohort,
            )
        ax.set_title(f"Mean template, target FAR={far:g}")
        ax.set_xlabel("Enrollment size K")
        ax.set_ylabel("Test TAR")
        ax.set_ylim(0.85, 1.0)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "02_raw_vs_heuristic_filtered.png", dpi=180)
    plt.close(fig)


def markdown_table(frame: pd.DataFrame) -> str:
    columns = [
        "cohort",
        "template_strategy",
        "enrollment_size",
        "target_far",
        "test_far_mean",
        "test_tar_mean",
        "test_eer_mean",
    ]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame[columns].iterrows():
        values = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.6f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(
    summary: pd.DataFrame,
    manifest: pd.DataFrame,
    output_dir: Path,
    elapsed: float,
) -> None:
    report = f"""# Phan tich bo sung: robust template va label-noise sensitivity

## Canh bao phuong phap

`heuristic_filtered` loai cac identity bi embedding heuristic gan co. Day la sensitivity
analysis, khong phai ground-truth clean. Khong duoc dung muc tang hieu nang cua cohort nay
lam ket luan chinh neu chua duyet thu cong `curation_manifest.csv`.

## Quy mo audit

- Identity can duyet thu cong: {len(manifest)}
- Critical priority: {(manifest['suggested_priority'] == 'critical').sum()}
- High priority: {(manifest['suggested_priority'] == 'high').sum()}

## Ket qua

{markdown_table(summary)}

## Dien giai

- `mean`: trung binh tat ca embedding enrollment.
- `medoid`: chon mot enrollment embedding trung tam nhat.
- `trimmed_mean`: bo 20% enrollment embedding xa mean nhat roi tinh lai template.
- Threshold luon duoc chon tren development cua chinh cohort/strategy va ap dung sang test.

Tong thoi gian: {elapsed / 60:.2f} phut.
"""
    (output_dir / "BAO_CAO_BO_SUNG.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output).resolve()
    setup_logging(output_dir)
    start = time.time()

    main_results = Path(args.main_results).resolve()
    metrics = pd.read_csv(main_results / "identity_variation_metrics.csv")
    split = pd.read_csv(main_results / "identity_split.csv")
    identity_data, validation = load_and_validate_embeddings(Path(args.embeddings).resolve())
    centroids = {
        identity: (
            np.asarray(item["embeddings"], dtype=np.float32).mean(axis=0)
            / max(
                float(
                    np.linalg.norm(
                        np.asarray(item["embeddings"], dtype=np.float32).mean(axis=0)
                    )
                ),
                1e-12,
            )
        ).astype(np.float32)
        for identity, item in identity_data.items()
    }
    manifest, flagged_ids = build_curation_manifest(metrics, output_dir)
    image_scores = pd.read_csv(main_results / "image_variation_scores.csv.gz")
    create_review_contact_sheets(
        manifest,
        metrics,
        image_scores,
        Path(args.dataset).resolve(),
        output_dir,
    )
    del image_scores
    gc.collect()

    raw_dev = sorted(split.loc[split["split"] == "development", "identity"].tolist())
    raw_test = sorted(split.loc[split["split"] == "test", "identity"].tolist())
    filtered_dev = [identity for identity in raw_dev if identity not in flagged_ids]
    filtered_test = [identity for identity in raw_test if identity not in flagged_ids]
    cohorts = {
        "raw": (raw_dev, raw_test),
        "heuristic_filtered": (filtered_dev, filtered_test),
    }
    plans = []
    for k in [1, 3, 5, 10]:
        plans.append(("raw", "mean", k))
        if k > 1:
            plans.extend([("raw", "medoid", k), ("raw", "trimmed_mean", k)])
        plans.append(("heuristic_filtered", "mean", k))

    rows: list[dict] = []
    total = len(plans) * args.repeats
    job = 0
    for repeat in range(args.repeats):
        for cohort, strategy, k in plans:
            job += 1
            LOGGER.info(
                "%d/%d | cohort=%s | strategy=%s | K=%d | repeat=%d",
                job,
                total,
                cohort,
                strategy,
                k,
                repeat,
            )
            dev_ids, test_ids = cohorts[cohort]
            rows.extend(
                run_one_configuration(
                    identity_data,
                    centroids,
                    dev_ids,
                    test_ids,
                    cohort,
                    strategy,
                    k,
                    repeat,
                    args,
                )
            )

    runs = pd.DataFrame(rows)
    summary = aggregate(runs)
    runs.to_csv(output_dir / "supplementary_runs.csv", index=False)
    summary.to_csv(output_dir / "supplementary_summary.csv", index=False)
    plot_template_strategies(summary, output_dir)
    plot_filter_sensitivity(summary, output_dir)

    metadata = {
        "warning": "heuristic_filtered is sensitivity analysis, not ground-truth clean",
        "validation": validation,
        "raw_development_identities": len(raw_dev),
        "raw_test_identities": len(raw_test),
        "filtered_development_identities": len(filtered_dev),
        "filtered_test_identities": len(filtered_test),
        "flagged_identities": len(flagged_ids),
        "config": vars(args),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    elapsed = time.time() - start
    write_report(summary, manifest, output_dir, elapsed)
    LOGGER.info("Hoan tat sau %.2f phut", elapsed / 60)
    LOGGER.info("\n%s", summary.to_string(index=False))


if __name__ == "__main__":
    main()
