"""Tao hang doi duyet nhiem nhan o cap anh.

Clustering chi dung de xep anh vao hang doi review. Script khong xoa anh va
khong tu gan anh la sai nhan. Quyết định cuối cùng nằm ở manual_decision.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.cluster import DBSCAN


CONFIRMED_MIXED = {
    "id_684": "User visually confirmed that the folder contains images of other people.",
    "id_9401": "User visually confirmed that the folder contains images of other people.",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", default="casia_webface_arcface_embeddings.pkl")
    parser.add_argument("--dataset", default=str(Path("archive") / "webface_112x112"))
    parser.add_argument(
        "--identity-manifest",
        default=str(Path("ket_qua_phan_tich_bo_sung") / "curation_manifest.csv"),
    )
    parser.add_argument(
        "--image-scores",
        default=str(
            Path("ket_qua_bien_thien_noi_ca_nhan")
            / "image_variation_scores.csv.gz"
        ),
    )
    parser.add_argument(
        "--output", default=str(Path("ket_qua_phan_tich_bo_sung") / "image_curation")
    )
    parser.add_argument("--cluster-similarity", type=float, default=0.25)
    parser.add_argument("--core-similarity", type=float, default=0.15)
    parser.add_argument("--min-samples", type=int, default=3)
    return parser.parse_args()


def load_image(path: Path, size: int = 112) -> Image.Image:
    try:
        with Image.open(path) as image:
            return ImageOps.fit(image.convert("RGB"), (size, size)).copy()
    except Exception:
        return Image.new("RGB", (size, size), (225, 225, 225))


def priority_from_score(score: float, non_dominant_cluster_size: int) -> str:
    if score < 0.0:
        return "critical"
    if score < 0.10 or non_dominant_cluster_size >= 3:
        return "high"
    return "medium"


def create_contact_sheet(
    identity: str,
    identity_embeddings: np.ndarray,
    names: list[str],
    core_scores: np.ndarray,
    candidate_indices: np.ndarray,
    priorities: dict[int, str],
    dataset_dir: Path,
    output_path: Path,
) -> None:
    representative = int(np.argmax(core_scores))
    display_indices = [representative, *candidate_indices.tolist()]
    columns = 6
    rows = math.ceil(len(display_indices) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(12, 2.25 * rows), squeeze=False)
    for position, (ax, image_index) in enumerate(zip(axes.flat, display_indices)):
        image_name = names[image_index]
        ax.imshow(load_image(dataset_dir / identity / image_name))
        if position == 0:
            label = "reference"
        else:
            label = priorities[image_index]
        ax.set_title(
            f"{image_name}\n{label} | core cos={core_scores[image_index]:.3f}",
            fontsize=7,
        )
        ax.axis("off")
    for ax in axes.flat[len(display_indices) :]:
        ax.axis("off")
    fig.suptitle(
        f"{identity}: reference from dominant cluster and candidate images",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    embeddings_path = Path(args.embeddings).resolve()
    dataset_dir = Path(args.dataset).resolve()
    identity_manifest_path = Path(args.identity_manifest).resolve()
    output_dir = Path(args.output).resolve()
    sheets_dir = output_dir / "contact_sheets"
    output_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    with embeddings_path.open("rb") as handle:
        identity_data = pickle.load(handle)
    identity_manifest = pd.read_csv(identity_manifest_path, keep_default_na=False)
    image_scores = pd.read_csv(args.image_scores, compression="gzip")
    centroid_score_map = image_scores.set_index(["identity", "image_name"])[
        "centroid_similarity"
    ].to_dict()

    # Preserve any prior manual work. Only populate the two identities explicitly
    # confirmed by the user when their decision is still blank/pending.
    for identity, note in CONFIRMED_MIXED.items():
        mask = identity_manifest["identity"] == identity
        current = identity_manifest.loc[mask, "manual_decision"].astype(str).str.strip()
        if len(current) and current.iloc[0] in {"", "pending"}:
            identity_manifest.loc[mask, "manual_decision"] = "clean_images"
            identity_manifest.loc[mask, "manual_notes"] = note
    if "confirmation_source" not in identity_manifest.columns:
        identity_manifest["confirmation_source"] = ""
    identity_manifest.loc[
        identity_manifest["identity"].isin(CONFIRMED_MIXED), "confirmation_source"
    ] = "user_visual_check"
    identity_manifest["manual_decision"] = identity_manifest[
        "manual_decision"
    ].replace("", "pending")
    identity_manifest.to_csv(identity_manifest_path, index=False)

    candidate_rows: list[dict] = []
    summary_rows: list[dict] = []
    flagged_ids = identity_manifest["identity"].tolist()

    for number, identity in enumerate(flagged_ids, start=1):
        item = identity_data[identity]
        names = list(item["image_names"])
        embeddings = np.asarray(item["embeddings"], dtype=np.float32)
        clustering = DBSCAN(
            eps=1.0 - args.cluster_similarity,
            min_samples=args.min_samples,
            metric="cosine",
            n_jobs=1,
        ).fit_predict(embeddings)
        valid_labels = clustering[clustering >= 0]
        if len(valid_labels) == 0:
            dominant_label = -999
            dominant_mask = np.ones(len(embeddings), dtype=bool)
        else:
            labels, counts = np.unique(valid_labels, return_counts=True)
            dominant_label = int(labels[int(np.argmax(counts))])
            dominant_mask = clustering == dominant_label

        core = embeddings[dominant_mask].mean(axis=0)
        core /= np.linalg.norm(core) + 1e-12
        core_scores = embeddings @ core
        candidates = (clustering != dominant_label) | (
            core_scores < args.core_similarity
        )
        candidate_indices = np.flatnonzero(candidates)
        label_sizes = dict(zip(*np.unique(clustering, return_counts=True)))
        priorities: dict[int, str] = {}

        for image_index in candidate_indices:
            label = int(clustering[image_index])
            alternative_size = int(label_sizes.get(label, 0)) if label >= 0 else 0
            priority = priority_from_score(
                float(core_scores[image_index]), alternative_size
            )
            priorities[int(image_index)] = priority
            if label == -1:
                reason = "dbscan_noise"
            elif label != dominant_label:
                reason = "non_dominant_cluster"
            else:
                reason = "low_similarity_to_dominant_core"
            image_name = names[int(image_index)]
            candidate_rows.append(
                {
                    "identity": identity,
                    "image_name": image_name,
                    "relative_image_path": str(
                        Path("archive") / "webface_112x112" / identity / image_name
                    ),
                    "core_similarity": float(core_scores[image_index]),
                    "original_centroid_similarity": float(
                        centroid_score_map.get((identity, image_name), np.nan)
                    ),
                    "cluster_label": label,
                    "dominant_cluster_label": dominant_label,
                    "cluster_size": alternative_size,
                    "candidate_reason": reason,
                    "review_priority": priority,
                    "identity_confirmed_mixed": identity in CONFIRMED_MIXED,
                    "suggested_action": "review",
                    "manual_decision": "pending",
                    "manual_notes": "",
                }
            )

        contact_sheet = sheets_dir / f"{identity}_candidates.png"
        create_contact_sheet(
            identity,
            embeddings,
            names,
            core_scores,
            candidate_indices,
            priorities,
            dataset_dir,
            contact_sheet,
        )
        summary_rows.append(
            {
                "identity": identity,
                "n_images": len(names),
                "dominant_cluster_images": int(dominant_mask.sum()),
                "candidate_images": int(candidates.sum()),
                "candidate_fraction": float(candidates.mean()),
                "critical_candidates": sum(
                    value == "critical" for value in priorities.values()
                ),
                "high_candidates": sum(value == "high" for value in priorities.values()),
                "medium_candidates": sum(
                    value == "medium" for value in priorities.values()
                ),
                "identity_confirmed_mixed": identity in CONFIRMED_MIXED,
                "contact_sheet": str(
                    Path("contact_sheets") / contact_sheet.name
                ),
            }
        )
        if number % 20 == 0 or number == len(flagged_ids):
            print(f"Processed {number}/{len(flagged_ids)} identities")

    candidates_df = pd.DataFrame(candidate_rows).sort_values(
        ["review_priority", "core_similarity"],
        key=lambda column: (
            column.map({"critical": 0, "high": 1, "medium": 2})
            if column.name == "review_priority"
            else column
        ),
        ignore_index=True,
    )
    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["identity_confirmed_mixed", "candidate_fraction"],
        ascending=[False, False],
        ignore_index=True,
    )
    candidates_df.to_csv(output_dir / "image_curation_manifest.csv", index=False)
    summary_df.to_csv(output_dir / "identity_image_curation_summary.csv", index=False)

    protocol = {
        "purpose": "Candidate generation for manual review; no automatic deletion",
        "cluster_method": "DBSCAN with cosine distance",
        "cluster_similarity_threshold": args.cluster_similarity,
        "core_similarity_threshold": args.core_similarity,
        "min_samples": args.min_samples,
        "flagged_identities": len(flagged_ids),
        "candidate_images": len(candidates_df),
        "confirmed_mixed_identities": sorted(CONFIRMED_MIXED),
        "decision_values_identity": [
            "pending",
            "keep",
            "clean_images",
            "exclude_identity",
            "needs_review",
        ],
        "decision_values_image": ["pending", "keep", "remove", "needs_review"],
    }
    (output_dir / "curation_protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    workbook_data = {
        "protocol": protocol,
        "identity_review": identity_manifest.to_dict(orient="records"),
        "image_review": candidates_df.to_dict(orient="records"),
        "identity_summary": summary_df.to_dict(orient="records"),
    }
    (output_dir / "workbook_data.json").write_text(
        json.dumps(workbook_data, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"Created {len(candidates_df)} candidate images across "
        f"{len(flagged_ids)} identities in {output_dir}"
    )


if __name__ == "__main__":
    main()
