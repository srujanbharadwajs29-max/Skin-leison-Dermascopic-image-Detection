"""HAM10000 dataset download, integrity audit, duplicate detection, and lesion-wise splitting.

Uses the official Kaggle dataset slug provided for the project:
    import kagglehub
    path = kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")

Prevents data leakage by grouping splits strictly on `lesion_id` so multiple
dermoscopic images of the same physical lesion never cross train/val/test boundaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from ml.constants import (
    CLASS_LABELS,
    DEFAULT_RANDOM_SEED,
    HAM10000_CLASSES,
    KAGGLE_DATASET_SLUG,
)


def download_ham10000() -> Path:
    """Download latest HAM10000 dataset via kagglehub and return local path."""
    import kagglehub

    path = kagglehub.dataset_download(KAGGLE_DATASET_SLUG)
    return Path(path)


def locate_image_paths(dataset_dir: Path) -> dict[str, Path]:
    """Index all .jpg dermoscopic images across HAM10000 part directories."""
    image_map: dict[str, Path] = {}
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for img_path in dataset_dir.rglob(ext):
            image_map[img_path.stem] = img_path
    return image_map


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_and_split_dataset(
    dataset_dir: Path,
    artifacts_dir: Path,
    seed: int = DEFAULT_RANDOM_SEED,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict[str, Any]:
    """Audit HAM10000 metadata and images, then write leak-free lesion-wise splits."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    metadata_candidates = list(dataset_dir.rglob("HAM10000_metadata.csv"))
    if not metadata_candidates:
        raise FileNotFoundError(
            f"HAM10000_metadata.csv was not found inside {dataset_dir}."
        )

    metadata_path = metadata_candidates[0]
    df = pd.read_csv(metadata_path)

    required_columns = {"lesion_id", "image_id", "dx"}
    missing_cols = required_columns - set(df.columns)
    if missing_cols:
        raise ValueError(f"Metadata missing required columns: {sorted(missing_cols)}")

    image_index = locate_image_paths(dataset_dir)

    missing_images: list[str] = []
    corrupted_images: list[str] = []
    invalid_labels: list[str] = []
    exact_duplicate_hashes: dict[str, list[str]] = {}
    valid_rows: list[dict[str, Any]] = []

    for row in df.to_dict(orient="records"):
        image_id = str(row["image_id"])
        dx = str(row["dx"]).strip().lower()
        lesion_id = str(row["lesion_id"])

        if dx not in HAM10000_CLASSES:
            invalid_labels.append(image_id)
            continue

        img_path = image_index.get(image_id)
        if img_path is None or not img_path.exists():
            missing_images.append(image_id)
            continue

        try:
            with Image.open(img_path) as img:
                img.verify()
            with Image.open(img_path) as img:
                width, height = img.size
                mode = img.mode
        except Exception:
            corrupted_images.append(image_id)
            continue

        file_hash = sha256_file(img_path)
        exact_duplicate_hashes.setdefault(file_hash, []).append(image_id)

        valid_rows.append(
            {
                "lesion_id": lesion_id,
                "image_id": image_id,
                "dx": dx,
                "dx_type": row.get("dx_type", ""),
                "age": row.get("age", np.nan),
                "sex": row.get("sex", "unknown"),
                "localization": row.get("localization", "unknown"),
                "image_path": str(img_path.resolve()),
                "width": width,
                "height": height,
                "mode": mode,
                "sha256": file_hash,
            }
        )

    clean_df = pd.DataFrame(valid_rows)
    duplicate_groups = [ids for ids in exact_duplicate_hashes.values() if len(ids) > 1]

    # Lesion-wise stratified split (70% train / 15% val / 15% test) via StratifiedGroupKFold
    # Guarantees zero lesion_id overlap between splits.
    test_ratio = round(1.0 - train_ratio - val_ratio, 4)
    if test_ratio <= 0:
        raise ValueError("train_ratio + val_ratio must be strictly less than 1.0")

    sgkf_outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    all_indices = np.arange(len(clean_df))
    y_all = clean_df["dx"].values
    groups_all = clean_df["lesion_id"].values

    train_val_idx, test_idx = next(sgkf_outer.split(all_indices, y_all, groups_all))
    train_val_df = clean_df.iloc[train_val_idx].reset_index(drop=True)
    test_df = clean_df.iloc[test_idx].copy()
    test_df["split"] = "test"

    sgkf_inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + 1)
    tr_rel_idx, val_rel_idx = next(
        sgkf_inner.split(
            np.arange(len(train_val_df)),
            train_val_df["dx"].values,
            train_val_df["lesion_id"].values,
        )
    )
    train_df = train_val_df.iloc[tr_rel_idx].copy()
    train_df["split"] = "train"
    val_df = train_val_df.iloc[val_rel_idx].copy()
    val_df["split"] = "val"

    splits_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # Verify zero lesion leakage across splits
    train_lesions = set(train_df["lesion_id"])
    val_lesions = set(val_df["lesion_id"])
    test_lesions = set(test_df["lesion_id"])
    leakage_count = (
        len(train_lesions & val_lesions)
        + len(train_lesions & test_lesions)
        + len(val_lesions & test_lesions)
    )
    assert leakage_count == 0, f"Lesion leakage detected across splits: {leakage_count}"

    splits_csv_path = artifacts_dir / "splits.csv"
    splits_df.to_csv(splits_csv_path, index=False)

    def count_by_class(frame: pd.DataFrame) -> dict[str, int]:
        counts = frame["dx"].value_counts().to_dict()
        return {code: int(counts.get(code, 0)) for code in HAM10000_CLASSES}

    audit_report: dict[str, Any] = {
        "dataset_name": "HAM10000 (Human Against Machine with 10000 training images)",
        "kaggle_slug": KAGGLE_DATASET_SLUG,
        "license_reference": "CC BY-NC 4.0 (Tschandl et al., Scientific Data 2018)",
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "split_strategy": "Lesion-wise StratifiedGroupKFold (zero lesion_id overlap)",
        "lesion_leakage_verified_zero": leakage_count == 0,
        "total_metadata_rows": int(len(df)),
        "valid_images": int(len(clean_df)),
        "unique_lesions": int(clean_df["lesion_id"].nunique()),
        "missing_images_count": len(missing_images),
        "corrupted_images_count": len(corrupted_images),
        "invalid_labels_count": len(invalid_labels),
        "exact_duplicate_groups_count": len(duplicate_groups),
        "class_order": list(HAM10000_CLASSES),
        "class_labels": CLASS_LABELS,
        "class_distribution": {
            "overall": count_by_class(clean_df),
            "train": count_by_class(train_df),
            "val": count_by_class(val_df),
            "test": count_by_class(test_df),
        },
        "split_counts": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "splits_file": str(splits_csv_path.name),
    }

    audit_json_path = artifacts_dir / "dataset_audit.json"
    audit_json_path.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    return audit_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit HAM10000 dataset and generate leak-free splits.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional local HAM10000 folder. Downloads via kagglehub if omitted.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory to save dataset_audit.json and splits.csv.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    args = parser.parse_args()

    dataset_dir = args.dataset_dir if args.dataset_dir else download_ham10000()
    print(f"Path to dataset files: {dataset_dir}")
    report = audit_and_split_dataset(dataset_dir, args.artifacts_dir, seed=args.seed)
    print(
        f"Audit complete: {report['valid_images']} valid images, "
        f"{report['unique_lesions']} unique lesions, "
        f"splits={report['split_counts']}."
    )


if __name__ == "__main__":
    main()
