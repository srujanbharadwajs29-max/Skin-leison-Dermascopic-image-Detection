"""Reproducible HAM10000 CNN training, validation calibration, and checkpoint export.

Features:
- Deterministic random seeding.
- Strict separation: training-only augmentation, unaugmented validation/test sets.
- Inverse-frequency class-weighted cross-entropy (or optional focal loss) for class imbalance.
- Saves best model checkpoint (`artifacts/model_best.pt`), training history (`artifacts/training_history.json`),
  and fits post-hoc Temperature Scaling strictly on validation logits (`artifacts/calibration.json`).
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

from ml.calibrate import fit_temperature_scaling, save_calibration_artifact
from ml.constants import CLASS_TO_INDEX, DEFAULT_RANDOM_SEED, HAM10000_CLASSES, IMAGE_SIZE
from ml.model import SUPPORTED_BACKBONES, build_model
from ml.preprocessing import get_eval_transforms, get_train_transforms


class HAM10000SplitDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform: Any) -> None:
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.frame.iloc[idx]
        with Image.open(row["image_path"]) as img:
            tensor = self.transform(img.convert("RGB"))
        label = CLASS_TO_INDEX[str(row["dx"])]
        return tensor, label


class FocalLoss(nn.Module):
    def __init__(self, weight: torch.Tensor | None = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(train_df: pd.DataFrame) -> torch.Tensor:
    counts = train_df["dx"].value_counts().to_dict()
    total = float(len(train_df))
    num_classes = len(HAM10000_CLASSES)
    weights = [
        total / (num_classes * max(float(counts.get(code, 1)), 1.0))
        for code in HAM10000_CLASSES
    ]
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def collect_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for images, targets in loader:
        images = images.to(device)
        logits = model(images)
        all_logits.append(logits.cpu().numpy())
        all_labels.append(targets.numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def train_pipeline(
    splits_csv: Path,
    artifacts_dir: Path,
    backbone: str = "efficientnet_b0",
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
    loss_type: str = "weighted_ce",
    seed: int = DEFAULT_RANDOM_SEED,
) -> None:
    seed_everything(seed)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(splits_csv)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    train_loader = DataLoader(
        HAM10000SplitDataset(train_df, get_train_transforms(IMAGE_SIZE)),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        HAM10000SplitDataset(val_df, get_eval_transforms(IMAGE_SIZE)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(backbone_name=backbone, pretrained=True).to(device)

    class_weights = compute_class_weights(train_df).to(device)
    if loss_type == "focal":
        criterion: nn.Module = FocalLoss(weight=class_weights, gamma=2.0)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model_version = f"{backbone}-ham10000-v1"
    best_val_macro_f1 = -1.0
    history: list[dict[str, Any]] = []
    best_checkpoint_path = artifacts_dir / "model_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += int(images.size(0))

        scheduler.step()
        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        val_logits, val_labels = collect_logits(model, val_loader, device)
        val_loss = float(
            criterion(
                torch.tensor(val_logits, dtype=torch.float32, device=device),
                torch.tensor(val_labels, dtype=torch.long, device=device),
            ).item()
        )
        val_preds = np.argmax(val_logits, axis=1)
        val_acc = float(np.mean(val_preds == val_labels))
        val_macro_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "train_accuracy": round(train_acc, 6),
                "val_loss": round(val_loss, 6),
                "val_accuracy": round(val_acc, 6),
                "val_macro_f1": round(val_macro_f1, 6),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} acc={train_acc:.4f} "
            f"| val_loss={val_loss:.4f} acc={val_acc:.4f} macro_f1={val_macro_f1:.4f}"
        )

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            torch.save(
                {
                    "backbone_name": backbone,
                    "model_version": model_version,
                    "class_order": list(HAM10000_CLASSES),
                    "image_size": IMAGE_SIZE,
                    "seed": seed,
                    "loss_type": loss_type,
                    "best_val_macro_f1": best_val_macro_f1,
                    "trained_at": datetime.now(timezone.utc).isoformat(),
                    "state_dict": model.state_dict(),
                },
                best_checkpoint_path,
            )

    history_payload = {
        "model_version": model_version,
        "backbone_name": backbone,
        "loss_type": loss_type,
        "random_seed": seed,
        "epochs_completed": epochs,
        "best_val_macro_f1": round(best_val_macro_f1, 6),
        "epochs": history,
    }
    (artifacts_dir / "training_history.json").write_text(
        json.dumps(history_payload, indent=2),
        encoding="utf-8",
    )

    # Load best checkpoint and fit Temperature Scaling strictly on validation set
    checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    val_logits, val_labels = collect_logits(model, val_loader, device)
    cal_artifact = fit_temperature_scaling(val_logits, val_labels, model_version=model_version)
    save_calibration_artifact(cal_artifact, artifacts_dir / "calibration.json")
    print(
        f"Temperature Scaling fitted on validation split: T={cal_artifact.temperature:.4f} "
        f"(Val ECE {cal_artifact.ece_val_before:.4f} -> {cal_artifact.ece_val_after:.4f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HAM10000 classifier and fit calibration.")
    parser.add_argument("--splits-csv", type=Path, default=Path("artifacts/splits.csv"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--backbone", choices=SUPPORTED_BACKBONES, default="efficientnet_b0")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--loss", choices=("weighted_ce", "focal"), default="weighted_ce")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    args = parser.parse_args()

    train_pipeline(
        splits_csv=args.splits_csv,
        artifacts_dir=args.artifacts_dir,
        backbone=args.backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        loss_type=args.loss,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
