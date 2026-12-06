
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from ml.calibrate import fit_temperature_scaling, save_calibration_artifact
from ml.constants import (
    CLASS_TO_INDEX,
    DEFAULT_RANDOM_SEED,
    HAM10000_CLASSES,
    IMAGE_SIZE,
)
from ml.model import build_model
from ml.preprocessing import get_train_transforms, get_eval_transforms
from ml.train import HAM10000SplitDataset, collect_logits


def main():
    torch.manual_seed(DEFAULT_RANDOM_SEED)
    np.random.seed(DEFAULT_RANDOM_SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    source_dir = Path("artifacts/mobilenet_v3_large")
    output_dir = Path("artifacts/mobilenet_v3_finetuned")
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = source_dir / "model_best.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model = build_model(
        backbone_name="mobilenet_v3_large",
        num_classes=len(HAM10000_CLASSES),
        pretrained=False,
    ).to(device)

    model.load_state_dict(checkpoint["state_dict"])

    print("Loaded existing MobileNetV3-Large checkpoint.")

    df = pd.read_csv("artifacts/splits.csv")

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    train_loader = DataLoader(
        HAM10000SplitDataset(
            train_df,
            get_train_transforms(IMAGE_SIZE),
        ),
        batch_size=16,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        HAM10000SplitDataset(
            val_df,
            get_eval_transforms(IMAGE_SIZE),
        ),
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )

    # Mild inverse-frequency weighting.
    counts = train_df["dx"].value_counts().to_dict()

    class_weights = torch.tensor(
        [
            (len(train_df) / max(counts.get(code, 1), 1)) ** 0.5
            for code in HAM10000_CLASSES
        ],
        dtype=torch.float32,
    )

    class_weights = class_weights / class_weights.mean()
    class_weights = class_weights.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Lower learning rate for feature extractor.
    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.model.features.parameters(),
                "lr": 1e-5,
            },
            {
                "params": model.model.classifier.parameters(),
                "lr": 5e-5,
            },
        ],
        weight_decay=1e-4,
    )

    epochs = 8

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
    )

    best_val_f1 = -1.0
    history = []

    best_path = output_dir / "model_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()

        total_loss = 0.0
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

            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(1) == targets).sum().item()
            total += images.size(0)

        scheduler.step()

        train_loss = total_loss / total
        train_accuracy = correct / total

        val_logits, val_labels = collect_logits(
            model,
            val_loader,
            device,
        )

        val_predictions = np.argmax(val_logits, axis=1)

        val_accuracy = accuracy_score(
            val_labels,
            val_predictions,
        )

        val_f1 = f1_score(
            val_labels,
            val_predictions,
            labels=list(range(len(HAM10000_CLASSES))),
            average="macro",
            zero_division=0,
        )

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy * 100:.2f}% | "
            f"Val Acc: {val_accuracy * 100:.2f}% | "
            f"Val Macro F1: {val_f1 * 100:.2f}%"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_f1,
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1

            torch.save(
                {
                    "backbone_name": "mobilenet_v3_large",
                    "model_version": "mobilenet_v3_finetuned",
                    "class_order": list(HAM10000_CLASSES),
                    "image_size": IMAGE_SIZE,
                    "seed": DEFAULT_RANDOM_SEED,
                    "best_val_macro_f1": best_val_f1,
                    "trained_at": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "state_dict": model.state_dict(),
                },
                best_path,
            )

            print("  Best checkpoint saved.")

    # Restore best validation checkpoint.
    best_checkpoint = torch.load(
        best_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(best_checkpoint["state_dict"])

    val_logits, val_labels = collect_logits(
        model,
        val_loader,
        device,
    )

    calibration = fit_temperature_scaling(
        val_logits,
        val_labels,
        model_version="mobilenet_v3_finetuned",
    )

    save_calibration_artifact(
        calibration,
        output_dir / "calibration.json",
    )

    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )

    print("\nFine-tuning completed.")
    print(f"Best validation Macro F1: {best_val_f1 * 100:.2f}%")
    print(f"Calibration temperature: {calibration.temperature:.4f}")
    print(f"Saved model: {best_path}")


if __name__ == "__main__":
    main()
