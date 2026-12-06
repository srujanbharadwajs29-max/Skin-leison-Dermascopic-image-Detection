from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import f1_score

from ml.constants import HAM10000_CLASSES, IMAGE_SIZE
from ml.model import build_model
from ml.preprocessing import get_train_transforms, get_eval_transforms
from ml.train import HAM10000SplitDataset, collect_logits
from ml.calibrate import fit_temperature_scaling, save_calibration_artifact


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    output_dir = Path("artifacts/mobilenet_v2_balanced")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv("artifacts/splits.csv")
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    counts = train_df["dx"].value_counts()
    sample_weights = train_df["dx"].map(
        lambda label: 1.0 / counts[label]
    ).to_numpy()

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(train_df),
        replacement=True,
    )

    train_loader = DataLoader(
        HAM10000SplitDataset(train_df, get_train_transforms(IMAGE_SIZE)),
        batch_size=16,
        sampler=sampler,
        num_workers=0,
    )

    val_loader = DataLoader(
        HAM10000SplitDataset(val_df, get_eval_transforms(IMAGE_SIZE)),
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )

    model = build_model(
        backbone_name="mobilenet_v2",
        pretrained=False,
    ).to(device)

    checkpoint_path = Path("artifacts/mobilenet_v2/model_best.pt")
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    print("Loaded existing MobileNetV2 checkpoint.")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.00005,
        weight_decay=0.0001,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=5,
    )

    best_f1 = -1.0
    history = []

    print(f"Training images: {len(train_df)}")
    print(f"Validation images: {len(val_df)}")
    print("Starting 5-epoch balanced-sampling experiment...")

    for epoch in range(1, 6):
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

        val_logits, val_labels = collect_logits(model, val_loader, device)
        predictions = val_logits.argmax(axis=1)

        val_acc = float(np.mean(predictions == val_labels))
        val_f1 = float(
            f1_score(
                val_labels,
                predictions,
                average="macro",
                zero_division=0,
            )
        )

        train_loss = total_loss / total
        train_acc = correct / total

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
        })

        print(
            f"Epoch {epoch}/5 | Loss: {train_loss:.4f} "
            f"| Train Acc: {train_acc:.2%} "
            f"| Val Acc: {val_acc:.2%} "
            f"| Val Macro F1: {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                "backbone_name": "mobilenet_v2",
                "model_version": "mobilenet_v2_balanced",
                "class_order": list(HAM10000_CLASSES),
                "image_size": IMAGE_SIZE,
                "best_val_macro_f1": best_f1,
                "state_dict": model.state_dict(),
            }, output_dir / "model_best.pt")
            print("Best checkpoint saved.")

    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )

    checkpoint = torch.load(
        output_dir / "model_best.pt",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["state_dict"])

    val_logits, val_labels = collect_logits(model, val_loader, device)
    calibration = fit_temperature_scaling(
        val_logits,
        val_labels,
        model_version="mobilenet_v2_balanced",
    )
    save_calibration_artifact(
        calibration,
        output_dir / "calibration.json",
    )

    print(f"\nBest validation Macro F1: {best_f1:.4f}")
    print("Balanced training experiment completed.")


if __name__ == "__main__":
    main()
