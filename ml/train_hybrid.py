from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from ml.constants import HAM10000_CLASSES, IMAGE_SIZE
from ml.preprocessing import get_train_transforms, get_eval_transforms
from ml.train import HAM10000SplitDataset
from ml.hybrid_model import MobileNetEfficientNetFusion


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    output_dir = Path("artifacts/hybrid_mobilenet_efficientnet")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load existing trained checkpoints.
    mobile_checkpoint = torch.load(
        "artifacts/mobilenet_v2/model_best.pt",
        map_location=device,
        weights_only=False,
    )
    efficient_checkpoint = torch.load(
        "artifacts/model_best.pt",
        map_location=device,
        weights_only=False,
    )

    model = MobileNetEfficientNetFusion(
        num_classes=len(HAM10000_CLASSES),
        pretrained=False,
    )

    model.mobilenet.load_state_dict(mobile_checkpoint["state_dict"])
    model.efficientnet.load_state_dict(efficient_checkpoint["state_dict"])

    model = model.to(device)

    # Freeze pretrained feature extractors.
    for parameter in model.mobilenet.parameters():
        parameter.requires_grad = False

    for parameter in model.efficientnet.parameters():
        parameter.requires_grad = False

    # Keep feature extractors in evaluation mode.
    model.mobilenet.eval()
    model.efficientnet.eval()

    df = pd.read_csv("artifacts/splits.csv")
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    train_dataset = HAM10000SplitDataset(
        train_df, get_train_transforms(IMAGE_SIZE)
    )
    val_dataset = HAM10000SplitDataset(
        val_df, get_eval_transforms(IMAGE_SIZE)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=16, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=16, shuffle=False, num_workers=0
    )

    # Mild class weighting.
    counts = np.bincount(
        train_df["dx"].map(
            {name: i for i, name in enumerate(HAM10000_CLASSES)}
        ).to_numpy(),
        minlength=len(HAM10000_CLASSES),
    )
    weights = 1.0 / np.sqrt(np.maximum(counts, 1))
    weights = weights / weights.mean()

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=0.001,
        weight_decay=0.0001,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=5
    )

    best_macro_f1 = 0.0
    history = []

    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")
    print("Starting 5-epoch feature-fusion training...")

    for epoch in range(5):
        model.train()
        model.mobilenet.eval()
        model.efficientnet.eval()

        running_loss = 0.0
        train_labels = []
        train_predictions = []

        for batch_index, (images, targets) in enumerate(train_loader):
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            train_labels.extend(targets.cpu().numpy())
            train_predictions.extend(outputs.argmax(1).detach().cpu().numpy())

            if (batch_index + 1) % 100 == 0:
                print(
                    f"Epoch {epoch + 1}/5 | "
                    f"Batch {batch_index + 1}/{len(train_loader)}"
                )

        scheduler.step()

        train_accuracy = accuracy_score(train_labels, train_predictions)

        model.eval()
        val_labels = []
        val_predictions = []

        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                outputs = model(images)
                val_predictions.extend(outputs.argmax(1).cpu().numpy())
                val_labels.extend(targets.numpy())

        val_accuracy = accuracy_score(val_labels, val_predictions)
        val_macro_f1 = f1_score(
            val_labels,
            val_predictions,
            labels=list(range(len(HAM10000_CLASSES))),
            average="macro",
            zero_division=0,
        )

        epoch_loss = running_loss / len(train_dataset)

        print(
            f"\nEpoch {epoch + 1}/5 | "
            f"Loss: {epoch_loss:.4f} | "
            f"Train Acc: {train_accuracy * 100:.2f}% | "
            f"Val Acc: {val_accuracy * 100:.2f}% | "
            f"Val Macro F1: {val_macro_f1 * 100:.2f}%"
        )

        history.append({
            "epoch": epoch + 1,
            "loss": epoch_loss,
            "train_accuracy": train_accuracy,
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_macro_f1,
        })

        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1

            torch.save({
                "model_version": "mobilenet_efficientnet_feature_fusion",
                "backbone_name": "mobilenet_efficientnet_fusion",
                "class_order": list(HAM10000_CLASSES),
                "image_size": IMAGE_SIZE,
                "state_dict": model.state_dict(),
                "best_val_macro_f1": best_macro_f1,
            }, output_dir / "model_best.pt")

            print("Best checkpoint saved.")

    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )

    print("\nTraining finished.")
    print(f"Best validation Macro F1: {best_macro_f1 * 100:.2f}%")
    print(f"Model saved in: {output_dir}")


if __name__ == "__main__":
    main()
