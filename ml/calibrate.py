"""Independent post-hoc Temperature Scaling confidence calibration module.

Methodology:
1. Extract raw model logits strictly on the validation set.
2. Optimize scalar temperature T > 0 by minimizing negative log-likelihood (NLL).
3. Freeze T and persist `artifacts/calibration.json`.
4. Evaluate ECE and reliability diagram bins on the untouched test set.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class CalibrationArtifact:
    method: str
    temperature: float
    fitted_on_split: str
    validation_samples: int
    nll_before: float
    nll_after: float
    ece_val_before: float
    ece_val_after: float
    model_version: str
    calibrated_at: str


def compute_ece_and_bins(
    probabilities: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and reliability diagram bin statistics."""
    confidences = np.max(probabilities, axis=1)
    predictions = np.argmax(probabilities, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_data: list[dict[str, Any]] = []
    n_total = max(len(labels), 1)

    for idx in range(n_bins):
        low = float(bin_edges[idx])
        high = float(bin_edges[idx + 1])
        if idx == n_bins - 1:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences >= low) & (confidences < high)

        count = int(np.sum(in_bin))
        if count > 0:
            avg_conf = float(np.mean(confidences[in_bin]))
            avg_acc = float(np.mean(accuracies[in_bin]))
            gap = abs(avg_acc - avg_conf)
            ece += (count / n_total) * gap
        else:
            avg_conf = round((low + high) / 2.0, 4)
            avg_acc = 0.0
            gap = 0.0

        bins_data.append(
            {
                "bin_index": idx,
                "bin_lower": round(low, 2),
                "bin_upper": round(high, 2),
                "count": count,
                "mean_confidence": round(avg_conf, 6),
                "observed_accuracy": round(avg_acc, 6),
                "calibration_gap": round(gap, 6),
            }
        )

    return float(ece), bins_data


def fit_temperature_scaling(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    model_version: str,
) -> CalibrationArtifact:
    """Fit scalar temperature T > 0 strictly on validation logits via L-BFGS."""
    logits_tensor = torch.tensor(val_logits, dtype=torch.float32)
    labels_tensor = torch.tensor(val_labels, dtype=torch.long)
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        nll_before = float(criterion(logits_tensor, labels_tensor).item())
        probs_before = torch.softmax(logits_tensor, dim=1).numpy()
        ece_before, _ = compute_ece_and_bins(probs_before, val_labels)

    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=100)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        loss = criterion(logits_tensor / temperature, labels_tensor)
        loss.backward()
        return loss

    optimizer.step(closure)

    with torch.no_grad():
        optimal_temp = float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())
        scaled_logits = logits_tensor / optimal_temp
        nll_after = float(criterion(scaled_logits, labels_tensor).item())
        probs_after = torch.softmax(scaled_logits, dim=1).numpy()
        ece_after, _ = compute_ece_and_bins(probs_after, val_labels)

    return CalibrationArtifact(
        method="Temperature Scaling (Validation NLL Minimization)",
        temperature=round(optimal_temp, 6),
        fitted_on_split="val",
        validation_samples=int(len(val_labels)),
        nll_before=round(nll_before, 6),
        nll_after=round(nll_after, 6),
        ece_val_before=round(ece_before, 6),
        ece_val_after=round(ece_after, 6),
        model_version=model_version,
        calibrated_at=datetime.now(timezone.utc).isoformat(),
    )


def apply_temperature_scaling(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Compute calibrated probabilities softmax(logits / T)."""
    safe_temp = max(float(temperature), 1e-4)
    return torch.softmax(logits / safe_temp, dim=-1)


def save_calibration_artifact(artifact: CalibrationArtifact, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(artifact.__dict__, indent=2),
        encoding="utf-8",
    )


def load_calibration_artifact(path: Path) -> CalibrationArtifact:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return CalibrationArtifact(**payload)
