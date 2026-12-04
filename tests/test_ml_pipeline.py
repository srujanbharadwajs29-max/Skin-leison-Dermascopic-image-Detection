"""Automated Pytest suite for the shared Python ML pipeline."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from ml.calibrate import apply_temperature_scaling, compute_ece_and_bins, fit_temperature_scaling
from ml.constants import HAM10000_CLASSES
from ml.inference import ModelArtifactMissingError, SkinLesionInferenceEngine
from ml.preprocessing import preprocess_pil_for_inference, validate_and_decode_image


def test_canonical_ham10000_class_ordering() -> None:
    assert HAM10000_CLASSES == ("nv", "mel", "bkl", "bcc", "akiec", "vasc", "df")


def test_image_validation_and_preprocessing() -> None:
    img = Image.new("RGB", (256, 256), color=(180, 120, 100))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    validated = validate_and_decode_image(buf.getvalue())
    assert validated.width == 256
    assert validated.height == 256
    assert validated.format_name == "PNG"

    tensor = preprocess_pil_for_inference(validated.image)
    assert tuple(tensor.shape) == (1, 3, 224, 224)


def test_temperature_scaling_preserves_argmax_and_reduces_overconfident_nll() -> None:
    rng = np.random.default_rng(42)
    labels = rng.integers(0, 7, size=200)
    # Create deliberately overconfident logits
    logits = rng.normal(0.0, 1.0, size=(200, 7))
    for i, lbl in enumerate(labels):
        logits[i, lbl] += 5.0
    logits *= 3.0

    cal = fit_temperature_scaling(logits, labels, model_version="test-v1")
    assert cal.temperature > 1.0
    assert cal.nll_after <= cal.nll_before

    raw_probs = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=1).numpy()
    cal_probs = apply_temperature_scaling(
        torch.tensor(logits, dtype=torch.float32), cal.temperature
    ).numpy()
    assert np.array_equal(np.argmax(raw_probs, axis=1), np.argmax(cal_probs, axis=1))

    ece_before, _ = compute_ece_and_bins(raw_probs, labels)
    ece_after, _ = compute_ece_and_bins(cal_probs, labels)
    assert ece_after <= ece_before + 1e-6


def test_missing_model_artifact_raises_cleanly(tmp_path: Path) -> None:
    engine = SkinLesionInferenceEngine(artifacts_dir=tmp_path)
    assert engine.is_ready() is False

    img = Image.new("RGB", (128, 128), color=(140, 100, 90))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    with pytest.raises(ModelArtifactMissingError):
        engine.analyze_bytes(buf.getvalue())
