"""FastAPI backend using a three-model skin lesion ensemble."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from ml.constants import (
    CLASS_LABELS,
    HAM10000_CLASSES,
    IMAGE_SIZE,
)
from ml.inference import ModelArtifactMissingError
from ml.ensemble_inference import (
    EnsembleSkinLesionInferenceEngine,
    MODEL_NAMES,
)
from ml.calibrate import apply_temperature_scaling
from ml.gradcam import pil_to_png_data_url
from ml.preprocessing import preprocess_pil_for_inference, validate_and_decode_image


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ARTIFACTS_DIR = Path(
    os.environ.get("ARTIFACTS_DIR", "artifacts")
).resolve()

ENSEMBLE_DIR = ARTIFACTS_DIR / "ensemble"
ENSEMBLE3_DIR = ARTIFACTS_DIR / "ensemble3_clean"

DATABASE_URL = os.environ.get(
    "SQLALCHEMY_DATABASE_URL",
    "sqlite:///./data/fastapi_research.sqlite",
)

HAM10000_DATA_DIR = Path(
    os.environ.get("HAM10000_DATA_DIR", ".")
).resolve()

Path("data").mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# DATABASE
# --------------------------------------------------

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

Base = declarative_base()


class AnalysisLog(Base):
    __tablename__ = "analysis_logs"

    id = Column(Integer, primary_key=True, index=True)
    request_hash = Column(String(64), index=True, nullable=False)
    created_at = Column(
        DateTime,
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    status = Column(String(32), nullable=False)
    predicted_class = Column(String(16), nullable=True)
    raw_confidence = Column(Float, nullable=True)
    calibrated_confidence = Column(Float, nullable=True)
    inference_time_ms = Column(Float, nullable=True)
    model_version = Column(String(64), nullable=True)


Base.metadata.create_all(bind=engine)


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="AI Skin Lesion Analysis API - Three Model Ensemble",
    version="3.0.0",
    description=(
        "Academic research prototype using EfficientNetB0, "
        "MobileNetV2 and MobileNetV3-Large soft-voting ensemble."
    ),
)

allowed_origins = [
    os.environ.get("APP_URL", "http://localhost:3000"),
    "http://127.0.0.1:3000",
    "http://localhost:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


# --------------------------------------------------
# ENSEMBLE INFERENCE ENGINE
# --------------------------------------------------

inference_engine = EnsembleSkinLesionInferenceEngine(
    artifacts_dir=ARTIFACTS_DIR
)


# --------------------------------------------------
# ARTIFACT HELPERS
# --------------------------------------------------

def _read_artifact_json(
    filename: str,
    directory: Path | None = None,
) -> dict[str, Any] | None:

    base_dir = directory or ARTIFACTS_DIR
    target = (base_dir / filename).resolve()

    if not str(target).startswith(str(base_dir.resolve()) + os.sep):
        return None

    if not target.exists():
        return None

    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


# --------------------------------------------------
# HAM10000 CLASS IMAGE DISCOVERY
# --------------------------------------------------

_class_examples_cache: list[dict[str, Any]] | None = None


def _find_metadata_file() -> Path | None:
    """Find the HAM10000 metadata CSV."""

    candidates = [
        HAM10000_DATA_DIR / "HAM10000_metadata.csv",
        HAM10000_DATA_DIR / "metadata" / "HAM10000_metadata.csv",
        Path("data/HAM10000_metadata.csv"),
        Path("HAM10000_metadata.csv"),
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    search_roots = [
        HAM10000_DATA_DIR,
        Path.cwd(),
    ]

    visited: set[Path] = set()

    for root in search_roots:
        root = root.resolve()

        if root in visited or not root.exists():
            continue

        visited.add(root)

        for directory, subdirectories, files in os.walk(root):
            subdirectories[:] = [
                name
                for name in subdirectories
                if name not in {
                    ".git",
                    "node_modules",
                    ".venv",
                    "venv",
                    "__pycache__",
                }
            ]

            if "HAM10000_metadata.csv" in files:
                return Path(directory) / "HAM10000_metadata.csv"

    return None


def _find_ham10000_images(metadata_path: Path) -> dict[str, Path]:
    """Build an image ID to image path index."""

    image_directories = [
        metadata_path.parent,
        metadata_path.parent / "HAM10000_images",
        metadata_path.parent / "HAM10000_images_part_1",
        metadata_path.parent / "HAM10000_images_part_2",
        metadata_path.parent / "images",
        HAM10000_DATA_DIR / "HAM10000_images",
        HAM10000_DATA_DIR / "HAM10000_images_part_1",
        HAM10000_DATA_DIR / "HAM10000_images_part_2",
        HAM10000_DATA_DIR / "images",
    ]

    image_index: dict[str, Path] = {}

    visited: set[Path] = set()

    for directory in image_directories:
        directory = directory.resolve()

        if directory in visited or not directory.exists():
            continue

        visited.add(directory)

        if not directory.is_dir():
            continue

        for pattern in ("*.jpg", "*.jpeg", "*.png"):
            for image_path in directory.rglob(pattern):
                image_index.setdefault(
                    image_path.stem,
                    image_path,
                )

    return image_index


# --------------------------------------------------
# GENERATE SEVEN REAL GRAD-CAM EXAMPLES
# --------------------------------------------------

def _generate_class_examples() -> list[dict[str, Any]]:
    """
    Generate one real HAM10000 image and Grad-CAM visualization
    for each of the seven classes.

    Grad-CAM target is the corresponding true HAM10000 class.
    """

    global _class_examples_cache

    if _class_examples_cache is not None:
        return _class_examples_cache

    metadata_path = _find_metadata_file()

    if metadata_path is None:
        print(
            "HAM10000 examples unavailable: "
            "HAM10000_metadata.csv was not found."
        )
        return []

    image_index = _find_ham10000_images(metadata_path)

    if not image_index:
        print(
            "HAM10000 examples unavailable: "
            "no corresponding image files were found."
        )
        return []

    class_images: dict[str, Path] = {}

    try:
        with metadata_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as csv_file:

            reader = csv.DictReader(csv_file)

            for row in reader:
                image_id = row.get("image_id")
                diagnosis = row.get("dx")

                if not image_id or not diagnosis:
                    continue

                if diagnosis not in HAM10000_CLASSES:
                    continue

                if diagnosis in class_images:
                    continue

                image_path = image_index.get(image_id)

                if image_path is not None:
                    class_images[diagnosis] = image_path

                if len(class_images) == len(HAM10000_CLASSES):
                    break

    except OSError as exc:
        print(f"Could not read HAM10000 metadata: {exc}")
        return []

    if not class_images:
        print("No matching HAM10000 class images were found.")
        return []

    try:
        inference_engine.load_if_needed()

    except ModelArtifactMissingError as exc:
        print(f"Grad-CAM examples unavailable: {exc}")
        return []

    examples: list[dict[str, Any]] = []

    for class_index, class_code in enumerate(HAM10000_CLASSES):

        image_path = class_images.get(class_code)

        if image_path is None:
            print(f"No HAM10000 image found for class {class_code}.")
            continue

        try:
            raw_bytes = image_path.read_bytes()

            validated = validate_and_decode_image(raw_bytes)

            input_tensor = preprocess_pil_for_inference(
                validated.image,
                IMAGE_SIZE,
            ).to(inference_engine.device)

            raw_probabilities = []
            calibrated_probabilities = []

            with torch.no_grad():
                for backbone in MODEL_NAMES:

                    logits = inference_engine.models[backbone](
                        input_tensor
                    )

                    raw_probs = torch.softmax(logits, dim=-1)[0]

                    calibrated_probs = apply_temperature_scaling(
                        logits,
                        inference_engine.calibrations[
                            backbone
                        ].temperature,
                    )[0]

                    raw_probabilities.append(raw_probs)
                    calibrated_probabilities.append(
                        calibrated_probs
                    )

                ensemble_calibrated = torch.stack(
                    calibrated_probabilities
                ).mean(dim=0)

                predicted_index = int(
                    torch.argmax(ensemble_calibrated).item()
                )

            # Generate Grad-CAM for the actual HAM10000 class,
            # rather than forcing the model's predicted class.
            assert inference_engine.gradcam is not None

            _, _, heatmap_img, overlay_img = (
                inference_engine.gradcam.generate(
                    input_tensor=input_tensor,
                    original_image=validated.image,
                    target_class_idx=class_index,
                    alpha=0.45,
                )
            )

            examples.append({
                "image_id": image_path.stem,
                "true_class": class_code,
                "true_label": CLASS_LABELS[class_code],
                "predicted_class": HAM10000_CLASSES[
                    predicted_index
                ],
                "predicted_label": CLASS_LABELS[
                    HAM10000_CLASSES[predicted_index]
                ],
                "calibrated_confidence": round(
                    float(
                        ensemble_calibrated[predicted_index].item()
                    ),
                    6,
                ),
                "original_data_url": pil_to_png_data_url(
                    validated.image
                ),
                "heatmap_data_url": pil_to_png_data_url(
                    heatmap_img
                ),
                "overlay_data_url": pil_to_png_data_url(
                    overlay_img
                ),
                "gradcam_target_class": class_code,
                "gradcam_backbone": "efficientnet_b0",
                "example_type": "HAM10000 representative class example",
            })

            print(
                f"Generated Grad-CAM example: "
                f"{class_code} - {image_path.name}"
            )

        except Exception as exc:
            print(
                f"Could not generate Grad-CAM for "
                f"{class_code}: {exc}"
            )

    _class_examples_cache = examples

    return examples


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/api/health")
def health_check() -> dict[str, Any]:

    ready = inference_engine.is_ready()

    return {
        "status": "ok",
        "service": "fastapi-three-model-inference",
        "model_ready": ready,
        "ensemble_ready": ready,
        "models": {
            "efficientnet_b0": (
                inference_engine.model_paths["efficientnet_b0"]
                / "model_best.pt"
            ).exists(),
            "mobilenet_v2": (
                inference_engine.model_paths["mobilenet_v2"]
                / "model_best.pt"
            ).exists(),
            "mobilenet_v3_large": (
                inference_engine.model_paths["mobilenet_v3_large"]
                / "model_best.pt"
            ).exists(),
        },
        "checkpoint_present": inference_engine.checkpoint_path.exists(),
        "calibration_present": inference_engine.calibration_path.exists(),
        "evaluation_present": (
            ENSEMBLE3_DIR / "ensemble3_clean_evaluation_metrics.json"
        ).exists(),
        "dataset_audit_present": (
            ARTIFACTS_DIR / "dataset_audit.json"
        ).exists(),
    }


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

@app.get("/api/model-info")
def model_info() -> dict[str, Any]:

    efficientnet_calibration = _read_artifact_json(
        "calibration.json",
        ARTIFACTS_DIR,
    )

    mobilenet_calibration = _read_artifact_json(
        "calibration.json",
        ARTIFACTS_DIR / "mobilenet_v2",
    )

    mobilenet_v3_calibration = _read_artifact_json(
        "calibration.json",
        ARTIFACTS_DIR / "mobilenet_v3_large",
    )

    return {
        "model_ready": inference_engine.is_ready(),
        "ensemble": True,
        "ensemble_method": "equal_weight_soft_voting",
        "models": [
            "efficientnet_b0",
            "mobilenet_v2",
            "mobilenet_v3_large",
        ],
        "gradcam_backbone": "efficientnet_b0",
        "class_order": list(HAM10000_CLASSES),
        "class_labels": CLASS_LABELS,
        "calibration": {
            "efficientnet_b0": efficientnet_calibration,
            "mobilenet_v2": mobilenet_calibration,
            "mobilenet_v3_large": mobilenet_v3_calibration,
        },
        "segmentation_implemented": False,
    }


# --------------------------------------------------
# ENSEMBLE EVALUATION
# --------------------------------------------------

@app.get("/api/evaluation")
def get_evaluation() -> dict[str, Any]:

    metrics = _read_artifact_json(
        "ensemble3_clean_evaluation_metrics.json",
        ENSEMBLE3_DIR,
    )

    audit = _read_artifact_json("dataset_audit.json")

    training_history = {
        "efficientnet_b0": _read_artifact_json(
            "training_history.json",
            ARTIFACTS_DIR,
        ),
        "mobilenet_v2": _read_artifact_json(
            "training_history.json",
            ARTIFACTS_DIR / "mobilenet_v2",
        ),
        "mobilenet_v3_large": _read_artifact_json(
            "training_history.json",
            ARTIFACTS_DIR / "mobilenet_v3_large",
        ),
    }

    calibrations = {
        "efficientnet_b0": _read_artifact_json(
            "calibration.json",
            ARTIFACTS_DIR,
        ),
        "mobilenet_v2": _read_artifact_json(
            "calibration.json",
            ARTIFACTS_DIR / "mobilenet_v2",
        ),
        "mobilenet_v3_large": _read_artifact_json(
            "calibration.json",
            ARTIFACTS_DIR / "mobilenet_v3_large",
        ),
    }

    if metrics is None:
        return {
            "available": False,
            "message": "Three-model ensemble evaluation results are unavailable.",
            "training_history": training_history,
            "dataset_audit": audit,
            "calibration": calibrations,
        }

    # New: seven real class-wise Grad-CAM examples.
    class_examples = _generate_class_examples()

    metrics["qualitative_examples"] = {
        "correct": [],
        "incorrect": [],
        "by_class": class_examples,
    }

    return {
        "available": True,
        "ensemble": True,
        "ensemble_method": "equal_weight_soft_voting",
        "models": [
            "efficientnet_b0",
            "mobilenet_v2",
            "mobilenet_v3_large",
        ],
        "metrics": metrics,
        "training_history": training_history,
        "dataset_audit": audit,
        "calibration": calibrations,
    }


# --------------------------------------------------
# DATASET STATISTICS
# --------------------------------------------------

@app.get("/api/dataset-stats")
def get_dataset_stats() -> dict[str, Any]:

    audit = _read_artifact_json("dataset_audit.json")

    if audit is None:
        return {
            "available": False,
            "message": "Dataset audit artifact has not been generated yet.",
        }

    return {
        "available": True,
        "audit": audit,
    }


# --------------------------------------------------
# IMAGE ANALYSIS
# --------------------------------------------------

@app.post("/api/analyze")
async def analyze_lesion(
    image: UploadFile = File(...),
    overlay_alpha: float = Form(0.45),
) -> dict[str, Any]:

    raw_bytes = await image.read()

    if not raw_bytes:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "EMPTY_IMAGE",
                "message": "The uploaded image is empty.",
            },
        )

    request_hash = hashlib.sha256(raw_bytes).hexdigest()

    db = SessionLocal()

    try:
        result = inference_engine.analyze_bytes(
            raw_bytes,
            overlay_alpha=overlay_alpha,
        )

        db.add(
            AnalysisLog(
                request_hash=request_hash,
                status="completed",
                predicted_class=result["predicted_class"],
                raw_confidence=result["raw_confidence"],
                calibrated_confidence=result["calibrated_confidence"],
                inference_time_ms=result["inference_time_ms"],
                model_version=result["model_version"],
            )
        )

        db.commit()

        return result

    except ValueError as exc:

        db.add(
            AnalysisLog(
                request_hash=request_hash,
                status="validation_error",
            )
        )

        db.commit()

        raise HTTPException(
            status_code=400,
            detail={
                "code": "VALIDATION_ERROR",
                "message": str(exc),
            },
        )

    except ModelArtifactMissingError as exc:

        db.add(
            AnalysisLog(
                request_hash=request_hash,
                status="model_missing",
            )
        )

        db.commit()

        raise HTTPException(
            status_code=503,
            detail={
                "code": "MODEL_ARTIFACT_MISSING",
                "message": str(exc),
            },
        )

    finally:
        db.close()