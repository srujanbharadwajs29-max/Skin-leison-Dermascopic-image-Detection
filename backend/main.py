"""FastAPI backend using EfficientNetB0 + MobileNetV2 soft-voting ensemble."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from ml.constants import CLASS_LABELS, HAM10000_CLASSES
from ml.inference import ModelArtifactMissingError
from ml.ensemble_inference import EnsembleSkinLesionInferenceEngine


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ARTIFACTS_DIR = Path(
    os.environ.get("ARTIFACTS_DIR", "artifacts")
).resolve()

ENSEMBLE_DIR = ARTIFACTS_DIR / "ensemble"

DATABASE_URL = os.environ.get(
    "SQLALCHEMY_DATABASE_URL",
    "sqlite:///./data/fastapi_research.sqlite",
)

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
    title="AI Skin Lesion Analysis API - Ensemble",
    version="2.0.0",
    description=(
        "Academic research prototype using EfficientNetB0 "
        "and MobileNetV2 soft-voting ensemble."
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
        return json.loads(
            target.read_text(encoding="utf-8")
        )
    except (json.JSONDecodeError, OSError):
        return None


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/api/health")
def health_check() -> dict[str, Any]:

    ready = inference_engine.is_ready()

    return {
        "status": "ok",
        "service": "fastapi-ensemble-inference",
        "model_ready": ready,
        "ensemble_ready": ready,
        "models": {
            "efficientnet_b0": (
                inference_engine.model_paths["efficientnet_b0"].exists()
                and (
                    inference_engine.model_paths["efficientnet_b0"]
                    / "model_best.pt"
                ).exists()
            ),
            "mobilenet_v2": (
                inference_engine.model_paths["mobilenet_v2"].exists()
                and (
                    inference_engine.model_paths["mobilenet_v2"]
                    / "model_best.pt"
                ).exists()
            ),
        },
        "checkpoint_present": inference_engine.checkpoint_path.exists(),
        "calibration_present": inference_engine.calibration_path.exists(),
        "evaluation_present": (
            ENSEMBLE_DIR / "ensemble_evaluation_metrics.json"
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

    return {
        "model_ready": inference_engine.is_ready(),
        "ensemble": True,
        "ensemble_method": "soft_voting",
        "models": [
            "efficientnet_b0",
            "mobilenet_v2",
        ],
        "gradcam_backbone": "efficientnet_b0",
        "class_order": list(HAM10000_CLASSES),
        "class_labels": CLASS_LABELS,
        "calibration": {
            "efficientnet_b0": efficientnet_calibration,
            "mobilenet_v2": mobilenet_calibration,
        },
        "segmentation_implemented": False,
    }


# --------------------------------------------------
# ENSEMBLE EVALUATION
# --------------------------------------------------

@app.get("/api/evaluation")
def get_evaluation() -> dict[str, Any]:

    metrics = _read_artifact_json(
        "ensemble_evaluation_metrics.json",
        ENSEMBLE_DIR,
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
    }

    efficientnet_calibration = _read_artifact_json(
        "calibration.json",
        ARTIFACTS_DIR,
    )

    mobilenet_calibration = _read_artifact_json(
        "calibration.json",
        ARTIFACTS_DIR / "mobilenet_v2",
    )

    if metrics is None:
        return {
            "available": False,
            "message": "Ensemble evaluation results are unavailable.",
            "training_history": training_history,
            "dataset_audit": audit,
        }

    return {
        "available": True,
        "ensemble": True,
        "ensemble_method": "soft_voting",
        "metrics": metrics,
        "training_history": training_history,
        "dataset_audit": audit,
        "calibration": {
            "efficientnet_b0": efficientnet_calibration,
            "mobilenet_v2": mobilenet_calibration,
        },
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