"""Preserved Streamlit Research Demonstration Prototype.

Shares the exact same `ml/` preprocessing, classification, calibration, and Grad-CAM
engine as the FastAPI backend so zero AI logic is duplicated.

Launch:
    streamlit run streamlit_app/app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from ml.inference import (
    MEDICAL_DISCLAIMER,
    ModelArtifactMissingError,
    SkinLesionInferenceEngine,
)

st.set_page_config(
    page_title="Calibrated AI Skin Lesion Diagnosis System — Streamlit Prototype",
    layout="wide",
)


@st.cache_resource
def get_engine() -> SkinLesionInferenceEngine:
    return SkinLesionInferenceEngine(artifacts_dir=Path("artifacts"))


st.title("Calibrated AI Skin Lesion Diagnosis System")
st.caption(
    "Academic Research & Screening-Support Prototype · Maharaja Institute of Technology Mysore · "
    "Department of CSE (AI) · Team 27 · Guided by Prof. Saritha D"
)
st.warning(MEDICAL_DISCLAIMER)

engine = get_engine()

uploaded = st.file_uploader(
    "Upload a dermoscopic skin lesion image (JPEG, PNG, WEBP — max 10 MB)",
    type=["jpg", "jpeg", "png", "webp"],
)
overlay_alpha = st.slider(
    "Grad-CAM Overlay Opacity",
    min_value=0.10,
    max_value=0.90,
    value=0.45,
    step=0.05,
)

if uploaded is not None:
    raw_bytes = uploaded.read()
    if st.button("Run Calibrated Analysis", type="primary"):
        try:
            result = engine.analyze_bytes(raw_bytes, overlay_alpha=overlay_alpha)
            st.subheader(f"Predicted Category: {result.predicted_label} ({result.predicted_class})")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Raw Confidence", f"{result.raw_confidence * 100:.2f}%")
            m2.metric("Calibrated Confidence", f"{result.calibrated_confidence * 100:.2f}%")
            m3.metric("Temperature (T)", f"{result.calibration_temperature:.4f}")
            m4.metric("Measured Latency", f"{result.inference_time_ms:.1f} ms")

            c1, c2, c3 = st.columns(3)
            c1.image(result.original_image_data_url, caption="Original Dermoscopic Input", use_container_width=True)
            c2.image(result.gradcam_heatmap_data_url, caption="Grad-CAM Attribution Map", use_container_width=True)
            c3.image(result.gradcam_overlay_data_url, caption="Grad-CAM Overlay", use_container_width=True)

            st.caption(
                "Grad-CAM indicates image regions influencing the model prediction and does not "
                "prove medical correctness."
            )

            prob_df = pd.DataFrame(result.probabilities)
            st.subheader("Seven-Class Probability Distribution (Canonical HAM10000 Order)")
            st.dataframe(prob_df, use_container_width=True, hide_index=True)

        except ValueError as err:
            st.error(f"Validation failed: {err}")
        except ModelArtifactMissingError as err:
            st.error(f"Model artifact unavailable: {err}")
            st.info(
                "Generate trained weights and calibration artifacts first:\n"
                "1. python -m ml.dataset_audit\n"
                "2. python -m ml.train --backbone efficientnet_b0 --epochs 15\n"
                "3. python -m ml.evaluate"
            )
