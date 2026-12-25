"""
Streamlit Live Application — Medical Image Diagnosis System
DenseNet121 PneumoniaMNIST (224x224) + Grad-CAM Explainability.

Delegates image validation, SHA-256 verification, preprocessing, and calibrated
threshold classification directly to ``src.inference_service``.
Loads verified inference-only weights from private Hugging Face Model Repo via
``st.secrets["HF_TOKEN"]`` or environment variable ``HF_TOKEN``.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw

from inference.gradcam import GradCAM, overlay_heatmap
from inference.predictor import ChestXrayPredictor
from src.inference_service import (
    DEFAULT_THRESHOLD,
    MAX_UPLOAD_BYTES,
    RESEARCH_DISCLAIMER,
    validate_prediction_output,
    validate_uploaded_image_bytes,
    verify_file_sha256,
)

HF_REPO_ID = "Eslammohammed/medical-densenet121-pneumoniamnist"
HF_FILENAME = "densenet121_pneumoniamnist_inference.pth"
EXPECTED_SHA256 = "7ff230e5598027c11d34c63923eb33170e48fca3275da3675bf8b4fe58c5103f"

st.set_page_config(
    page_title="Medical Image Diagnosis | DenseNet121 + Grad-CAM",
    page_icon="🫁",
    layout="wide",
)


def _get_hf_token() -> str | None:
    try:
        if "HF_TOKEN" in st.secrets:
            return str(st.secrets["HF_TOKEN"]).strip()
    except Exception:
        pass
    token = os.environ.get("HF_TOKEN", "").strip()
    return token or None


@st.cache_resource(show_spinner="Downloading & verifying DenseNet121 weights from private Hugging Face repo...")
def load_verified_predictor() -> Tuple[ChestXrayPredictor, GradCAM, str]:
    token = _get_hf_token()
    if not token:
        raise RuntimeError(
            "HF_TOKEN is not configured. Add a Fine-Grained Read-Only Hugging Face token "
            "to Streamlit Secrets (`HF_TOKEN`) to load the private DenseNet121 weights."
        )
    local_path = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_FILENAME,
            token=token,
        )
    )
    actual_sha = verify_file_sha256(local_path, EXPECTED_SHA256)
    predictor = ChestXrayPredictor(model_path=str(local_path), device="cpu", require_weights=True)
    target_layer = predictor.model.features.denseblock4
    gradcam = GradCAM(predictor.model, target_layer)
    return predictor, gradcam, actual_sha


def make_sample_xray(kind: str) -> Image.Image:
    """Generate a deterministic, license-free synthetic chest radiograph phantom for UI testing."""
    rng = np.random.default_rng(42 if kind == "clear" else 99)
    y, x = np.mgrid[0:224, 0:224]
    cx, cy = 112.0, 112.0
    bg = np.clip(20 + 18 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 9000.0), 0, 255)
    left_lung = np.exp(-(((x - 76) / 30) ** 2 + ((y - 108) / 58) ** 2))
    right_lung = np.exp(-(((x - 148) / 30) ** 2 + ((y - 108) / 58) ** 2))
    thorax = bg + 120 * (left_lung + right_lung)
    if kind == "opacity":
        opacity = 85 * np.exp(-(((x - 142) / 26) ** 2 + ((y - 134) / 28) ** 2))
        thorax = thorax + opacity
    noise = rng.normal(0, 6.0, size=(224, 224))
    arr = np.clip(thorax + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L").convert("RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([104, 30, 120, 198], fill=(175, 175, 175))
    return img


def render_app() -> None:
    st.title("Medical Image Diagnosis System — DenseNet121 + Grad-CAM")
    st.warning(f"**Medical Safety Disclaimer:** {RESEARCH_DISCLAIMER} Uploaded images are processed strictly in memory and never stored.")

    col_meta1, col_meta2, col_meta3, col_meta4 = st.columns(4)
    col_meta1.metric("Held-Out AUROC (clean_val_v2)", "0.9896")
    col_meta2.metric("Held-Out Accuracy", "93.43%")
    col_meta3.metric("Recall / Specificity", "95.13% / 90.60%")
    col_meta4.metric("Youden Threshold", f"{DEFAULT_THRESHOLD:.4f}")

    st.markdown(
        "[GitHub Repository](https://github.com/Eslammohammedd/Medical-Image-Diagnosis-System) · "
        "[Case Study & Portfolio](https://eslammohammedd.github.io/portfolio/projects/medical-image-diagnosis.html)"
    )

    predictor: ChestXrayPredictor | None = None
    gradcam: GradCAM | None = None
    try:
        predictor, gradcam, verified_sha = load_verified_predictor()
        st.success(
            f"Verified DenseNet121 weights loaded on CPU (`SHA-256: {verified_sha[:12]}...`, "
            f"threshold: {DEFAULT_THRESHOLD:.4f})."
        )
    except Exception:
        st.error(
            "Model weights are not configured in this session. Configure a valid read-only "
            "`HF_TOKEN` in Streamlit Secrets to enable live DenseNet121 inference."
        )
        st.info(
            "Inference is disabled until verified DenseNet121 weights are loaded (no fake predictions are ever generated). "
            "You can still inspect input validation and sample phantoms below."
        )

    st.subheader("1. Select a Sample Phantom or Upload a Chest X-Ray")
    threshold = st.slider(
        "Decision Threshold (default calibrated via Youden's J on clean_val_v2)",
        min_value=0.10,
        max_value=0.90,
        value=float(DEFAULT_THRESHOLD),
        step=0.01,
    )
    mode = st.radio(
        "Input source",
        ["Built-in Synthetic Sample Phantom", f"Upload Image (PNG/JPG, <= {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)"],
        horizontal=True,
    )

    input_image: Image.Image | None = None
    if mode == "Built-in Synthetic Sample Phantom":
        sample_choice = st.selectbox(
            "Choose sample phantom",
            ["Clear Lung Phantom (Sample A)", "Lower-Lobe Opacity Phantom (Sample B)"],
        )
        input_image = make_sample_xray("clear" if "Clear" in sample_choice else "opacity")
    else:
        uploaded = st.file_uploader("Upload chest X-ray image (processed in-memory only)", type=["png", "jpg", "jpeg"])
        if uploaded is not None:
            try:
                input_image = validate_uploaded_image_bytes(uploaded.getvalue(), uploaded.name)
                st.caption(f"Validated in-memory RGB image `{uploaded.name}` ({input_image.size[0]}×{input_image.size[1]}).")
            except ValueError as exc:
                st.error(str(exc))
                input_image = None

    if input_image is not None:
        st.image(input_image.resize((224, 224)), caption="Validated Input Preview (224×224)", width=280)

    run_clicked = st.button(
        "Run DenseNet121 + Grad-CAM Inference",
        type="primary",
        disabled=(predictor is None or input_image is None),
    )
    if run_clicked and predictor is not None and gradcam is not None and input_image is not None:
        try:
            t0 = time.perf_counter()
            probs = predictor.predict(input_image)
            decision = validate_prediction_output(
                probs=probs,
                classes=predictor.classes,
                threshold=threshold,
                weights_loaded=predictor.weights_loaded,
            )
            pred_label = decision["predicted_label"]
            pred_idx = decision["gradcam_class_index"]

            tensor = predictor.transform(input_image.convert("RGB")).unsqueeze(0).to(predictor.device)
            heatmap = gradcam.generate(tensor, class_idx=pred_idx)
            overlay = overlay_heatmap(input_image.resize((224, 224)), heatmap)
            latency_ms = (time.perf_counter() - t0) * 1000.0
        except ValueError as exc:
            st.error(f"Prediction validation error: {exc}")
            return
        except Exception:
            st.error("An internal inference error occurred while processing this image. Please try another image.")
            return

        c1, c2 = st.columns(2)
        with c1:
            st.image(input_image.resize((224, 224)), caption="Original Input (224×224)", use_container_width=True)
        with c2:
            st.image(overlay, caption=f"Grad-CAM Attribution ({pred_label})", use_container_width=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Class", pred_label)
        m2.metric("Pneumonia Probability", f"{decision['pneumonia_probability'] * 100:.2f}%")
        m3.metric("CPU Latency", f"{latency_ms:.1f} ms")

        prob_df = pd.DataFrame(
            {
                "Class": ["Normal", "Pneumonia"],
                "Probability": [decision["normal_probability"], decision["pneumonia_probability"]],
            }
        ).set_index("Class")
        st.bar_chart(prob_df)


if __name__ == "__main__":
    render_app()
