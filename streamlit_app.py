"""
Medical Image Diagnosis System — Clinical Research Workstation (UI Redesign v2)
DenseNet121 PneumoniaMNIST (224x224) + Grad-CAM Explainability.

Delegates image validation, SHA-256 verification, and strict model output validation
to ``src.inference_service``. Never generates fake predictions or fake heatmaps.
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
    page_title="Medical Image Diagnosis | Clinical Research Workstation",
    layout="wide",
)

CLINICAL_CSS = """
<style>
  .stApp { background-color: #F8FAFC; color: #0F172A; }
  section[data-testid="stSidebar"] { background-color: #F1F5F9; border-right: 1px solid #CBD5E1; }
  h1, h2, h3 { color: #0F172A !important; font-family: 'Segoe UI', system-ui, sans-serif; letter-spacing: -0.02em; }
  p, li, label, span { color: #1E293B; }
  div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-top: 3px solid #0F766E;
    border-radius: 8px;
    padding: 12px 14px;
  }
  div[data-testid="stMetricValue"] { color: #0F172A !important; font-weight: 700; }
  div[data-testid="stMetricLabel"] { color: #475569 !important; font-weight: 600; }
  .med-banner {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-left: 4px solid #0F766E;
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 14px;
  }
  .med-banner p { margin: 4px 0 0 0; color: #334155; font-size: 0.94rem; }
  .stButton > button[kind="primary"] {
    background-color: #0F766E;
    border-color: #0F766E;
    color: #FFFFFF !important;
    font-weight: 600;
  }
  .stButton > button[kind="primary"] * { color: #FFFFFF !important; }
  div[data-testid="stAlert"] {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-left: 4px solid #B45309 !important;
  }
  div[data-testid="stAlert"] p, div[data-testid="stAlert"] span, div[data-testid="stAlert"] strong, div[data-testid="stAlert"] code {
    color: #0F172A !important;
  }
</style>
"""


def _get_hf_token() -> str | None:
    try:
        if "HF_TOKEN" in st.secrets:
            return str(st.secrets["HF_TOKEN"]).strip()
    except Exception:
        pass
    token = os.environ.get("HF_TOKEN", "").strip()
    return token or None


@st.cache_resource(show_spinner="Downloading and verifying DenseNet121 checkpoint...")
def load_verified_predictor() -> Tuple[ChestXrayPredictor, GradCAM, str]:
    token = _get_hf_token()
    if not token:
        raise RuntimeError(
            "HF_TOKEN is not configured. Add a Fine-Grained Read-Only Hugging Face token "
            "to Streamlit Secrets (`HF_TOKEN`) to load the private DenseNet121 weights."
        )
    local_path = Path(hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME, token=token))
    actual_sha = verify_file_sha256(local_path, EXPECTED_SHA256)
    predictor = ChestXrayPredictor(model_path=str(local_path), device="cpu", require_weights=True)
    target_layer = predictor.model.features.denseblock4
    gradcam = GradCAM(predictor.model, target_layer)
    return predictor, gradcam, actual_sha


def make_sample_xray(kind: str) -> Image.Image:
    """Generate a deterministic, license-free synthetic chest radiograph phantom for UI inspection."""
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
    st.markdown(CLINICAL_CSS, unsafe_allow_html=True)

    st.title("Medical Image Diagnosis System — DenseNet121 + Grad-CAM")
    st.markdown(
        '<div class="med-banner">'
        "<strong>Clinical Research Prototype</strong>"
        "<p>Binary pediatric chest X-ray screening (Normal vs. Pneumonia) trained on PneumoniaMNIST 224×224 "
        "with Youden-calibrated thresholding and Grad-CAM spatial attribution. Images are processed in memory only.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.warning(f"**Medical Safety Disclaimer:** {RESEARCH_DISCLAIMER} Uploaded images are processed strictly in memory and never stored.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Held-Out AUROC (clean_val_v2)", "0.9896")
    k2.metric("Held-Out Accuracy", "93.43%")
    k3.metric("Recall / Specificity", "95.13% / 90.60%")
    k4.metric("Youden Threshold", f"{DEFAULT_THRESHOLD:.4f}")

    predictor: ChestXrayPredictor | None = None
    gradcam: GradCAM | None = None
    try:
        predictor, gradcam, verified_sha = load_verified_predictor()
        st.success(f"Verified DenseNet121 weights active on CPU (SHA-256: `{verified_sha[:12]}...`).")
    except Exception:
        st.error(
            "Model weights are not configured in this session. Configure a valid read-only "
            "`HF_TOKEN` in Streamlit Secrets to enable live DenseNet121 inference."
        )
        st.info(
            "Inference is disabled until verified DenseNet121 weights are loaded (no fake predictions or fake heatmaps are generated). "
            "You can still test input validation and inspect synthetic sample phantoms below."
        )

    st.divider()
    left_col, right_col = st.columns([1.05, 1.35], gap="large")

    with left_col:
        st.subheader("Input Configuration")
        threshold = st.slider(
            "Decision Threshold (calibrated via Youden's J on clean_val_v2)",
            min_value=0.10,
            max_value=0.90,
            value=float(DEFAULT_THRESHOLD),
            step=0.01,
            help="Probabilities >= threshold are classified as Pneumonia; lower values prioritize sensitivity.",
        )
        mode = st.radio(
            "Image source",
            ["Built-in Synthetic Sample Phantom", f"Upload Chest X-Ray (PNG/JPG, <= {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)"],
            horizontal=False,
        )

        input_image: Image.Image | None = None
        if mode == "Built-in Synthetic Sample Phantom":
            sample_choice = st.selectbox(
                "Select synthetic test phantom",
                ["Clear Lung Phantom (Sample A)", "Lower-Lobe Opacity Phantom (Sample B)"],
            )
            input_image = make_sample_xray("clear" if "Clear" in sample_choice else "opacity")
        else:
            uploaded = st.file_uploader(
                "Upload chest radiograph (in-memory only, never persisted)",
                type=["png", "jpg", "jpeg"],
            )
            if uploaded is not None:
                try:
                    input_image = validate_uploaded_image_bytes(uploaded.getvalue(), uploaded.name)
                    st.caption(f"Validated RGB image `{uploaded.name}` ({input_image.size[0]}×{input_image.size[1]}).")
                except ValueError as exc:
                    st.error(str(exc))
                    input_image = None

        run_clicked = st.button(
            "Run DenseNet121 + Grad-CAM Inference",
            type="primary",
            use_container_width=True,
            disabled=(predictor is None or input_image is None),
        )

    with right_col:
        st.subheader("Radiograph Inspection & Attribution")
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

            v1, v2 = st.columns(2)
            v1.image(input_image.resize((224, 224)), caption="Original Input (224×224)", use_container_width=True)
            v2.image(overlay, caption=f"Grad-CAM Overlay ({pred_label})", use_container_width=True)

            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted Class", pred_label)
            r2.metric("Pneumonia Probability", f"{decision['pneumonia_probability'] * 100:.2f}%")
            r3.metric("CPU Latency", f"{latency_ms:.1f} ms")

            prob_df = pd.DataFrame(
                {
                    "Class": ["Normal", "Pneumonia"],
                    "Probability": [decision["normal_probability"], decision["pneumonia_probability"]],
                }
            ).set_index("Class")
            st.bar_chart(prob_df)
        elif input_image is not None:
            st.image(input_image.resize((224, 224)), caption="Validated Input Preview (224×224)", width=300)
            st.caption("Grad-CAM attribution and class probabilities appear here once verified model weights are active.")
        else:
            st.info("Upload a valid PNG/JPEG chest X-ray or choose a synthetic phantom to preview.")

    with st.expander("Model Limitations, Threshold Calibration & Dataset Provenance"):
        st.markdown(
            "- **Dataset:** PneumoniaMNIST (MedMNIST v2, CC BY 4.0, 224×224 pediatric chest X-rays).\n"
            "- **Leakage Remediation (`clean_val_v2`):** 8 exact MD5 duplicate images shared between official Train and Validation splits were removed from Validation prior to calibrating the Youden optimal threshold (`0.4795`).\n"
            "- **Patient-ID Limitation:** MedMNIST does not publish patient identifiers; deduplication is strictly exact image-hash level and does not guarantee patient-level independence.\n"
            "- **Clinical Scope:** Trained only on binary Normal vs. Pneumonia pediatric scans; not validated for adult radiography or other thoracic pathologies.\n"
            "- **Links:** [GitHub Repository](https://github.com/Eslammohammedd/Medical-Image-Diagnosis-System) | "
            "[Case Study](https://eslammohammedd.github.io/portfolio/projects/medical-image-diagnosis.html)"
        )


if __name__ == "__main__":
    render_app()
