"""
Streamlit Community Cloud Live Demo — Medical Image Diagnosis System
DenseNet121 PneumoniaMNIST (224x224) + Grad-CAM Explainability
Loads verified inference-only weights from private Hugging Face Model Repo via st.secrets["HF_TOKEN"].
"""
from __future__ import annotations

import hashlib
import io
import os
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import streamlit as st
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw

from inference.gradcam import GradCAM, overlay_heatmap
from inference.predictor import ChestXrayPredictor

HF_REPO_ID = "Eslammohammed/medical-densenet121-pneumoniamnist"
HF_FILENAME = "densenet121_pneumoniamnist_inference.pth"
EXPECTED_SHA256 = "7ff230e5598027c11d34c63923eb33170e48fca3275da3675bf8b4fe58c5103f"
MAX_UPLOAD_MB = 5

st.set_page_config(
    page_title="Medical Image Diagnosis | DenseNet121 + Grad-CAM",
    page_icon="🫁",
    layout="wide",
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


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
    local_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_FILENAME,
        token=token,
    )
    actual_sha = _sha256_file(local_path)
    if actual_sha != EXPECTED_SHA256:
        raise RuntimeError(
            f"SHA-256 integrity mismatch for {HF_FILENAME}: expected {EXPECTED_SHA256[:12]}..., got {actual_sha[:12]}..."
        )
    predictor = ChestXrayPredictor(model_path=local_path, device="cpu")
    if not predictor.weights_loaded:
        raise RuntimeError("Weights downloaded but failed to load into DenseNet121.")
    target_layer = predictor.model.features.denseblock4
    gradcam = GradCAM(predictor.model, target_layer)
    return predictor, gradcam, actual_sha


def _make_sample_xray(kind: str) -> Image.Image:
    """Generate a deterministic, license-free synthetic chest radiograph phantom for instant demo testing."""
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


st.title("Medical Image Diagnosis System — DenseNet121 + Grad-CAM")
st.warning(
    "**Research & Educational Prototype Only:** This model classifies pediatric chest X-rays into "
    "**Normal** vs. **Pneumonia** (trained on PneumoniaMNIST 224×224). It does **not** detect other "
    "thoracic conditions and must **never** be used for clinical diagnosis or medical treatment. "
    "Uploaded images are processed strictly in memory and are never stored."
)

col_meta1, col_meta2, col_meta3, col_meta4 = st.columns(4)
col_meta1.metric("Held-Out AUROC", "0.9899")
col_meta2.metric("Held-Out Accuracy", "93.43%")
col_meta3.metric("Recall / Specificity", "99.49% / 83.33%")
col_meta4.metric("Val Threshold", "0.4795")

st.markdown(
    "[GitHub Repository](https://github.com/Eslammohammedd/Medical-Image-Diagnosis-System) · "
    "[Case Study & Portfolio](https://eslammohammedd.github.io/portfolio/projects/medical-image-diagnosis.html)"
)

try:
    predictor, gradcam, verified_sha = load_verified_predictor()
    st.success(
        f"Verified DenseNet121 weights loaded on CPU (`SHA-256: {verified_sha[:12]}...`, "
        f"classes: {', '.join(predictor.classes)}, threshold: {predictor.threshold:.4f})."
    )
except Exception as exc:
    st.error(f"Model initialization error: {exc}")
    st.stop()

st.subheader("1. Select a Sample or Upload a Chest X-Ray")
mode = st.radio("Input source", ["Built-in Synthetic Sample Phantom", "Upload Image (PNG/JPG, <= 5 MB)"], horizontal=True)

input_image: Image.Image | None = None
if mode == "Built-in Synthetic Sample Phantom":
    sample_choice = st.selectbox(
        "Choose sample phantom",
        ["Clear Lung Phantom (Sample A)", "Lower-Lobe Opacity Phantom (Sample B)"],
    )
    input_image = _make_sample_xray("clear" if "Clear" in sample_choice else "opacity")
else:
    uploaded = st.file_uploader("Upload chest X-ray image (processed in-memory only)", type=["png", "jpg", "jpeg"])
    if uploaded is not None:
        raw = uploaded.getvalue()
        if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"File exceeds {MAX_UPLOAD_MB} MB limit.")
            st.stop()
        try:
            input_image = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            st.error("Invalid or corrupted image file. Please upload a valid PNG or JPEG image.")
            st.stop()

if input_image is not None and st.button("Run DenseNet121 + Grad-CAM Inference", type="primary"):
    t0 = time.perf_counter()
    probs = predictor.predict(input_image)
    meta = predictor.last_prediction_metadata or {}
    pred_label = meta.get("predicted_class", max(probs, key=probs.get))
    pred_idx = predictor.classes.index(pred_label) if pred_label in predictor.classes else 1

    tensor = predictor.transform(input_image.convert("RGB")).unsqueeze(0).to(predictor.device)
    heatmap = gradcam.generate(tensor, class_idx=pred_idx)
    overlay = overlay_heatmap(input_image.resize((224, 224)), heatmap)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    c1, c2 = st.columns(2)
    with c1:
        st.image(input_image.resize((224, 224)), caption="Input Image (224×224)", use_container_width=True)
    with c2:
        st.image(overlay, caption=f"Grad-CAM Attribution ({pred_label})", use_container_width=True)

    st.metric("Predicted Class", pred_label, delta=f"CPU latency: {latency_ms:.1f} ms")
    st.json({k: round(float(v), 4) for k, v in probs.items()})
