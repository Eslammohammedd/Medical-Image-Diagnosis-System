"""
Chest X-Ray Research Workspace — Medical Image Diagnosis System.

Modular entry point backed by ``src.inference_service``, ``results/verified_evaluation_metrics.json``,
and scoped styling in ``ui/styles.py``. Never generates fake predictions or fake heatmaps.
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
    load_verified_evaluation_metrics,
    validate_prediction_output,
    validate_uploaded_image_bytes,
    verify_file_sha256,
)
from ui.styles import CLINICAL_CSS

REPO_ROOT = Path(__file__).resolve().parent
HF_REPO_ID = "Eslammohammed/medical-densenet121-pneumoniamnist"
HF_FILENAME = "densenet121_pneumoniamnist_inference.pth"
EXPECTED_SHA256 = "7ff230e5598027c11d34c63923eb33170e48fca3275da3675bf8b4fe58c5103f"

st.set_page_config(page_title="Chest X-Ray Research | DenseNet121", layout="wide")


def _get_hf_token() -> str | None:
    try:
        if "HF_TOKEN" in st.secrets:
            return str(st.secrets["HF_TOKEN"]).strip()
    except Exception:
        pass
    token = os.environ.get("HF_TOKEN", "").strip()
    return token or None


@st.cache_resource(show_spinner="Verifying DenseNet121 weights...")
def load_verified_predictor() -> Tuple[ChestXrayPredictor, GradCAM, str]:
    token = _get_hf_token()
    if not token:
        raise RuntimeError("HF_TOKEN is not configured.")
    local_path = Path(hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME, token=token))
    actual_sha = verify_file_sha256(local_path, EXPECTED_SHA256)
    predictor = ChestXrayPredictor(model_path=str(local_path), device="cpu", require_weights=True)
    gradcam = GradCAM(predictor.model, predictor.model.features.denseblock4)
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
        thorax = thorax + 85 * np.exp(-(((x - 142) / 26) ** 2 + ((y - 134) / 28) ** 2))
    arr = np.clip(thorax + rng.normal(0, 6.0, size=(224, 224)), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L").convert("RGB")
    ImageDraw.Draw(img).rectangle([104, 30, 120, 198], fill=(175, 175, 175))
    return img


def render_app() -> None:
    st.markdown(CLINICAL_CSS, unsafe_allow_html=True)
    eval_artifact = load_verified_evaluation_metrics(REPO_ROOT)
    m = eval_artifact["metrics"]
    cal_thresh = float(eval_artifact["calibrated_threshold"])

    predictor: ChestXrayPredictor | None = None
    gradcam: GradCAM | None = None
    verified_sha = ""
    try:
        predictor, gradcam, verified_sha = load_verified_predictor()
    except Exception:
        predictor = None

    badge_html = (
        f'<span class="med-badge med-badge-ok">Weights Active ({verified_sha[:8]})</span>'
        if predictor is not None
        else '<span class="med-badge med-badge-off">Weights Unavailable (HF_TOKEN Required)</span>'
    )

    st.title("Medical Image Diagnosis System")
    st.markdown(
        f'<div class="med-topbar">'
        f'<div><p class="med-title">Chest X-Ray Research Workspace</p>'
        f'<p class="med-sub">DenseNet121 (PneumoniaMNIST 224×224) + Grad-CAM · In-memory only</p></div>'
        f"{badge_html}</div>",
        unsafe_allow_html=True,
    )
    st.warning(f"**Medical Safety Disclaimer:** {RESEARCH_DISCLAIMER}")

    tab_work, tab_method = st.tabs(["Diagnostic Workspace", "Verified Evaluation & Limitations"])

    with tab_work:
        if predictor is None:
            st.error(
                "Verified DenseNet121 weights are not active in this session. Configure read-only `HF_TOKEN` "
                "in Streamlit Secrets to run live inference. No fake predictions or heatmaps are ever generated."
            )

        left_col, right_col = st.columns([1.0, 1.35], gap="large")
        with left_col:
            mode = st.radio(
                "Input Source",
                ["Synthetic Sample Phantom", f"Upload X-Ray (PNG/JPG, <= {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)"],
                horizontal=True,
            )
            input_image: Image.Image | None = None
            if mode == "Synthetic Sample Phantom":
                sample_choice = st.selectbox("Sample Phantom", ["Clear Lung Phantom (A)", "Lower-Lobe Opacity Phantom (B)"])
                input_image = make_sample_xray("clear" if "Clear" in sample_choice else "opacity")
            else:
                uploaded = st.file_uploader("Upload Chest X-Ray (never saved to disk)", type=["png", "jpg", "jpeg"])
                if uploaded is not None:
                    try:
                        input_image = validate_uploaded_image_bytes(uploaded.getvalue(), uploaded.name)
                        st.caption(f"Validated `{uploaded.name}` ({input_image.size[0]}×{input_image.size[1]} RGB).")
                    except ValueError as exc:
                        st.error(str(exc))

            threshold = st.slider(
                "Decision Threshold",
                min_value=0.10,
                max_value=0.90,
                value=float(cal_thresh),
                step=0.01,
                help="Lower threshold increases sensitivity (fewer missed cases); higher threshold increases specificity.",
            )
            if abs(threshold - cal_thresh) > 1e-4:
                st.caption(
                    f"Custom threshold `{threshold:.2f}` active. Historical benchmark metrics apply strictly to "
                    f"the validation-calibrated cutoff `{cal_thresh:.4f}` and do not reflect this custom setting."
                )

            run_clicked = st.button(
                "Run DenseNet121 + Grad-CAM",
                type="primary",
                use_container_width=True,
                disabled=(predictor is None or input_image is None),
            )

        with right_col:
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
                    tensor = predictor.transform(input_image.convert("RGB")).unsqueeze(0).to(predictor.device)
                    heatmap = gradcam.generate(tensor, class_idx=decision["gradcam_class_index"])
                    overlay = overlay_heatmap(input_image.resize((224, 224)), heatmap)
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                except ValueError as exc:
                    st.error(f"Output validation error: {exc}")
                    return
                except Exception:
                    st.error("Internal inference error while processing image.")
                    return

                v1, v2 = st.columns(2)
                v1.image(input_image.resize((224, 224)), caption="Original (224×224)", use_container_width=True)
                v2.image(overlay, caption=f"Grad-CAM ({decision['predicted_label']})", use_container_width=True)

                r1, r2, r3 = st.columns(3)
                r1.metric("Prediction", decision["predicted_label"])
                r2.metric("Pneumonia Prob.", f"{decision['pneumonia_probability'] * 100:.2f}%")
                r3.metric("CPU Latency", f"{latency_ms:.1f} ms")

                prob_df = pd.DataFrame(
                    {"Class": ["Normal", "Pneumonia"], "Probability": [decision["normal_probability"], decision["pneumonia_probability"]]}
                ).set_index("Class")
                st.bar_chart(prob_df)
            elif input_image is not None:
                st.image(input_image.resize((224, 224)), caption="Validated Input Preview (224×224)", width=300)
                st.caption("Grad-CAM attribution and probability chart render here once verified weights are loaded.")
            else:
                st.info("Select a synthetic phantom or upload a valid PNG/JPEG image to preview.")

    with tab_method:
        st.subheader(f"Canonical Held-Out Evaluation (`{eval_artifact['run_id']}`, N = {eval_artifact['held_out_test_size']})")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Held-Out AUROC", f"{m['auroc']:.4f}")
        k2.metric("Accuracy", f"{m['accuracy_pct']:.2f}%")
        k3.metric("Recall / Specificity", f"{m['recall_sensitivity_pct']:.2f}% / {m['specificity_pct']:.2f}%")
        k4.metric("Calibrated Threshold", f"{cal_thresh:.4f}")

        cm = eval_artifact["confusion_matrix"]
        st.markdown(
            f"- **Confusion Matrix (N={eval_artifact['held_out_test_size']}):** "
            f"`TN={cm['TN']}`, `FP={cm['FP']}`, `FN={cm['FN']}`, `TP={cm['TP']}` "
            f"(Precision `{m['precision_pct']:.2f}%`, F1 `{m['f1_pct']:.2f}%`).\n"
            f"- **Dataset Provenance:** {eval_artifact['dataset']}. Removed `{eval_artifact['removed_train_val_exact_md5_duplicates']}` "
            f"exact MD5 duplicates between Train and Validation (`clean_val = {eval_artifact['validation_clean_size']}`).\n"
            "- **Patient-ID Limitation:** MedMNIST provides no patient identifiers; exact-hash deduplication does not guarantee patient-level independence.\n"
            "- **Privacy & Scope:** Uploaded files stay in RAM only. Research prototype — never clinically validated.\n"
            "- **Links:** [GitHub](https://github.com/Eslammohammedd/Medical-Image-Diagnosis-System) | "
            "[Case Study](https://eslammohammedd.github.io/portfolio/projects/medical-image-diagnosis.html)"
        )


if __name__ == "__main__":
    render_app()
