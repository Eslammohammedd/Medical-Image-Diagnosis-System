<div align="center">
  <img src="https://img.shields.io/badge/ChestXRay_AI-Research_Prototype-0D47A1?style=for-the-badge&logo=python&logoColor=white" alt="Project Banner">
  <br><br>
  <img src="https://img.shields.io/badge/PyTorch-2.1+-red?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Streamlit-1.28+-orange?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Docker-Containerized-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License">
  <a href="https://github.com/Eslammohammedd/Medical-Image-Diagnosis-System/actions/workflows/ci.yml"><img src="https://github.com/Eslammohammedd/Medical-Image-Diagnosis-System/actions/workflows/ci.yml/badge.svg" alt="CI"></a>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eslammohammedd/Medical-Image-Diagnosis-System/blob/main/notebooks/train_densenet121_colab.ipynb)

</div>

# ChestX-Ray AI — Medical Image Diagnosis System

> **Educational & Research Prototype Disclaimer:** This repository is strictly an educational and research prototype. It is **not** a certified medical device and must **not** be used for clinical diagnosis or patient care.

---

## 1. Project Overview

**ChestX-Ray AI** is a modular deep learning and explainable AI prototype for 5-class chest radiograph classification (**Bacterial Pneumonia**, **Covid-19**, **Normal**, **Pneumonia**, **Viral Pneumonia**). It combines:
- A local **PyTorch DenseNet121** classifier (`CrossEntropyLoss` + `softmax` inference),
- **Grad-CAM** spatial attention overlays for model explainability,
- Optional **Roboflow** object detection bounding boxes, and
- Optional **Google Gemini** structured radiology draft reporting inside a **Streamlit** dashboard.

---

## 2. Problem Statement

Interpreting chest radiographs at scale requires both accurate classification and interpretable spatial evidence:
1. **Opaque predictions** without visual localization make CNN outputs hard for students and reviewers to inspect.
2. **Patient-level data leakage** occurs when multiple radiographs from the same patient appear across both training and validation splits, inflating apparent performance.
3. **Untrained fallback hazards** happen if an inference pipeline silently runs random weights without warning the user.

This project addresses those engineering challenges with explicit checkpoint verification (`weights_loaded`), `softmax` calibration aligned with `CrossEntropyLoss`, integrated Grad-CAM overlays, and patient-level `GroupShuffleSplit` workflows.

---

## 3. Features

- **5-Class DenseNet121 Classifier (`inference/predictor.py`):** Auto-selects CUDA or CPU (`map_location`), loads checkpoint `classes` and `optimal_val_threshold` cleanly when provided, computes `torch.softmax(logits, dim=1)` probabilities, and tracks `weights_loaded` so untrained random weights are clearly flagged.
- **Grad-CAM Explainability (`inference/gradcam.py`):** Computes spatial attention heatmaps over the DenseNet121 backbone with an OpenCV colormap path and a Pillow/NumPy fallback for headless environments.
- **Checkpoint-Guarded Streamlit Dashboard (`dashboard/app.py`):** Reads `MODEL_WEIGHTS_PATH` (default: `models/weights/best_densenet121.pth`), shows a prominent warning banner when no trained checkpoint is loaded, and renders Grad-CAM overlays when trained weights are present.
- **YAML-Configurable Training (`training/train.py`):** Reads dataset paths (`data_root`, `train_path`, `val_path`) and hyperparameters directly from YAML configs in `configs/`.
- **Colab / Kaggle GPU Training Notebook (`notebooks/train_densenet121_colab.ipynb`):** End-to-end training and evaluation pipeline using patient-level `GroupShuffleSplit`.
- **Automated CI Unit Tests (`tests/`):** CPU-safe pytest suite verifying configuration, preprocessing, metrics, predictor behavior, Grad-CAM output, and Roboflow API key validation.

---

## 4. Technologies

| Category | Stack |
|----------|-------|
| **Deep Learning** | PyTorch, Torchvision (DenseNet121) |
| **Explainability** | Custom PyTorch Grad-CAM + Pillow / OpenCV overlay |
| **Data & Metrics** | NumPy, Pandas, Scikit-learn (`GroupShuffleSplit`, AUROC, F1, Confusion Matrix) |
| **Web Interface** | Streamlit |
| **Optional Cloud APIs** | Google Gemini Vision API, Roboflow Inference API |
| **Testing & CI** | Pytest, GitHub Actions (`CI / test`) |
| **Containerization** | Docker, Docker Compose |

---

## 5. Architecture

```mermaid
flowchart TD
    A[Uploaded Chest X-Ray] --> B{Analysis Mode}
    B -->|Gemini Vision Only| C[Google Gemini API]
    B -->|Full System| D[Local DenseNet121 Predictor]
    D --> E{weights_loaded == True?}
    E -->|No| F[Display Warning Banner & Disable Local Predictions]
    E -->|Yes| G[Softmax Probabilities over 5 Classes]
    G --> H[Grad-CAM Attention Overlay]
    D --> I[Optional Roboflow Object Detection]
    C & G & H & I --> J[Streamlit Clinical Research Dashboard]
```

---

## 6. Project Structure

```text
Medical-Image-Diagnosis-System/
├── configs/                         # YAML experiment configs (stage1, stage2, stage3)
├── dashboard/
│   └── app.py                       # Streamlit UI with weights_loaded guard & Grad-CAM
├── docs/                            # Architecture notes, deployment guide & evaluation plots
│   └── assets/                      # Verified PneumoniaMNIST v2 plots & Grad-CAM overlays
├── inference/
│   ├── gradcam.py                   # Grad-CAM heatmap generation & overlay
│   ├── predictor.py                 # ChestXrayPredictor (softmax, checkpoint classes/threshold, CPU/CUDA)
│   ├── preprocessor.py              # Image loading, letterbox resize, normalization
│   ├── gemini_integration.py        # Optional Gemini radiology draft generator
│   └── roboflow_integration.py      # Optional Roboflow detector (RoboflowClient alias)
├── models/
│   ├── architectures/
│   │   └── densenet121.py           # DenseNet121Model backbone + classifier head
│   └── weights/                     # Runtime-generated .pth checkpoints (not bundled)
├── notebooks/
│   └── train_densenet121_colab.ipynb# Colab/Kaggle training + GroupShuffleSplit + metrics
├── tests/
│   ├── test_config.py
│   ├── test_metrics.py
│   ├── test_preprocessor.py
│   └── test_predictor_and_gradcam.py
├── training/
│   ├── dataset.py                   # DataLoader builders (ImageFolder / path-based)
│   ├── losses.py                    # CrossEntropyLoss / FocalLoss helpers
│   ├── metrics.py                   # Classification metric helpers
│   ├── train.py                     # YAML-driven training CLI entrypoint
│   ├── trainer.py                   # Epoch loop, AMP, checkpoint saving
│   └── transforms.py                # Train & eval torchvision transforms
├── utils/                           # Config constants, download helper, logging, GPU & health checks
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── requirements.txt
```

---

## 7. Installation (Windows & Docker)

### Option A: Windows (Local Python Environment)

```powershell
git clone https://github.com/Eslammohammedd/Medical-Image-Diagnosis-System.git
cd Medical-Image-Diagnosis-System

python -m venv venv_gpu
venv_gpu\Scripts\activate
pip install -r requirements.txt

copy .env.example .env
```

### Option B: Docker / Docker Compose

```bash
git clone https://github.com/Eslammohammedd/Medical-Image-Diagnosis-System.git
cd Medical-Image-Diagnosis-System
cp .env.example .env

docker compose up --build
```

---

## 8. Usage

1. **Configure Environment Variables (`.env`):**
   - `MODEL_WEIGHTS_PATH`: Path to your trained checkpoint (defaults to `models/weights/best_densenet121.pth`).
   - `GEMINI_API_KEY`: Optional key for Gemini Vision draft reporting.
   - `ROBOFLOW_API_KEY`: Optional key for Roboflow bounding-box detection.
2. **Launch the Dashboard:**
   ```bash
   streamlit run dashboard/app.py
   ```
   If no trained checkpoint is found at `MODEL_WEIGHTS_PATH`, the dashboard displays a warning banner and disables local classification/Grad-CAM predictions rather than showing random-weight outputs.
3. **Run Unit Tests:**
   ```bash
   pytest tests -q
   ```

---

## 9. Dataset & Patient-Level Split

- Local YAML configs (`configs/stage1_chexpert.yaml`, `configs/stage2_finetune.yaml`, `configs/stage3_final.yaml`) define `data.train_path` / `data.val_path` (or `data.data_root`).
- `training/train.py` reads these paths from the selected YAML config rather than hardcoding a folder name.
- When preparing public Chest X-Ray datasets with multiple images per patient, `notebooks/train_densenet121_colab.ipynb` uses `sklearn.model_selection.GroupShuffleSplit` grouped by `patient_id` and explicitly asserts zero patient overlap across train, validation, and test splits.

---

## 10. Training on Colab / Kaggle

1. Open `notebooks/train_densenet121_colab.ipynb` in Google Colab or Kaggle (GPU runtime recommended).
2. Point `DATA_DIR` (or `CHEST_XRAY_DATA_DIR`) to your Chest X-Ray dataset directory or `metadata.csv`.
3. Run the notebook cells to execute the patient-level `GroupShuffleSplit`, train DenseNet121 with `CrossEntropyLoss`, evaluate on the held-out test set, and export `best_densenet121.pth` (runtime-generated).
4. Copy `best_densenet121.pth` into `models/weights/best_densenet121.pth` (or set `MODEL_WEIGHTS_PATH`).

For local CLI training with a YAML config:
```bash
python training/train.py --config configs/stage1_chexpert.yaml
```

---

## 11. Evaluation Metrics & Real Benchmark Evaluation

Both `training/metrics.py` and `notebooks/train_densenet121_colab.ipynb` compute standard classification evaluation metrics on the held-out split (AUROC, Precision, Recall, F1/Macro-F1, and Confusion Matrix).

### Real Benchmark Evaluation (`PneumoniaMNIST`, 224x224 RGB, CC BY 4.0)

> **Scope & Safety Note:** This verified benchmark evaluates **Normal vs Pneumonia ONLY** (binary classification) on the `PneumoniaMNIST` dataset. This repository remains strictly an **educational/research prototype** and is **not for clinical use**.

- **Environment:** Google Colab **NVIDIA L4 GPU (22.5 GB VRAM)**, Mixed Precision AMP, `AdamW(lr=1e-4)`, `CosineAnnealingLR`, Early Stopping (`patience=3` on Val AUROC).
- **Phase 3C Clean-Val Deduplication (Canonical):** MD5 deduplication removes all 8 identical images between train and val, yielding `4,708` train / `516` `clean_val` / `624` test (`train ∩ clean_val = 0`, `train ∩ test = 0`, `clean_val ∩ test = 0`).
- **Canonical Run (Clean-Val v2):** Best Epoch = `7/10`, Total Time = `151.73s` on NVIDIA L4, Val-selected Threshold = `0.4795` (produces identical Test metrics as `0.50`).

#### Held-Out Test Set (`624` images, `softmax`) — Phase 3C Clean-Val vs Phase 3B

| Metric | Phase 3C Clean-Val v2 (Canonical, `clean_val = 516`, Thresh `0.4795` = `0.50`) | Phase 3B (Original Val `524`, Thresh `0.50`) | Phase 3B (Original Val `524`, Val-Selected Thresh `0.8837`) |
|--------|-----------------------------------------------------------------------------------|-----------------------------------------------|-------------------------------------------------------------|
| **Accuracy** | **`93.43%`** | `91.99%` | `94.55%` |
| **AUROC** | **`0.9899`** | `0.9904` | `0.9904` |
| **Precision** | **`90.87%`** | — | `92.58%` |
| **Recall** | **`99.49%`** | — | `99.23%` |
| **Specificity** | **`83.33%`** | `79.06%` | `86.75%` |
| **F1** | **`94.98%`** | — | `95.79%` |
| **Macro-F1** | **`92.73%`** | — | `94.03%` |
| **Confusion Matrix** | **`[[195, 39], [2, 388]]`** | — | — |

#### Training Curves
![Training Curves](docs/assets/medical_training_curves_v2.png)

#### ROC Curve & Confusion Matrix
![ROC Curve & Confusion Matrix](docs/assets/medical_roc_confusion_v2.png)

#### Grad-CAM Samples
![Grad-CAM Samples](docs/assets/medical_gradcam_samples_v2.png)

---

## 12. Limitations

- **Not for Clinical Use:** Strictly an educational/research prototype without regulatory clearance.
- **No Bundled Weights:** Runtime-generated model checkpoints (`.pth`) are excluded from version control; users must train via `notebooks/train_densenet121_colab.ipynb` or `training/train.py` before running local inference.
- **Dataset Deduplication & Patient Independence (`PneumoniaMNIST`):** `PneumoniaMNIST` does not expose raw patient IDs; MD5 deduplication removes all 8 identical images between train and val (`train ∩ clean_val = 0`, `train ∩ test = 0`, `clean_val ∩ test = 0`), but patient-level independence beyond the official benchmark split cannot be verified; class imbalance is one contributing factor alongside domain shift and threshold choice.
- **Single-Label Assumption:** The 5-class `CrossEntropyLoss` / `softmax` pipeline assumes mutually exclusive labels per image; co-occurring pathologies require multi-label training.
- **Domain Shift:** Model generalization depends heavily on dataset acquisition protocols, demographic coverage, and label quality.

---

## 13. Future Improvements

- Multi-label thoracic pathology formulation (`BCEWithLogitsLoss`) for co-occurring findings.
- DICOM metadata parsing and anonymized PACS/HL7-FHIR research connectors.
- External multi-center validation and probability calibration (temperature scaling).
- Uncertainty estimation (Monte Carlo Dropout / ensembles) alongside Grad-CAM overlays.
