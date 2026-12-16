<div align="center">
  <img src="https://img.shields.io/badge/🫁_ChestXRay_AI-Research_Prototype-0D47A1?style=for-the-badge&logo=python&logoColor=white" alt="Project Banner">
  <br><br>
  <img src="https://img.shields.io/badge/PyTorch-2.1.0-red?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Streamlit-1.28-orange?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Docker-Containerized-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/Gemini-1.5_Flash-4285F4?style=flat-square&logo=google&logoColor=white" alt="Gemini">
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License">
  <a href="https://github.com/Eslammohammedd/Medical-Image-Diagnosis-System/actions/workflows/ci.yml"><img src="https://github.com/Eslammohammedd/Medical-Image-Diagnosis-System/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <br><br>
  <strong>Research Prototype — Multi-Modal X-Ray Diagnostic Dashboard</strong>
  <br>
  <em>Local Deep Learning × Explainable AI × Vision LLM Reporting</em>
</div>

# 🫁 ChestX-Ray AI Dashboard

> An educational and research prototype for chest X-ray analysis. It combines a local deep learning pipeline (DenseNet121), computer vision bounding box localization (Roboflow API), and Google Gemini 1.5 Flash to explore explainable medical imaging workflows.

---

## 🔄 Data Flow & System Logic

```mermaid
flowchart TD
    A[User Uploads X-Ray] --> B{Mode Selection}
    B -->|Gemini Only| C[Google Gemini 1.5 Vision]
    B -->|Full System| D[Local DenseNet121 + Roboflow]
    D --> E[Grad-CAM Heatmap]
    D --> F[Abnormality Localization]
    D --> G[Classification Probabilities]
    C & E & F & G --> H[AI Radiology Context Engine]
    H --> I[Structured Radiology Report]
    I --> J[Dashboard Display + Actionable Insights]

    style D fill:#e1f5fe
    style E fill:#fff9c4
    style G fill:#e8f5e9
```

## 🤝 Stakeholder Value Map

| Stakeholder | Value Delivered |
|-------------|-----------------|
| **Radiologists** | Explainability experiments (Grad-CAM) + Automated Draft Reports |
| **Developers / IT** | Modular local-first architecture with optional cloud APIs |
| **Researchers** | Reproducible experiments via YAML configs |
| **Students / Reviewers** | End-to-end prototype combining PyTorch, Streamlit, and Vision LLMs |

---

## 🎯 Overview

The **ChestX-Ray AI Diagnostic System** is an educational and research prototype exploring edge inference alongside cloud vision models:
- 🧪 **DenseNet121 Classifier (5-Class Pipeline)**: Local PyTorch model defined in `inference/predictor.py` (`Bacterial Pneumonia`, `Covid-19`, `Normal`, `Pneumonia`, `Pneumonia Viral`). Weights are not bundled and must be trained separately before running local inference.
- 🚧 **Explainable AI (Grad-CAM)**: Grad-CAM heatmap module (`inference/gradcam.py`) is implemented and currently in development for dashboard integration.
- 🧪 **Abnormality Localization**: Integrates with Roboflow REST APIs (`inference/roboflow_integration.py`) to draw bounding boxes highlighting target findings when `ROBOFLOW_API_KEY` is configured.
- 🧪 **Structured LLM Report**: Synthesizes local prediction metrics, abnormality coordinates, and image visual context using Google Gemini 1.5 Flash (`GEMINI_API_KEY`) to draft structured radiology observations and impressions.
- 🧪 **Interactive Streamlit Dashboard**: Built with Streamlit, delivering custom dark mode styling, diagnostic flowcharts, and environment health checks.

> ⚠️ **Prototype Note**: No trained `.pth` model weights are bundled in this repository; weights must be trained separately via `training/train.py` before running local DenseNet121 inference. Without trained local weights, the dashboard falls back to API-assisted mode when API keys are configured.

---

## 🚀 Key Features

| Feature | Description | Status |
| :--- | :--- | :--- |
| **🔍 Automated Diagnostics** | 5-class PyTorch classification pipeline (`inference/predictor.py`) from a single X-Ray image. | 🧪 Prototype (Train weights separately) |
| **🗺️ Grad-CAM Explainability** | Visual diagnostic heatmaps mapping the CNN's spatial attention (`inference/gradcam.py`). | 🚧 In Development (Dashboard integration) |
| **🎯 Disease Localization** | Roboflow computer vision overlay (red bounding boxes) for target findings. | 🧪 Prototype (Requires `ROBOFLOW_API_KEY`) |
| **📝 Automated Reporting** | Structured draft reports (observations, impressions, findings) via Gemini. | 🧪 Prototype (Requires `GEMINI_API_KEY`) |
| **📊 Streamlit Dashboard** | Dark-themed, responsive web dashboard built with Streamlit. | 🧪 Prototype |
| **🩺 Self-Diagnostics** | System health check script to verify GPUs, APIs, and paths. | 🧪 Prototype |
| **🌐 API Integration** | Modular API connectors designed for PACS, EHR, or DICOM systems. | 📅 Planned |

---

## 🗂️ Project Structure

```
Medical-Image-Diagnosis-System/
├── 📁 configs/                 # YAML configuration files for training/evaluation
├── 📁 dashboard/               # Streamlit application UI & components
│   ├── 📄 app.py               # Main entrypoint dashboard script
│   └── 📁 assets/              # UI images and styling assets
├── 📁 data/
│   ├── 📁 raw/                 # Unprocessed datasets (ignored in git except .gitkeep)
│   └── 📁 processed/           # Sanitized datasets and metadata tables
├── 📁 docs/                    # Architecture diagrams and system documents
├── 📁 inference/               # Inference and API client classes
│   ├── 📄 predictor.py         # PyTorch local 5-class model inference controller
│   ├── 📄 gradcam.py           # Grad-CAM attention heatmap generator (in development)
│   ├── 📄 gemini_integration.py # Google Gemini REST API client
│   └── 📄 roboflow_integration.py # Roboflow API client for object localization
├── 📁 models/
│   ├── 📁 architectures/       # Model class definitions (DenseNet121, ResNet, etc.)
│   └── 📁 weights/             # Saved weight checkpoints (.pth files, not bundled)
├── 📁 scripts/                 # ONNX export, evaluation, and installation scripts
├── 📁 training/                # Training pipelines, datasets, custom losses, and loops
├── 📁 utils/                   # System logging, GPU helpers, and health checking tools
├── 📄 Dockerfile               # Build configuration for containerization
├── 📄 docker-compose.yml       # Docker compose setup
├── 📄 Makefile                 # Shortcut commands for running, building, and cleaning
└── 📄 README.md                # This documentation file
```

---

## 🛠️ Installation & Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/Eslammohammedd/Medical-Image-Diagnosis-System.git
cd Medical-Image-Diagnosis-System
```

### 2. Environment Setup
Create a virtual environment and install the required dependencies:
```bash
python -m venv venv_gpu
# On Windows:
venv_gpu\Scripts\activate
# On Linux/macOS:
source venv_gpu/bin/activate

pip install -r requirements.txt
```
*Alternatively, use the Makefile:*
```bash
make setup
```

### 3. API & Environment Keys
Copy `.env.example` to `.env` and fill in your credentials:
```bash
cp .env.example .env
```
Ensure you provide:
* `GEMINI_API_KEY`: Obtain from Google AI Studio.
* `ROBOFLOW_API_KEY`: Obtain from Roboflow workspace.

### 4. Run Self-Diagnostics (Health Check)
Verify that your GPU, API keys, disk space, and files are correctly set up:
```bash
python utils/health_check.py
```
*Or using the Makefile:*
```bash
make health-check
```

### 5. Launch the Dashboard
Run the Streamlit web dashboard:
```bash
streamlit run dashboard/app.py
```
*For Windows users, you can double-click `run_windows.bat` or run:*
```bash
run_windows.bat
```
*Or using the Makefile:*
```bash
make run
```
Open `http://localhost:8501` in your browser.

---

## 🐳 Docker Deployment

The application is containerized. You can run it locally without installing Python or packages:

### Build and Run with Docker Compose
```bash
docker compose up -d
```
*Or using the Makefile:*
```bash
make docker-run
```
The dashboard will be available at `http://localhost:8501`.

---

## 🏋️ Training the Classifier

To train the DenseNet121 classifier from scratch on your own dataset:
1. Place your dataset under `data/raw/` or use the configuration directory in `configs/stage1_chexpert.yaml`.
2. Configure parameters (epochs, learning rate, paths) in the YAML configuration.
3. Run the training script:
   ```bash
   python training/train.py --config configs/stage1_chexpert.yaml
   ```

---

## 🛡️ License & Disclaimer

## ⚠️ Limitations

- This is an educational/research prototype; model weights must be trained separately before running local 5-class inference.
- A model trained on a specific chest X-ray dataset may not generalize to other populations, scanners, or acquisition protocols.
- Outputs are probability estimates, not clinical decisions; low-confidence cases require human review.
- External AI APIs (Gemini, Roboflow, Claude) are optional enhancements and require valid keys in `.env`.
- Grad-CAM highlights model attention but does not provide a medical explanation, and dashboard integration is in development.

---

* **Disclaimer**: This system is AI-assisted and intended for educational and research purposes only. It is **not** a certified medical diagnostic device. Outputs should always be reviewed by a licensed radiologist or medical professional.
* **License**: Distributed under the MIT License. See `LICENSE` for more information.
