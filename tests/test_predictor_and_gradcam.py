import numpy as np
import pytest
import torch
from PIL import Image

from inference.gradcam import GradCAM, overlay_heatmap
from inference.predictor import ChestXrayPredictor
from inference.roboflow_integration import RoboflowClient
from models.architectures.densenet121 import get_model
from utils.config import CLASS_NAMES


def test_predictor_cpu_untrained_softmax_and_metadata():
    with pytest.warns(RuntimeWarning):
        predictor = ChestXrayPredictor(model_path=None, device="cpu")

    assert predictor.device == torch.device("cpu")
    assert predictor.weights_loaded is False

    dummy_image = Image.new("RGB", (224, 224), color=(120, 140, 160))

    with pytest.warns(RuntimeWarning):
        probs = predictor.predict(dummy_image)

    assert len(probs) == len(CLASS_NAMES) == 5
    assert set(probs.keys()) == set(CLASS_NAMES)
    assert all(0.0 <= p <= 1.0 for p in probs.values())
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-4)

    assert predictor.last_prediction_metadata is not None
    assert predictor.last_prediction_metadata["weights_loaded"] is False
    assert predictor.last_prediction_metadata["device"] == "cpu"
    assert predictor.last_prediction_metadata["top_class"] in CLASS_NAMES
    assert predictor.last_prediction_metadata["warning"] is not None

    with pytest.raises(RuntimeError):
        predictor.predict(dummy_image, require_weights=True)


def test_predictor_loads_checkpoint_with_weights_loaded_flag(tmp_path):
    with pytest.warns(RuntimeWarning):
        base_predictor = ChestXrayPredictor(model_path=None, device="cpu")

    ckpt_path = tmp_path / "best_densenet121.pth"
    torch.save({"model_state_dict": base_predictor.model.state_dict()}, ckpt_path)

    loaded_predictor = ChestXrayPredictor(model_path=str(ckpt_path), device="cpu")
    assert loaded_predictor.weights_loaded is True

    dummy_image = Image.new("RGB", (224, 224), color=(90, 90, 90))
    payload = loaded_predictor.predict_with_metadata(dummy_image, require_weights=True)
    probs = payload["probabilities"]

    assert len(probs) == 5
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-4)
    assert payload["weights_loaded"] is True
    assert payload["warning"] is None


def test_gradcam_produces_normalized_heatmap_and_overlay():
    model = get_model(num_classes=len(CLASS_NAMES), pretrained=False)
    model.eval()

    gradcam = GradCAM(model, model.backbone)
    dummy_input = torch.randn(1, 3, 224, 224)

    try:
        heatmap = gradcam.generate_heatmap(dummy_input)
    finally:
        gradcam.remove_hooks()

    assert isinstance(heatmap, np.ndarray)
    assert heatmap.ndim == 2
    assert heatmap.shape[0] > 0 and heatmap.shape[1] > 0
    assert not np.isnan(heatmap).any()
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0 + 1e-6

    base_rgb = np.full((224, 224, 3), 128, dtype=np.uint8)
    overlay = overlay_heatmap(base_rgb, heatmap, alpha=0.45)
    assert isinstance(overlay, np.ndarray)
    assert overlay.shape == (224, 224, 3)
    assert overlay.dtype == np.uint8


def test_roboflow_client_raises_without_api_key(monkeypatch):
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    with pytest.raises(ValueError):
        RoboflowClient()
