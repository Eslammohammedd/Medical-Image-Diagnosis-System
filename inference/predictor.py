import logging
import os
import warnings
from typing import Any, Dict, Optional

import torch
from PIL import Image

from models.architectures.densenet121 import get_model
from training.transforms import get_transforms
from utils.config import CLASS_NAMES

logger = logging.getLogger(__name__)


class ChestXrayPredictor:
    """
    Main interface for running local DenseNet121 Chest X-Ray inference.
    Uses softmax probabilities matching CrossEntropyLoss training and
    applies the checkpoint's validation-selected threshold for binary models.
    """

    def __init__(self, model_path: Optional[str] = None, device=None, require_weights: bool = False):
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.classes = list(CLASS_NAMES)
        self.num_classes = len(self.classes)
        self.threshold: Optional[float] = 0.5 if self.num_classes == 2 else None
        self.model_path = model_path
        self.weights_loaded: bool = False
        self.last_prediction_metadata: Optional[Dict[str, Any]] = None

        # Initialize model architecture (rebuilt if checkpoint defines a different class count)
        self.model = get_model(num_classes=self.num_classes, pretrained=False)

        if model_path and os.path.isfile(model_path):
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
                if isinstance(checkpoint, dict):
                    ckpt_classes = checkpoint.get("classes")
                    if ckpt_classes:
                        ckpt_classes = list(ckpt_classes)
                        if len(ckpt_classes) != self.num_classes:
                            self.classes = ckpt_classes
                            self.num_classes = len(self.classes)
                            self.model = get_model(
                                num_classes=self.num_classes, pretrained=False
                            )
                        else:
                            self.classes = ckpt_classes

                    if checkpoint.get("optimal_val_threshold") is not None:
                        self.threshold = float(checkpoint["optimal_val_threshold"])
                    elif self.num_classes == 2:
                        self.threshold = 0.5
                    else:
                        self.threshold = None

                    state_dict = (
                        checkpoint.get("model_state_dict")
                        or checkpoint.get("state_dict")
                        or checkpoint
                    )
                else:
                    state_dict = checkpoint
                self.model.load_state_dict(state_dict)
                self.weights_loaded = True
                logger.info("Loaded model weights from %s", model_path)
            except Exception as exc:
                warnings.warn(
                    f"Failed to load model weights from '{model_path}': {exc}. "
                    "Untrained random weights are active; do not use outputs as real predictions.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            warnings.warn(
                "No trained checkpoint provided or file not found (weights_loaded=False). "
                "Untrained random weights are active; do not treat outputs as real clinical predictions.",
                RuntimeWarning,
                stacklevel=2,
            )

        self.model.to(self.device)
        self.model.eval()
        if require_weights and not self.weights_loaded:
            raise RuntimeError("Trained model weights are required but were not loaded.")
        self.transform = get_transforms(is_train=False)

    def _load_rgb_image(self, image_source) -> Image.Image:
        if isinstance(image_source, Image.Image):
            return image_source.convert("RGB")
        if hasattr(image_source, "seek"):
            image_source.seek(0)
        return Image.open(image_source).convert("RGB")

    def predict(self, image_path, require_weights: bool = False) -> Dict[str, float]:
        """
        Runs single-label softmax inference and returns class probabilities.

        When `weights_loaded` is False:
        - If `require_weights=True`, raises RuntimeError.
        - Otherwise emits a RuntimeWarning and records `weights_loaded=False` in
          `self.last_prediction_metadata`.
        """
        if not self.weights_loaded:
            if require_weights:
                raise RuntimeError(
                    "Trained model weights are not loaded (weights_loaded=False). "
                    "Supply a valid checkpoint before running inference."
                )
            warnings.warn(
                "Running inference with untrained random weights (weights_loaded=False). "
                "Predictions are placeholder-only and must not be used diagnostically.",
                RuntimeWarning,
                stacklevel=2,
            )

        image = self._load_rgb_image(image_path)
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        results = {
            self.classes[i]: float(probs[i]) for i in range(len(self.classes))
        }
        self.last_prediction_metadata = {
            "weights_loaded": self.weights_loaded,
            "device": str(self.device),
            "model_path": self.model_path,
            "threshold": self.threshold,
            "top_class": self.get_top_class(results),
            "warning": (
                None
                if self.weights_loaded
                else "Untrained random weights (weights_loaded=False)."
            ),
        }
        return results

    def predict_with_metadata(self, image_path, require_weights: bool = False) -> Dict[str, Any]:
        """
        Returns probabilities together with prediction metadata including `weights_loaded`.
        """
        probabilities = self.predict(image_path, require_weights=require_weights)
        return {
            "probabilities": probabilities,
            **(self.last_prediction_metadata or {}),
        }

    def get_top_class(self, results: Dict[str, float]) -> str:
        if (
            self.num_classes == 2
            and len(self.classes) == 2
            and self.threshold is not None
            and set(self.classes).issubset(results.keys())
        ):
            pos_class = (
                "Pneumonia" if "Pneumonia" in self.classes else self.classes[1]
            )
            neg_class = next(c for c in self.classes if c != pos_class)
            return pos_class if results[pos_class] >= self.threshold else neg_class
        return max(results, key=results.get)
