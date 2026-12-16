from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None


class GradCAM:
    """
    Implements Grad-CAM to generate visual explanations for CNN predictions.
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self._forward_handle = self.target_layer.register_forward_hook(self.save_activation)
        self._backward_handle = self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def remove_hooks(self):
        if self._forward_handle is not None:
            self._forward_handle.remove()
            self._forward_handle = None
        if self._backward_handle is not None:
            self._backward_handle.remove()
            self._backward_handle = None

    def generate_heatmap(self, input_image: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        self.model.eval()

        with torch.enable_grad():
            output = self.model(input_image)
            if class_idx is None:
                class_idx = int(torch.argmax(output, dim=1).item())

            self.model.zero_grad()
            target_score = output[0, class_idx]
            target_score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

        activations = self.activations.detach()
        gradients = self.gradients.detach()

        # Pool gradients across spatial dimensions (global average pooling)
        pooled_gradients = torch.mean(gradients, dim=(0, 2, 3))

        # Weight feature maps out-of-place and average across channels
        weighted_activations = activations * pooled_gradients.view(1, -1, 1, 1)
        heatmap = torch.mean(weighted_activations, dim=1).squeeze(0)

        # Keep positive contributions and normalize safely to [0, 1]
        heatmap = F.relu(heatmap)
        max_val = torch.max(heatmap)
        if max_val > 0:
            heatmap = heatmap / max_val

        return heatmap.cpu().numpy().astype(np.float32)


def _apply_jet_rgb(heatmap_norm: np.ndarray) -> np.ndarray:
    """Pure-NumPy jet-like RGB colormap fallback when OpenCV is unavailable."""
    r = np.clip(1.5 - np.abs(4.0 * heatmap_norm - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * heatmap_norm - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * heatmap_norm - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def overlay_heatmap(img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45, colormap=None) -> np.ndarray:
    """
    Overlays a normalized [0, 1] Grad-CAM heatmap onto an RGB image array.
    Uses OpenCV when installed, with a Pillow + NumPy fallback for headless environments.
    """
    img_arr = np.asarray(img)
    if img_arr.ndim == 2:
        img_arr = np.stack([img_arr] * 3, axis=-1)
    if img_arr.dtype != np.uint8:
        img_arr = np.clip(img_arr, 0, 255).astype(np.uint8)

    height, width = img_arr.shape[:2]
    hm = np.asarray(heatmap, dtype=np.float32)
    hm_min, hm_max = float(hm.min()), float(hm.max())
    if hm_max > hm_min:
        hm = (hm - hm_min) / (hm_max - hm_min)
    else:
        hm = np.zeros_like(hm, dtype=np.float32)

    if cv2 is not None:
        hm_resized = cv2.resize(hm, (width, height))
        hm_uint8 = np.uint8(255 * np.clip(hm_resized, 0.0, 1.0))
        cmap = cv2.COLORMAP_JET if colormap is None else colormap
        colored_bgr = cv2.applyColorMap(hm_uint8, cmap)
        colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    else:
        hm_img = Image.fromarray(np.uint8(255 * np.clip(hm, 0.0, 1.0)))
        hm_resized = np.asarray(hm_img.resize((width, height), Image.BILINEAR), dtype=np.float32) / 255.0
        colored_rgb = _apply_jet_rgb(hm_resized)

    blended = (1.0 - alpha) * img_arr.astype(np.float32) + alpha * colored_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)
