"""Genuine Grad-CAM explainability targeting the trained CNN's final convolutional block.

Never fabricates or approximates heatmaps: computes exact backpropagation gradients
of the predicted class logit with respect to final convolutional feature maps.
"""

from __future__ import annotations

import base64
import io

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ml.model import SkinLesionClassifier


class GradCAMGenerator:
    """Computes genuine Grad-CAM heatmaps and overlays for SkinLesionClassifier."""

    def __init__(self, model: SkinLesionClassifier) -> None:
        self.model = model
        self.target_layer = model.get_gradcam_target_layer()
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module: torch.nn.Module, _inp: tuple, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradient(
        self,
        _module: torch.nn.Module,
        _grad_input: tuple,
        grad_output: tuple[torch.Tensor, ...],
    ) -> None:
        self._gradients = grad_output[0].detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        original_image: Image.Image,
        target_class_idx: int,
        alpha: float = 0.45,
    ) -> tuple[torch.Tensor, np.ndarray, Image.Image, Image.Image]:
        """Run forward+backward pass, returning logits, normalized CAM, heatmap image, and overlay."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        score = logits[0, target_class_idx]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(original_image.height, original_image.width),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max > cam_min:
            cam_norm = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam_np, dtype=np.float32)

        heatmap_uint8 = np.uint8(np.clip(cam_norm * 255.0, 0, 255))
        heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        orig_rgb = np.array(original_image.convert("RGB"), dtype=np.uint8)
        clamped_alpha = float(np.clip(alpha, 0.0, 1.0))
        overlay_rgb = cv2.addWeighted(orig_rgb, 1.0 - clamped_alpha, heatmap_rgb, clamped_alpha, 0)

        return (
            logits.detach(),
            cam_norm,
            Image.fromarray(heatmap_rgb),
            Image.fromarray(overlay_rgb),
        )

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def pil_to_png_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
