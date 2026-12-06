
"""Lightweight pretrained CNN classifiers for HAM10000."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from ml.constants import HAM10000_CLASSES

SUPPORTED_BACKBONES: tuple[str, ...] = (
    "efficientnet_b0",
    "mobilenet_v2",
    "mobilenet_v3_large",
    "shufflenet_v2",
)


class SkinLesionClassifier(nn.Module):
    """Transfer-learning classifier with Grad-CAM support."""

    def __init__(
        self,
        backbone_name: str = "efficientnet_b0",
        num_classes: int = len(HAM10000_CLASSES),
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        if backbone_name not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"Unsupported backbone '{backbone_name}'. "
                f"Choose from {SUPPORTED_BACKBONES}."
            )

        self.backbone_name = backbone_name
        self.num_classes = num_classes

        if backbone_name == "efficientnet_b0":
            weights = (
                models.EfficientNet_B0_Weights.DEFAULT
                if pretrained else None
            )
            base = models.efficientnet_b0(weights=weights)
            in_features = base.classifier[1].in_features

            base.classifier = nn.Sequential(
                nn.Dropout(p=dropout, inplace=True),
                nn.Linear(in_features, num_classes),
            )

        elif backbone_name == "mobilenet_v2":
            weights = (
                models.MobileNet_V2_Weights.DEFAULT
                if pretrained else None
            )
            base = models.mobilenet_v2(weights=weights)
            in_features = base.classifier[1].in_features

            base.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )

        elif backbone_name == "mobilenet_v3_large":
            weights = (
                models.MobileNet_V3_Large_Weights.DEFAULT
                if pretrained else None
            )
            base = models.mobilenet_v3_large(weights=weights)
            in_features = base.classifier[3].in_features

            base.classifier = nn.Sequential(
                nn.Linear(base.classifier[0].in_features, 1024),
                nn.Hardswish(),
                nn.Dropout(p=dropout),
                nn.Linear(1024, num_classes),
            )

        else:
            weights = (
                models.ShuffleNet_V2_X1_0_Weights.DEFAULT
                if pretrained else None
            )
            base = models.shufflenet_v2_x1_0(weights=weights)
            in_features = base.fc.in_features

            base.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )

        self.model = base

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the final convolutional block for Grad-CAM."""
        return self.model.conv5 if self.backbone_name == "shufflenet_v2" else self.model.features[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def build_model(
    backbone_name: str = "efficientnet_b0",
    num_classes: int = len(HAM10000_CLASSES),
    pretrained: bool = True,
) -> SkinLesionClassifier:
    return SkinLesionClassifier(
        backbone_name=backbone_name,
        num_classes=num_classes,
        pretrained=pretrained,
    )
