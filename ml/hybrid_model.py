import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.constants import HAM10000_CLASSES
from ml.model import build_model


class MobileNetEfficientNetFusion(nn.Module):
    def __init__(self, num_classes=len(HAM10000_CLASSES), pretrained=False):
        super().__init__()

        self.mobilenet = build_model(
            backbone_name="mobilenet_v2",
            num_classes=num_classes,
            pretrained=pretrained,
        )

        self.efficientnet = build_model(
            backbone_name="efficientnet_b0",
            num_classes=num_classes,
            pretrained=pretrained,
        )

        # Extract feature layers from both trained networks.
        self.mobilenet_features = self.mobilenet.model.features
        self.efficientnet_features = self.efficientnet.model.features

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # MobileNetV2: 1280 features.
        # EfficientNetB0: 1280 features.
        self.classifier = nn.Sequential(
            nn.Linear(2560, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, images):
        mobile_features = self.mobilenet_features(images)
        efficient_features = self.efficientnet_features(images)

        mobile_features = self.pool(mobile_features).flatten(1)
        efficient_features = self.pool(efficient_features).flatten(1)

        combined = torch.cat(
            [mobile_features, efficient_features],
            dim=1,
        )

        return self.classifier(combined)
