"""Baseline image-only classifier."""

from __future__ import annotations

from torch import Tensor, nn

from models.backbone import SmallCNN


class BaselineClassifier(nn.Module):
    """A plain classifier built on top of the shared CNN backbone."""

    def __init__(self, backbone: SmallCNN | None = None, num_classes: int = 10) -> None:
        """Create the baseline backbone and single classification head."""
        # Build the baseline's backbone-plus-classifier stack.
        super().__init__()
        # Allow dependency injection in tests while defaulting to the project
        # backbone used by the final baseline checkpoint.
        self.backbone = backbone if backbone is not None else SmallCNN()
        # This is the baseline's single classification head for x -> y.
        self.classifier = nn.Linear(self.backbone.get_feature_dim(), num_classes)

    def forward(self, inputs: Tensor) -> Tensor:
        """Predict class logits from input images."""
        # The baseline bypasses concepts entirely and scores classes from image
        # features, making it the accuracy reference for CBM comparisons.
        features = self.backbone(inputs)
        return self.classifier(features)
