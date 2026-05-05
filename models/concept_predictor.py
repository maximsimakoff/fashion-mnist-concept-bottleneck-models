"""Concept predictor architecture."""

from __future__ import annotations

from torch import Tensor, nn

from models.backbone import SmallCNN


class ConceptPredictor(nn.Module):
    """Predict concept logits from image features."""

    def __init__(self, backbone: SmallCNN | None = None, num_concepts: int = 8) -> None:
        """Create the backbone and multi-label concept prediction head."""
        # Build the x -> c model from a CNN backbone and one concept head.
        super().__init__()
        # Reuse the same CNN feature extractor so concept and label models have
        # comparable image capacity.
        self.backbone = backbone if backbone is not None else SmallCNN()
        # One output logit is produced per binary concept.
        self.concept_head = nn.Linear(self.backbone.get_feature_dim(), num_concepts)

    def extract_features(self, inputs: Tensor) -> Tensor:
        """Return backbone features for one batch of images."""
        # Hybrid CBM calls this directly so its side channel and concept head are
        # based on the exact same features.
        return self.backbone(inputs)

    def forward(self, inputs: Tensor) -> Tensor:
        """Predict concept logits from images."""
        # BCEWithLogitsLoss expects raw logits, so sigmoid is deferred to metrics
        # or downstream CBM label-head calls.
        features = self.extract_features(inputs)
        return self.concept_head(features)
