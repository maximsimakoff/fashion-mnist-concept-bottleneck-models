"""Hybrid concept bottleneck model with a residual side channel."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from models.cbm import ConceptBottleneckModel


class HybridCBM(nn.Module):
    """Hybrid CBM that augments concept-path logits with a feature side channel."""

    def __init__(self, cbm: ConceptBottleneckModel, dropout_p: float = 0.0, num_classes: int = 10) -> None:
        """Create the hybrid model around a trained or trainable CBM."""
        # Wrap an existing CBM with a residual side-channel classifier.
        super().__init__()
        # Store a full CBM so the concept path remains available for metrics and
        # interventions even when the side channel is active.
        self.cbm = cbm
        # This dropout is the assignment-controlled knob for side-channel usage.
        self.side_channel_dropout = nn.Dropout(p=dropout_p)
        # The residual side channel maps image features directly to class logits.
        self.side_channel_head = nn.Linear(
            self.cbm.concept_predictor.backbone.get_feature_dim(),
            num_classes,
        )
        if self.side_channel_head.bias is not None:
            # A zero bias starts the side branch as a feature-dependent residual
            # rather than shifting every class logit immediately.
            nn.init.zeros_(self.side_channel_head.bias)

    def set_side_channel_dropout(self, p: float) -> None:
        """Update the side-channel dropout probability at runtime."""
        # Tests use this to verify the dropout probability can be swept without
        # rebuilding the full model.
        self.side_channel_dropout.p = p

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        """Predict combined class logits and concept logits from images."""
        # Compute shared features once so f(c) and s(x) are aligned.
        features = self.cbm.concept_predictor.extract_features(inputs)
        concept_logits = self.cbm.concept_predictor.concept_head(features)
        cbm_logits = self.cbm.forward_from_concepts(torch.sigmoid(concept_logits))
        # Dropout is applied only to the side channel; the concept path stays
        # intact so the final prediction remains decomposable as f(c) + s(x).
        side_channel_logits = self.side_channel_head(self.side_channel_dropout(features))
        combined_logits = cbm_logits + side_channel_logits
        return combined_logits, concept_logits
