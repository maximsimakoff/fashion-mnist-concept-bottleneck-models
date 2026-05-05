"""Concept bottleneck model definition."""

from __future__ import annotations

from torch import Tensor, nn

from models.concept_predictor import ConceptPredictor


class ConceptBottleneckModel(nn.Module):
    """Concept bottleneck model with either joint or independent training modes."""

    def __init__(
        self,
        concept_predictor: ConceptPredictor,
        mode: str = "joint",
        num_classes: int = 10,
        num_concepts: int = 8,
    ) -> None:
        """Create a CBM with a concept predictor and concept-only label head."""
        # Build the concept predictor plus label head used for x -> c -> y.
        super().__init__()
        # Explicit mode validation prevents silently mixing the joint and
        # independent training strategies.
        if mode not in {"independent", "joint"}:
            raise ValueError("mode must be 'independent' or 'joint'.")
        self.concept_predictor = concept_predictor
        self.mode = mode
        self._concept_predictor_frozen = False
        # The label head consumes only concept probabilities, not image features.
        self.label_head = nn.Sequential(
            nn.Linear(num_concepts, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, num_classes),
        )

    def freeze_concept_predictor(self) -> None:
        """Freeze all concept predictor parameters for independent CBM training."""
        # Independent CBM training should update only the label head, preserving
        # the concept predictor learned during the first stage.
        for parameter in self.concept_predictor.parameters():
            parameter.requires_grad = False
        self._concept_predictor_frozen = True
        self.concept_predictor.eval()

    def train(self, mode: bool = True) -> "ConceptBottleneckModel":
        """Keep the concept predictor in eval mode once frozen."""
        # Calling model.train() during label-head training should not re-enable
        # dropout or batch-norm updates inside a frozen concept predictor.
        super().train(mode)
        if self._concept_predictor_frozen:
            self.concept_predictor.eval()
        return self

    def forward_from_concepts(self, concepts: Tensor) -> Tensor:
        """Predict label logits from a concept vector."""
        # Intervention analysis uses this path to rescore labels after manually
        # editing concept values.
        return self.label_head(concepts)

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        """Predict label logits and concept logits from images."""
        # First predict concepts from the image, then classify from concepts.
        concept_logits = self.concept_predictor(inputs)
        concept_probabilities = concept_logits.sigmoid()
        # The label head receives only predicted concept probabilities, which
        # enforces the x -> c -> y bottleneck required by the assignment.
        label_logits = self.forward_from_concepts(concept_probabilities)
        return label_logits, concept_logits
