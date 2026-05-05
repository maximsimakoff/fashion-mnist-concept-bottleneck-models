"""Concept intervention analysis for concept bottleneck models."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from config import Config


@torch.no_grad()
def run_concept_interventions(model_cbm: Any, test_loader: DataLoader, device: torch.device) -> dict[str, Any]:
    """Measure how strongly each concept affects CBM predictions when flipped."""
    # This is the central steerability evaluation used by the report.
    config = Config()
    # Accumulators store one intervention score per concept over the full test
    # loader.
    mean_delta = torch.zeros(config.NUM_CONCEPTS, dtype=torch.float32)
    flip_rate = torch.zeros(config.NUM_CONCEPTS, dtype=torch.float32)
    total_examples = 0

    model_cbm.eval()
    for images, _, _ in test_loader:
        images = images.to(device)
        # Start from the model's predicted concepts, then rescore through the
        # label head so the intervention matches deployment-time behavior.
        _, concept_logits = model_cbm(images)
        concept_probabilities = torch.sigmoid(concept_logits)
        original_logits = model_cbm.forward_from_concepts(concept_probabilities)
        original_probabilities = torch.softmax(original_logits, dim=1)
        original_predictions = original_logits.argmax(dim=1)

        batch_size = images.size(0)
        total_examples += batch_size

        for concept_index in range(config.NUM_CONCEPTS):
            flipped_concepts = concept_probabilities.clone()
            # Flip one predicted concept at a time and hold all other concepts
            # fixed to isolate that concept's effect on the label head.
            flipped_concepts[:, concept_index] = 1.0 - flipped_concepts[:, concept_index]
            flipped_logits = model_cbm.forward_from_concepts(flipped_concepts)
            flipped_probabilities = torch.softmax(flipped_logits, dim=1)
            # Mean delta measures total movement in the predicted class
            # probability distribution after the concept flip.
            probability_delta = (flipped_probabilities - original_probabilities).abs().sum(dim=1)
            mean_delta[concept_index] += probability_delta.sum().cpu()
            # Flip rate measures the fraction of examples whose argmax label
            # changes after the concept edit.
            flip_rate[concept_index] += (flipped_logits.argmax(dim=1) != original_predictions).float().sum().cpu()

    if total_examples > 0:
        # Convert accumulated counts into per-sample averages.
        mean_delta /= total_examples
        flip_rate /= total_examples

    # Ranking is descending by effect size, matching the report figure.
    ranking = sorted(range(config.NUM_CONCEPTS), key=lambda index: float(mean_delta[index]), reverse=True)
    return {
        "concept_names": list(config.CONCEPT_NAMES),
        "mean_delta": [float(value) for value in mean_delta.tolist()],
        "flip_rate": [float(value) for value in flip_rate.tolist()],
        "ranking": ranking,
    }
