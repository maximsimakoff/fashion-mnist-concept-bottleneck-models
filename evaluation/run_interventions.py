"""Command-line runner for CBM concept interventions."""

from __future__ import annotations

import json

import torch

from config import Config
from data.dataset import get_dataloaders
from evaluation.interventions import run_concept_interventions
from models.cbm import ConceptBottleneckModel
from models.concept_predictor import ConceptPredictor
from training import checkpoint_dir, load_checkpoint


def main() -> None:
    """Load the joint CBM checkpoint, run interventions, and save the results."""
    # This entrypoint regenerates the JSON artifact consumed by report figures.
    config = Config()
    device = torch.device(config.DEVICE)
    # Interventions are part of the evaluation pipeline, so they run on the
    # held-out test loader rather than train or validation data.
    _, _, test_loader = get_dataloaders(config)
    # Recreate the joint CBM architecture before loading saved weights.
    model = ConceptBottleneckModel(
        concept_predictor=ConceptPredictor(num_concepts=config.NUM_CONCEPTS),
        mode="joint",
        num_classes=config.NUM_CLASSES,
        num_concepts=config.NUM_CONCEPTS,
    ).to(device)
    checkpoint_path = checkpoint_dir(config) / "cbm_joint.pt"
    if checkpoint_path.exists():
        # If the final checkpoint is available, use trained weights; otherwise
        # the function can still run for smoke tests with random weights.
        load_checkpoint(checkpoint_path, model, device)
    results = run_concept_interventions(model, test_loader, device)
    output_path = checkpoint_dir(config) / "cbm_interventions.json"
    # Store JSON so report generation and audit scripts can reuse the exact
    # intervention ranking without recomputing it.
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
