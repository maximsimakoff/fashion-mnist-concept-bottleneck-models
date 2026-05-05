"""Tests for concept intervention analysis."""

from __future__ import annotations

import torch

from config import Config
from data.dataset import get_dataloaders
from evaluation.interventions import run_concept_interventions
from models.cbm import ConceptBottleneckModel
from models.concept_predictor import ConceptPredictor


def _test_result() -> dict[str, object]:
    """Build a small intervention result for repeated assertions."""
    # Use a tiny test subset so intervention tests validate structure quickly
    # without depending on final trained checkpoints.
    config = Config(BATCH_SIZE=16, NUM_WORKERS=0, TEST_SUBSET_SIZE=32)
    _, _, test_loader = get_dataloaders(config)
    model = ConceptBottleneckModel(ConceptPredictor())
    return run_concept_interventions(model, test_loader, torch.device("cpu"))


def test_intervention_keys() -> None:
    """Intervention output should expose the required keys."""
    # Report generation expects this exact JSON-like schema.
    result = _test_result()
    assert {"concept_names", "mean_delta", "flip_rate", "ranking"} <= set(result.keys())


def test_mean_delta_length() -> None:
    """Intervention output should contain eight deltas."""
    # There should be one mean-delta value per configured concept.
    result = _test_result()
    assert len(result["mean_delta"]) == 8


def test_ranking_is_sorted() -> None:
    """Intervention ranking should be sorted by descending mean delta."""
    # The first ranked concept should be at least as influential as the second.
    result = _test_result()
    ranking = result["ranking"]
    mean_delta = result["mean_delta"]
    assert mean_delta[ranking[0]] >= mean_delta[ranking[1]]


def test_flip_rate_bounds() -> None:
    """Flip rates should be valid probabilities."""
    # Flip rate is a fraction of examples, so every value must lie in [0, 1].
    result = _test_result()
    assert all(0.0 <= value <= 1.0 for value in result["flip_rate"])
