"""Smoke tests for training entrypoints."""

from __future__ import annotations

import torch

from config import Config
from training.train_baseline import train_baseline
from training.train_cbm import train_cbm
from training.train_concept_predictor import train_concept_predictor
from training.train_hybrid import run_dropout_sweep


def _tiny_config() -> Config:
    """Build a tiny deterministic config for fast training tests."""
    # Smoke tests intentionally train on tiny subsets and write to test_runs so
    # they do not overwrite final submission checkpoints.
    return Config(
        BATCH_SIZE=32,
        NUM_WORKERS=0,
        NUM_EPOCHS_BACKBONE=1,
        NUM_EPOCHS_CBM_HEAD=2,
        NUM_EPOCHS_HYBRID=1,
        TRAIN_SUBSET_SIZE=96,
        VAL_SUBSET_SIZE=64,
        TEST_SUBSET_SIZE=64,
        CHECKPOINT_DIR="./checkpoints/test_runs",
    )


def test_baseline_trains_one_epoch() -> None:
    """Baseline training should complete and produce a numeric loss."""
    # This verifies the baseline entrypoint, optimizer, and metric history run
    # end-to-end on a minimal subset.
    history = train_baseline(_tiny_config())
    assert len(history["train_loss"]) == 1
    assert torch.isfinite(torch.tensor(history["train_loss"][0]))


def test_cbm_joint_trains() -> None:
    """Joint CBM training should run for two epochs and return a history dict."""
    # Joint mode should produce validation AUROC for every tiny training epoch.
    history = train_cbm(_tiny_config(), mode="joint")
    assert len(history["val_auroc"]) == 2
    assert "model" in history


def test_cbm_independent_trains() -> None:
    """Independent CBM training should leave the frozen concept backbone unchanged."""
    # First train a tiny concept predictor, then verify independent CBM training
    # does not update its frozen backbone weights.
    config = _tiny_config()
    concept_history = train_concept_predictor(config)
    baseline_backbone_state = {
        key: value.detach().clone()
        for key, value in concept_history["model"].backbone.state_dict().items()
    }
    history = train_cbm(config, mode="independent")
    trained_backbone_state = history["model"].concept_predictor.backbone.state_dict()
    for key, tensor in baseline_backbone_state.items():
        # Every frozen tensor should match exactly after label-head training.
        assert torch.equal(tensor, trained_backbone_state[key])


def test_hybrid_sweep_returns_dict() -> None:
    """Hybrid sweep should produce one metrics dict per configured dropout value."""
    # The dropout sweep must cover every configured p value and expose the
    # metrics consumed by report generation.
    config = _tiny_config()
    results = run_dropout_sweep(config)
    assert set(results.keys()) == set(config.DROPOUT_VALUES)
    for dropout_p in config.DROPOUT_VALUES:
        assert {"accuracy", "auroc", "concept_f1"} <= set(results[dropout_p].keys())
