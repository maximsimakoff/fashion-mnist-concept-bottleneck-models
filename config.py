"""Project configuration for the Fashion-MNIST CBM experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass(slots=True)
class Config:
    """Central configuration dataclass for all experiments."""

    # Defaults are chosen for the final full-size Fashion-MNIST runs. Tests can
    # override these values with tiny subsets and shorter schedules.
    DATASET: str = "FashionMNIST"
    DATA_DIR: str = "./data/raw"
    BATCH_SIZE: int = 128
    NUM_WORKERS: int = 2
    NUM_EPOCHS_BACKBONE: int = 30
    NUM_EPOCHS_CBM_HEAD: int = 20
    NUM_EPOCHS_HYBRID: int = 30
    LR: float = 1e-3
    WEIGHT_DECAY: float = 1e-4
    DEVICE: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    SEED: int = 42
    DROPOUT_VALUES: list[float] = field(default_factory=lambda: [0.0, 0.1, 0.3, 0.5, 0.7, 0.9])
    NUM_CLASSES: int = 10
    NUM_CONCEPTS: int = 8
    # Concepts are ordered once here so dataset labels, model outputs, metrics,
    # and intervention rankings all refer to the same bottleneck dimensions.
    CONCEPT_NAMES: list[str] = field(
        default_factory=lambda: [
            "is_footwear",
            "is_closed_footwear",
            "is_footwear_or_bag",
            "has_sleeves",
            "has_collar",
            "is_long_garment",
            "is_outerwear_layer",
            "is_legwear_or_footwear",
        ]
    )
    # Fashion-MNIST concepts are deterministic class-derived attributes. These
    # mappings are the source of truth used by the dataset wrapper.
    CONCEPT_POSITIVE_CLASSES: dict[str, list[int]] = field(
        default_factory=lambda: {
            "is_footwear": [5, 7, 9],
            "is_closed_footwear": [7, 9],
            "is_footwear_or_bag": [5, 7, 8, 9],
            "has_sleeves": [0, 2, 3, 4, 6],
            "has_collar": [4, 6],
            "is_long_garment": [3, 4],
            "is_outerwear_layer": [2, 4],
            "is_legwear_or_footwear": [1, 5, 7, 9],
        }
    )
    TRAIN_SUBSET_SIZE: int | None = None
    VAL_SUBSET_SIZE: int | None = None
    TEST_SUBSET_SIZE: int | None = None
    CHECKPOINT_DIR: str = "./checkpoints"
    REPORT_DIR: str = "./report/figures"

    def data_dir(self) -> Path:
        """Return the configured raw dataset directory."""
        # Convert late so callers can still pass string paths in simple configs.
        return Path(self.DATA_DIR)

    def checkpoint_dir(self) -> Path:
        """Return the configured checkpoint directory."""
        # Centralize checkpoint path resolution for trainers and report scripts.
        return Path(self.CHECKPOINT_DIR)

    def report_dir(self) -> Path:
        """Return the configured report figure directory."""
        # Keep figure output location configurable for dry runs and submission.
        return Path(self.REPORT_DIR)
