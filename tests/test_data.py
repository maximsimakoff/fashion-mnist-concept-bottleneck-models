"""Tests for dataset construction and concept mappings."""

from __future__ import annotations

import torch

from config import Config
from data.dataset import FashionMNISTWithConcepts, compute_concept_weights, get_dataloaders


def test_dataset_length() -> None:
    """Train and validation splits should cover the full official train set."""
    # With no subset limits, the deterministic 80/20 split should preserve all
    # 60,000 official Fashion-MNIST training examples.
    config = Config(NUM_WORKERS=0)
    train_loader, val_loader, _ = get_dataloaders(config)
    assert len(train_loader.dataset) + len(val_loader.dataset) == 60_000


def test_concept_vector_shape() -> None:
    """Concept vectors should be float32 tensors with shape (8,)."""
    # Every sample must return exactly one binary target per configured concept.
    config = Config()
    dataset = FashionMNISTWithConcepts(config.DATA_DIR, train=True, config=config)
    _, _, concept_vector = dataset[0]
    assert concept_vector.shape == (8,)
    assert concept_vector.dtype == torch.float32


def test_concept_correctness() -> None:
    """Sandal should be footwear but not closed footwear."""
    # Label 5 is Sandal in Fashion-MNIST, making it a focused regression test for
    # the footwear/open-footwear concept mapping.
    config = Config()
    dataset = FashionMNISTWithConcepts(config.DATA_DIR, train=True, config=config)
    sandal_index = next(index for index, label in enumerate(dataset.dataset.targets) if int(label) == 5)
    _, _, concept_vector = dataset[sandal_index]
    assert concept_vector[0].item() == 1.0
    assert concept_vector[1].item() == 0.0


def test_concept_weights_shape() -> None:
    """Concept loss weights should match the eight concepts."""
    # BCEWithLogitsLoss expects one positive weight per concept output.
    config = Config(NUM_WORKERS=0)
    train_loader, _, _ = get_dataloaders(config)
    weights = compute_concept_weights(train_loader.dataset)
    assert weights.shape == (8,)


def test_no_label_leakage() -> None:
    """Concept vectors should not uniquely identify every class."""
    # The concept set should be interpretable but not a one-hot encoding of the
    # original class label.
    config = Config()
    vectors = []
    for label in range(config.NUM_CLASSES):
        # Pull one representative example per class to compare concept patterns.
        dataset = FashionMNISTWithConcepts(config.DATA_DIR, train=True, config=config)
        index = next(idx for idx, target in enumerate(dataset.dataset.targets) if int(target) == label)
        _, _, concept_vector = dataset[index]
        vectors.append(tuple(concept_vector.tolist()))
    assert len(set(vectors)) < config.NUM_CLASSES
