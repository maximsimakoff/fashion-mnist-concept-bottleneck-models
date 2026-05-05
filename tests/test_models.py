"""Tests for all model architectures."""

from __future__ import annotations

import torch

from models.backbone import SmallCNN
from models.baseline import BaselineClassifier
from models.cbm import ConceptBottleneckModel
from models.concept_predictor import ConceptPredictor
from models.hybrid_cbm import HybridCBM


def test_backbone_output_shape() -> None:
    """Backbone should emit 256-dimensional features."""
    # The shared feature dimension is consumed by all downstream heads.
    model = SmallCNN()
    inputs = torch.randn(4, 1, 28, 28)
    assert model(inputs).shape == (4, 256)


def test_baseline_output_shape() -> None:
    """Baseline classifier should emit class logits."""
    # Fashion-MNIST has 10 classes, so the baseline head must return 10 logits.
    model = BaselineClassifier()
    inputs = torch.randn(4, 1, 28, 28)
    assert model(inputs).shape == (4, 10)


def test_concept_predictor_output_shape() -> None:
    """Concept predictor should emit eight concept logits."""
    # The assignment concept bottleneck contains exactly eight binary concepts.
    model = ConceptPredictor()
    inputs = torch.randn(4, 1, 28, 28)
    assert model(inputs).shape == (4, 8)


def test_cbm_output_shapes() -> None:
    """CBM should emit class and concept logits."""
    # CBM forward returns both prediction targets needed for joint training.
    model = ConceptBottleneckModel(ConceptPredictor())
    inputs = torch.randn(4, 1, 28, 28)
    label_logits, concept_logits = model(inputs)
    assert label_logits.shape == (4, 10)
    assert concept_logits.shape == (4, 8)


def test_cbm_forward_from_concepts() -> None:
    """CBM should score labels directly from concept vectors."""
    # Intervention analysis relies on this method to bypass image features after
    # concept edits.
    model = ConceptBottleneckModel(ConceptPredictor())
    concepts = torch.rand(4, 8)
    assert model.forward_from_concepts(concepts).shape == (4, 10)


def test_hybrid_output_shapes() -> None:
    """Hybrid CBM should emit combined class and concept logits."""
    # Hybrid predictions still expose concept logits so concept quality remains
    # measurable even with a side channel.
    model = HybridCBM(ConceptBottleneckModel(ConceptPredictor()))
    inputs = torch.randn(4, 1, 28, 28)
    combined_logits, concept_logits = model(inputs)
    assert combined_logits.shape == (4, 10)
    assert concept_logits.shape == (4, 8)


def test_hybrid_dropout_effect() -> None:
    """Dropout p=1.0 should zero the side-channel contribution during training."""
    # With p=1.0 and zero side-head bias, the side branch contributes exactly no
    # logits during training.
    hybrid = HybridCBM(ConceptBottleneckModel(ConceptPredictor()), dropout_p=1.0)
    hybrid.train()
    inputs = torch.randn(4, 1, 28, 28)
    features = hybrid.cbm.concept_predictor.extract_features(inputs)
    side_logits = hybrid.side_channel_head(hybrid.side_channel_dropout(features))
    assert torch.allclose(side_logits, torch.zeros_like(side_logits), atol=1e-6)


def test_set_dropout_runtime() -> None:
    """Runtime dropout updates should take effect immediately."""
    # Runtime updates support dropout sweeps without reconstructing the module.
    hybrid = HybridCBM(ConceptBottleneckModel(ConceptPredictor()), dropout_p=0.0)
    hybrid.set_side_channel_dropout(0.7)
    assert hybrid.side_channel_dropout.p == 0.7
