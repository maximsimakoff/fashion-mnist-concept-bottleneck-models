"""Model exports for the CBM project."""

# Re-export model classes from one package-level namespace for cleaner imports
# in tests, training scripts, and notebooks.
from .backbone import SmallCNN
from .baseline import BaselineClassifier
from .cbm import ConceptBottleneckModel
from .concept_predictor import ConceptPredictor
from .hybrid_cbm import HybridCBM

__all__ = [
    # __all__ documents the public model API for this project.
    "BaselineClassifier",
    "ConceptBottleneckModel",
    "ConceptPredictor",
    "HybridCBM",
    "SmallCNN",
]
