"""Metric helpers for classification and concepts."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize


def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute multiclass accuracy from logits and integer labels."""
    # Accuracy uses argmax over raw logits; softmax is unnecessary for ranking.
    predictions = logits.argmax(dim=1)
    return float((predictions == labels).float().mean().item())


def compute_auroc(logits: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float:
    """Compute macro one-vs-rest AUROC from multiclass logits."""
    # AUROC needs probabilities for each one-vs-rest class comparison.
    probabilities = torch.softmax(logits, dim=1).detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    try:
        return float(
            roc_auc_score(
                labels_np,
                probabilities,
                labels=list(range(num_classes)),
                multi_class="ovr",
                average="macro",
            )
        )
    except ValueError:
        # Very small smoke-test subsets may omit a class. In that case compute
        # AUROC only for classes with both positive and negative examples.
        label_matrix = label_binarize(labels_np, classes=list(range(num_classes)))
        per_class_scores: list[float] = []
        for class_index in range(num_classes):
            class_targets = label_matrix[:, class_index]
            if np.unique(class_targets).size < 2:
                # sklearn cannot score AUROC for a one-class target vector.
                continue
            per_class_scores.append(float(roc_auc_score(class_targets, probabilities[:, class_index])))
        if not per_class_scores:
            return 0.0
        return float(np.mean(per_class_scores))


def compute_concept_f1(concept_logits: torch.Tensor, concept_targets: torch.Tensor) -> dict[str, Any]:
    """Compute per-concept and macro F1 from concept logits."""
    # Concept logits are thresholded at 0.5 after sigmoid because every concept
    # is a separate binary prediction.
    probabilities = torch.sigmoid(concept_logits).detach().cpu().numpy()
    targets = concept_targets.detach().cpu().numpy().astype(int)
    predictions = (probabilities >= 0.5).astype(int)
    # Return both granular per-concept scores and the macro average required by
    # the assignment checklist.
    per_concept = [
        float(f1_score(targets[:, index], predictions[:, index], zero_division=0))
        for index in range(targets.shape[1])
    ]
    return {
        "per_concept": per_concept,
        "macro": float(np.mean(per_concept)),
    }
