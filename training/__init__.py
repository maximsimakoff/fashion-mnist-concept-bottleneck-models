"""Shared training helpers for the CBM project."""

from __future__ import annotations

import random
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from config import Config
from evaluation.metrics import compute_accuracy, compute_auroc, compute_concept_f1


def set_seed(seed: int) -> None:
    """Set all random seeds used by the project."""
    # Determinism keeps train/validation splits and checkpoint comparisons
    # reproducible across the final audit and report regeneration.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        # Mirror the CPU seed across all CUDA devices when available.
        torch.cuda.manual_seed_all(seed)


def checkpoint_dir(config: Config) -> Path:
    """Create and return the checkpoint directory."""
    # Trainers call this before saving so fresh clones do not need pre-created
    # output directories.
    directory = config.checkpoint_dir()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def report_dir(config: Config) -> Path:
    """Create and return the report figure directory."""
    # Report generation follows the same directory convention as checkpointing.
    directory = config.report_dir()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    epoch: int,
    metrics: dict[str, Any],
) -> None:
    """Save a training checkpoint with the required fields."""
    # Store weights, optimizer state, epoch, and metrics so audits can verify
    # that each model was actually trained and evaluated.
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(path: Path, model: nn.Module, device: torch.device) -> dict[str, Any]:
    """Load a checkpoint into a model and return its full payload."""
    # Returning the payload lets callers inspect saved metrics without a second
    # torch.load call.
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    return checkpoint


def _classification_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    optimizer: Optimizer | None = None,
    description: str = "epoch",
) -> dict[str, float]:
    """Run one baseline-style epoch and collect classification metrics."""
    # Passing an optimizer toggles training; omitting it runs evaluation with the
    # same metric collection path.
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_examples = 0
    all_logits: list[Tensor] = []
    all_labels: list[Tensor] = []

    for images, labels, _ in tqdm(loader, desc=description, leave=False):
        # Baseline batches ignore the concept vector, hence the underscore.
        images = images.to(device)
        labels = labels.to(device)
        if is_training:
            optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        if is_training:
            # Standard supervised update for image-to-label classification.
            loss.backward()
            optimizer.step()
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size
        all_logits.append(logits.detach().cpu())
        all_labels.append(labels.detach().cpu())

    stacked_logits = torch.cat(all_logits, dim=0)
    stacked_labels = torch.cat(all_labels, dim=0)
    # Metrics are computed after the epoch so AUROC sees the full split.
    return {
        "loss": total_loss / max(total_examples, 1),
        "acc": compute_accuracy(stacked_logits, stacked_labels),
        "auroc": compute_auroc(stacked_logits, stacked_labels, num_classes),
    }


def _concept_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optimizer | None = None,
    description: str = "epoch",
) -> dict[str, Any]:
    """Run one concept-prediction epoch and collect F1 metrics."""
    # This mirrors classification training but targets the eight binary concepts
    # instead of the ten Fashion-MNIST class labels.
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_examples = 0
    all_logits: list[Tensor] = []
    all_targets: list[Tensor] = []

    for images, _, concepts in tqdm(loader, desc=description, leave=False):
        # Class labels are ignored here because this head learns x -> c only.
        images = images.to(device)
        concepts = concepts.to(device)
        if is_training:
            optimizer.zero_grad(set_to_none=True)
        concept_logits = model(images)
        loss = criterion(concept_logits, concepts)
        if is_training:
            # BCEWithLogitsLoss trains all concept heads jointly.
            loss.backward()
            optimizer.step()
        batch_size = concepts.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size
        all_logits.append(concept_logits.detach().cpu())
        all_targets.append(concepts.detach().cpu())

    stacked_logits = torch.cat(all_logits, dim=0)
    stacked_targets = torch.cat(all_targets, dim=0)
    # F1 is reported per concept and as a macro average for the assignment.
    concept_f1 = compute_concept_f1(stacked_logits, stacked_targets)
    return {
        "loss": total_loss / max(total_examples, 1),
        "concept_f1": concept_f1,
    }


def _cbm_epoch(
    model: nn.Module,
    loader: DataLoader,
    label_criterion: nn.Module,
    concept_criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    concept_lambda: float,
    optimizer: Optimizer | None = None,
    description: str = "epoch",
) -> dict[str, Any]:
    """Run one CBM or hybrid epoch and collect label and concept metrics."""
    # Shared CBM loop supports both pure bottleneck models and HybridCBM because
    # both return (label_logits, concept_logits).
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_label_loss = 0.0
    total_concept_loss = 0.0
    total_examples = 0
    all_logits: list[Tensor] = []
    all_labels: list[Tensor] = []
    all_concept_logits: list[Tensor] = []
    all_concepts: list[Tensor] = []

    for images, labels, concepts in tqdm(loader, desc=description, leave=False):
        # CBM-style models need both class labels and concept targets.
        images = images.to(device)
        labels = labels.to(device)
        concepts = concepts.to(device)
        if is_training:
            optimizer.zero_grad(set_to_none=True)
        label_logits, concept_logits = model(images)
        label_loss = label_criterion(label_logits, labels)
        concept_loss = concept_criterion(concept_logits, concepts)
        # concept_lambda switches between pure label-head training for the
        # independent CBM and joint concept-label training for joint/hybrid runs.
        loss = label_loss + (concept_lambda * concept_loss)
        if is_training:
            # The optimizer may cover all parameters or just the label head,
            # depending on the model/training mode configured by the caller.
            loss.backward()
            optimizer.step()
        batch_size = labels.size(0)
        total_examples += batch_size
        total_loss += loss.item() * batch_size
        total_label_loss += label_loss.item() * batch_size
        total_concept_loss += concept_loss.item() * batch_size
        all_logits.append(label_logits.detach().cpu())
        all_labels.append(labels.detach().cpu())
        all_concept_logits.append(concept_logits.detach().cpu())
        all_concepts.append(concepts.detach().cpu())

    stacked_logits = torch.cat(all_logits, dim=0)
    stacked_labels = torch.cat(all_labels, dim=0)
    stacked_concept_logits = torch.cat(all_concept_logits, dim=0)
    stacked_concepts = torch.cat(all_concepts, dim=0)
    # Return label metrics and concept metrics together for unified reporting.
    return {
        "loss": total_loss / max(total_examples, 1),
        "label_loss": total_label_loss / max(total_examples, 1),
        "concept_loss": total_concept_loss / max(total_examples, 1),
        "acc": compute_accuracy(stacked_logits, stacked_labels),
        "auroc": compute_auroc(stacked_logits, stacked_labels, num_classes),
        "concept_f1": compute_concept_f1(stacked_concept_logits, stacked_concepts),
    }


def maybe_update_best(
    metric_value: float,
    best_metric: float,
    model: nn.Module,
) -> tuple[float, dict[str, Tensor]]:
    """Return the best metric and the corresponding model state."""
    # This helper is available for experiments that want an in-memory best state
    # rather than writing a checkpoint immediately.
    if metric_value >= best_metric:
        return metric_value, deepcopy(model.state_dict())
    return best_metric, {}
