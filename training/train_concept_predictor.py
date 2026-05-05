"""Train the Fashion-MNIST concept predictor."""

from __future__ import annotations

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from config import Config
from data.dataset import compute_concept_weights, get_dataloaders
from models.concept_predictor import ConceptPredictor
from training import _concept_epoch, checkpoint_dir, load_checkpoint, save_checkpoint, set_seed


def train_concept_predictor(config: Config) -> dict[str, object]:
    """Train the concept predictor and return its history."""
    # This first-stage model learns x -> c and is reused by independent CBM
    # training as the frozen concept backbone.
    set_seed(config.SEED)
    device = torch.device(config.DEVICE)
    train_loader, val_loader, test_loader = get_dataloaders(config)
    model = ConceptPredictor(num_concepts=config.NUM_CONCEPTS).to(device)
    pos_weight = compute_concept_weights(train_loader.dataset).to(device)
    # Positive weights counter concept imbalance while keeping each concept as
    # an independent binary target.
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(config.NUM_EPOCHS_BACKBONE, 1))

    # Store both macro and per-concept F1 so the final report can identify weak
    # concepts such as has_collar.
    history: dict[str, object] = {
        "train_loss": [],
        "val_loss": [],
        "val_macro_f1": [],
        "val_per_concept_f1": [],
    }
    best_metric = float("-inf")
    best_epoch = 0
    checkpoint_path = checkpoint_dir(config) / "concept_predictor.pt"

    for epoch in range(1, config.NUM_EPOCHS_BACKBONE + 1):
        # Concept training and validation use the same BCE/F1 loop, with the
        # optimizer omitted for validation.
        train_metrics = _concept_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            description=f"concept train {epoch}",
        )
        val_metrics = _concept_epoch(
            model,
            val_loader,
            criterion,
            device,
            description=f"concept val {epoch}",
        )
        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_macro_f1"].append(val_metrics["concept_f1"]["macro"])
        history["val_per_concept_f1"].append(val_metrics["concept_f1"]["per_concept"])
        # Save the highest macro-F1 concept predictor for downstream CBMs.
        if val_metrics["concept_f1"]["macro"] >= best_metric:
            best_metric = val_metrics["concept_f1"]["macro"]
            best_epoch = epoch
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                epoch,
                {
                    "val_macro_f1": val_metrics["concept_f1"]["macro"],
                    "val_per_concept_f1": val_metrics["concept_f1"]["per_concept"],
                },
            )
        scheduler.step()

    # Evaluate the best concept checkpoint on the held-out test set.
    load_checkpoint(checkpoint_path, model, device)
    test_metrics = _concept_epoch(
        model,
        test_loader,
        criterion,
        device,
        description="concept test",
    )
    # Persist test macro/per-concept F1 directly in the checkpoint for audits.
    save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        best_epoch,
        {
            "val_macro_f1": history["val_macro_f1"][best_epoch - 1],
            "val_per_concept_f1": history["val_per_concept_f1"][best_epoch - 1],
            "test_macro_f1": test_metrics["concept_f1"]["macro"],
            "test_per_concept_f1": test_metrics["concept_f1"]["per_concept"],
        },
    )
    history["test_macro_f1"] = test_metrics["concept_f1"]["macro"]
    history["test_per_concept_f1"] = test_metrics["concept_f1"]["per_concept"]
    history["model"] = model
    history["checkpoint_path"] = checkpoint_path
    return history


def main() -> None:
    """Run concept predictor training from the command line."""
    # CLI entrypoint trains the full concept predictor under default settings.
    train_concept_predictor(Config())


if __name__ == "__main__":
    main()
