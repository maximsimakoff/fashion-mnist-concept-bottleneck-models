"""Train the baseline Fashion-MNIST classifier."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from config import Config
from data.dataset import get_dataloaders
from models.baseline import BaselineClassifier
from training import _classification_epoch, checkpoint_dir, load_checkpoint, save_checkpoint, set_seed


def train_baseline(config: Config) -> dict[str, object]:
    """Train the baseline classifier and return its history."""
    # The baseline is the direct x -> y reference model used to quantify the
    # accuracy cost of the concept bottleneck.
    set_seed(config.SEED)
    device = torch.device(config.DEVICE)
    train_loader, val_loader, test_loader = get_dataloaders(config)
    model = BaselineClassifier(num_classes=config.NUM_CLASSES).to(device)
    optimizer = AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(config.NUM_EPOCHS_BACKBONE, 1))
    criterion = nn.CrossEntropyLoss()

    # History mirrors the values saved in the best checkpoint for report plots
    # and final sanity checks.
    history: dict[str, object] = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_auroc": [],
    }
    best_metric = float("-inf")
    best_epoch = 0
    checkpoint_path = checkpoint_dir(config) / "baseline.pt"

    for epoch in range(1, config.NUM_EPOCHS_BACKBONE + 1):
        # Train for one epoch, then evaluate on validation before deciding
        # whether to replace the saved checkpoint.
        train_metrics = _classification_epoch(
            model,
            train_loader,
            criterion,
            device,
            config.NUM_CLASSES,
            optimizer=optimizer,
            description=f"baseline train {epoch}",
        )
        val_metrics = _classification_epoch(
            model,
            val_loader,
            criterion,
            device,
            config.NUM_CLASSES,
            description=f"baseline val {epoch}",
        )
        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["acc"])
        history["val_auroc"].append(val_metrics["auroc"])
        # AUROC is the checkpoint-selection metric because it is less sensitive
        # to class threshold calibration than accuracy.
        if val_metrics["auroc"] >= best_metric:
            best_metric = val_metrics["auroc"]
            best_epoch = epoch
            save_checkpoint(checkpoint_path, model, optimizer, epoch, val_metrics)
        scheduler.step()

    # Reload the best validation checkpoint before measuring final test metrics.
    load_checkpoint(checkpoint_path, model, device)
    test_metrics = _classification_epoch(
        model,
        test_loader,
        criterion,
        device,
        config.NUM_CLASSES,
        description="baseline test",
    )
    # Save final test metrics into the same checkpoint payload used by audits.
    save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        best_epoch,
        {
            "val_acc": history["val_acc"][best_epoch - 1],
            "val_auroc": history["val_auroc"][best_epoch - 1],
            "test_acc": test_metrics["acc"],
            "test_auroc": test_metrics["auroc"],
        },
    )
    history["test_acc"] = test_metrics["acc"]
    history["test_auroc"] = test_metrics["auroc"]
    history["model"] = model
    history["checkpoint_path"] = checkpoint_path
    return history


def main() -> None:
    """Run baseline training from the command line."""
    # CLI entrypoint uses the full default configuration.
    train_baseline(Config())


if __name__ == "__main__":
    main()
