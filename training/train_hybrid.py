"""Train the hybrid concept bottleneck model."""

from __future__ import annotations

import argparse
import json

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from config import Config
from data.dataset import compute_concept_weights, get_dataloaders
from models.cbm import ConceptBottleneckModel
from models.concept_predictor import ConceptPredictor
from models.hybrid_cbm import HybridCBM
from training import _cbm_epoch, checkpoint_dir, load_checkpoint, save_checkpoint, set_seed
from training.train_cbm import train_cbm


def train_hybrid(config: Config, dropout_p: float = 0.0) -> dict[str, object]:
    """Train one hybrid CBM instance for a specific dropout probability."""
    # Hybrid training starts from the joint CBM checkpoint and adds a residual
    # side-channel head with the requested dropout probability.
    set_seed(config.SEED)
    device = torch.device(config.DEVICE)
    train_loader, val_loader, test_loader = get_dataloaders(config)
    joint_checkpoint_path = checkpoint_dir(config) / "cbm_joint.pt"
    if not joint_checkpoint_path.exists():
        # Ensure the concept path exists before adding the hybrid residual path.
        train_cbm(config, mode="joint")

    # Recreate the joint CBM architecture, then load its learned concept path
    # and label head before wrapping it in HybridCBM.
    cbm = ConceptBottleneckModel(
        concept_predictor=ConceptPredictor(num_concepts=config.NUM_CONCEPTS),
        mode="joint",
        num_classes=config.NUM_CLASSES,
        num_concepts=config.NUM_CONCEPTS,
    )
    load_checkpoint(joint_checkpoint_path, cbm, device)
    model = HybridCBM(cbm=cbm, dropout_p=dropout_p, num_classes=config.NUM_CLASSES).to(device)
    optimizer = AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(config.NUM_EPOCHS_HYBRID, 1))
    label_criterion = nn.CrossEntropyLoss()
    pos_weight = compute_concept_weights(train_loader.dataset).to(device)
    # Keep concept supervision active so the concept path remains reportable
    # while the side channel learns.
    concept_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Track validation metrics for checkpoint selection and final reporting.
    history: dict[str, object] = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_auroc": [],
        "val_concept_macro_f1": [],
    }
    best_metric = float("-inf")
    best_epoch = 0
    checkpoint_path = checkpoint_dir(config) / f"hybrid_dp{dropout_p}.pt"

    for epoch in range(1, config.NUM_EPOCHS_HYBRID + 1):
        # concept_lambda=1.0 preserves concept learning while optimizing label
        # accuracy through the combined f(c) + s(x) logits.
        train_metrics = _cbm_epoch(
            model,
            train_loader,
            label_criterion,
            concept_criterion,
            device,
            config.NUM_CLASSES,
            concept_lambda=1.0,
            optimizer=optimizer,
            description=f"hybrid {dropout_p} train {epoch}",
        )
        val_metrics = _cbm_epoch(
            model,
            val_loader,
            label_criterion,
            concept_criterion,
            device,
            config.NUM_CLASSES,
            concept_lambda=1.0,
            description=f"hybrid {dropout_p} val {epoch}",
        )
        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["acc"])
        history["val_auroc"].append(val_metrics["auroc"])
        history["val_concept_macro_f1"].append(val_metrics["concept_f1"]["macro"])
        # Save the best dropout-specific hybrid model by validation AUROC.
        if val_metrics["auroc"] >= best_metric:
            best_metric = val_metrics["auroc"]
            best_epoch = epoch
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                epoch,
                {
                    "dropout_p": dropout_p,
                    "val_acc": val_metrics["acc"],
                    "val_auroc": val_metrics["auroc"],
                    "val_concept_macro_f1": val_metrics["concept_f1"]["macro"],
                },
            )
        scheduler.step()

    # Test only the validation-best checkpoint for this dropout probability.
    load_checkpoint(checkpoint_path, model, device)
    test_metrics = _cbm_epoch(
        model,
        test_loader,
        label_criterion,
        concept_criterion,
        device,
        config.NUM_CLASSES,
        concept_lambda=1.0,
        description=f"hybrid {dropout_p} test",
    )
    # Include dropout_p in metrics so sweep outputs remain self-describing.
    save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        best_epoch,
        {
            "dropout_p": dropout_p,
            "val_acc": history["val_acc"][best_epoch - 1],
            "val_auroc": history["val_auroc"][best_epoch - 1],
            "val_concept_macro_f1": history["val_concept_macro_f1"][best_epoch - 1],
            "test_acc": test_metrics["acc"],
            "test_auroc": test_metrics["auroc"],
            "test_concept_macro_f1": test_metrics["concept_f1"]["macro"],
        },
    )
    history["test_acc"] = test_metrics["acc"]
    history["test_auroc"] = test_metrics["auroc"]
    history["test_concept_macro_f1"] = test_metrics["concept_f1"]["macro"]
    history["model"] = model
    history["checkpoint_path"] = checkpoint_path
    return history


def run_dropout_sweep(config: Config) -> dict[float, dict[str, float]]:
    """Train one hybrid model per configured dropout value and collect test metrics."""
    # The sweep is the assignment-required experiment over all configured
    # side-channel dropout probabilities.
    results: dict[float, dict[str, float]] = {}
    joint_checkpoint_path = checkpoint_dir(config) / "cbm_joint.pt"
    if not joint_checkpoint_path.exists():
        # All dropout runs share the same starting joint CBM checkpoint.
        train_cbm(config, mode="joint")

    for dropout_p in config.DROPOUT_VALUES:
        # Train/evaluate a separate hybrid checkpoint for each dropout setting.
        history = train_hybrid(config, dropout_p=dropout_p)
        results[dropout_p] = {
            "accuracy": float(history["test_acc"]),
            "auroc": float(history["test_auroc"]),
            "concept_f1": float(history["test_concept_macro_f1"]),
        }

    summary_path = checkpoint_dir(config) / "hybrid_sweep_results.json"
    # Write a compact JSON summary for report generation.
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    """Run hybrid training from the command line."""
    # Single-dropout CLI entrypoint complements the full sweep module.
    parser = argparse.ArgumentParser()
    parser.add_argument("--dropout", type=float, default=0.0)
    args = parser.parse_args()
    train_hybrid(Config(), dropout_p=args.dropout)


if __name__ == "__main__":
    main()
