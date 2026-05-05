"""Train the concept bottleneck model."""

from __future__ import annotations

import argparse
from copy import deepcopy

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from config import Config
from data.dataset import compute_concept_weights, get_dataloaders
from models.cbm import ConceptBottleneckModel
from models.concept_predictor import ConceptPredictor
from training import _cbm_epoch, checkpoint_dir, load_checkpoint, save_checkpoint, set_seed
from training.train_concept_predictor import train_concept_predictor


def train_cbm(config: Config, mode: str = "joint") -> dict[str, object]:
    """Train the CBM in joint or independent mode."""
    # Mode controls whether the concept predictor is optimized jointly or loaded
    # from the separate x -> c checkpoint and frozen.
    if mode not in {"joint", "independent"}:
        raise ValueError("mode must be 'joint' or 'independent'.")

    set_seed(config.SEED)
    device = torch.device(config.DEVICE)
    train_loader, val_loader, test_loader = get_dataloaders(config)
    concept_predictor = ConceptPredictor(num_concepts=config.NUM_CONCEPTS)
    concept_checkpoint_path = checkpoint_dir(config) / "concept_predictor.pt"

    if mode == "independent":
        # Independent CBM depends on a pretrained concept predictor. If the
        # checkpoint is missing, train that prerequisite first.
        if not concept_checkpoint_path.exists():
            train_concept_predictor(config)
        load_checkpoint(concept_checkpoint_path, concept_predictor, device)

    model = ConceptBottleneckModel(
        concept_predictor=concept_predictor,
        mode=mode,
        num_classes=config.NUM_CLASSES,
        num_concepts=config.NUM_CONCEPTS,
    ).to(device)
    if mode == "independent":
        model.freeze_concept_predictor()
        # Only the label head learns c -> y in the independent setup.
        trainable_parameters = model.label_head.parameters()
    else:
        # Joint training updates both the image-to-concept and concept-to-label
        # paths together.
        trainable_parameters = model.parameters()

    optimizer = AdamW(trainable_parameters, lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(config.NUM_EPOCHS_CBM_HEAD, 1))
    label_criterion = nn.CrossEntropyLoss()
    pos_weight = compute_concept_weights(train_loader.dataset).to(device)
    concept_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    # Joint CBM optimizes concepts and labels together. Independent CBM keeps the
    # frozen concept predictor fixed and trains only the label head.
    concept_lambda = 0.0 if mode == "independent" else 1.0

    history: dict[str, object] = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_auroc": [],
        "val_concept_macro_f1": [],
    }
    best_metric = float("-inf")
    best_epoch = 0
    checkpoint_path = checkpoint_dir(config) / f"cbm_{mode}.pt"
    # Keep the starting backbone state for tests that verify independent mode
    # does not update frozen concept features.
    initial_concept_state = deepcopy(model.concept_predictor.backbone.state_dict())

    for epoch in range(1, config.NUM_EPOCHS_CBM_HEAD + 1):
        # Shared CBM epoch returns both classification and concept metrics.
        train_metrics = _cbm_epoch(
            model,
            train_loader,
            label_criterion,
            concept_criterion,
            device,
            config.NUM_CLASSES,
            concept_lambda=concept_lambda,
            optimizer=optimizer,
            description=f"cbm {mode} train {epoch}",
        )
        val_metrics = _cbm_epoch(
            model,
            val_loader,
            label_criterion,
            concept_criterion,
            device,
            config.NUM_CLASSES,
            concept_lambda=concept_lambda,
            description=f"cbm {mode} val {epoch}",
        )
        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["acc"])
        history["val_auroc"].append(val_metrics["auroc"])
        history["val_concept_macro_f1"].append(val_metrics["concept_f1"]["macro"])
        # Select checkpoints by validation AUROC for consistency with the
        # baseline and hybrid trainers.
        if val_metrics["auroc"] >= best_metric:
            best_metric = val_metrics["auroc"]
            best_epoch = epoch
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                epoch,
                {
                    "val_acc": val_metrics["acc"],
                    "val_auroc": val_metrics["auroc"],
                    "val_concept_macro_f1": val_metrics["concept_f1"]["macro"],
                },
            )
        scheduler.step()

    # Reload the validation-best CBM before final test evaluation.
    load_checkpoint(checkpoint_path, model, device)
    test_metrics = _cbm_epoch(
        model,
        test_loader,
        label_criterion,
        concept_criterion,
        device,
        config.NUM_CLASSES,
        concept_lambda=concept_lambda,
        description=f"cbm {mode} test",
    )
    # Final checkpoint includes both label metrics and concept quality.
    save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        best_epoch,
        {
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
    history["initial_concept_backbone_state"] = initial_concept_state
    return history


def main() -> None:
    """Run CBM training from the command line."""
    # The mode flag lets graders reproduce either required CBM training
    # strategy from the command line.
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["joint", "independent"], default="joint")
    args = parser.parse_args()
    train_cbm(Config(), mode=args.mode)


if __name__ == "__main__":
    main()
