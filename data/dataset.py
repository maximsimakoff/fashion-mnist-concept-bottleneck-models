"""Dataset utilities for Fashion-MNIST concept bottleneck experiments."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Sequence

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import transforms
from torchvision.datasets import FashionMNIST

from config import Config

FASHION_MNIST_MEAN = (0.2860,)
FASHION_MNIST_STD = (0.3530,)


def _build_transform() -> transforms.Compose:
    """Build the shared Fashion-MNIST normalization transform."""
    # Normalize all splits with the same Fashion-MNIST statistics so metrics are
    # comparable across baseline, CBM, and hybrid models.
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(FASHION_MNIST_MEAN, FASHION_MNIST_STD),
        ]
    )


def _concept_vector_from_label(label: int, config: Config) -> Tensor:
    """Convert one Fashion-MNIST label into its concept vector."""
    # Keep concept generation deterministic and label-derived so every model is
    # evaluated against the same eight human-readable bottleneck targets.
    values = [
        float(label in config.CONCEPT_POSITIVE_CLASSES[concept_name])
        for concept_name in config.CONCEPT_NAMES
    ]
    return torch.tensor(values, dtype=torch.float32)


class FashionMNISTWithConcepts(Dataset[tuple[Tensor, Tensor, Tensor]]):
    """Wrap Fashion-MNIST and attach deterministic binary concepts."""

    def __init__(
        self,
        root: str | Path | Config,
        train: bool,
        config: Config | None = None,
        indices: Sequence[int] | None = None,
        download: bool = True,
    ) -> None:
        """Create a Fashion-MNIST split that also returns concept labels."""
        # Accept either a Config object or a raw path for compatibility with
        # older tests and direct dataset construction.
        if isinstance(root, Config):
            self.config = root
            dataset_root = self.config.data_dir()
        else:
            self.config = config if config is not None else Config()
            dataset_root = Path(root)
        self.dataset = FashionMNIST(
            root=str(dataset_root),
            train=train,
            download=download,
            transform=_build_transform(),
        )
        # Store indices explicitly so train/validation/test subsets still expose
        # concept vectors through this wrapper.
        if indices is None:
            self.indices = list(range(len(self.dataset)))
        else:
            self.indices = list(indices)

    def __len__(self) -> int:
        """Return the number of exposed examples."""
        # Length reflects the optional subset, not necessarily the full dataset.
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        """Return one image, class label, and concept vector tuple."""
        # Convert the raw Fashion-MNIST class label into the deterministic
        # concept vector expected by CBM training.
        image, label = self.dataset[self.indices[index]]
        concept_vector = _concept_vector_from_label(int(label), self.config)
        return image, torch.tensor(label, dtype=torch.long), concept_vector


def _limit_subset(dataset: Subset[tuple[Tensor, Tensor, Tensor]], limit: int | None) -> Dataset:
    """Optionally trim a split to a smaller deterministic subset."""
    # Subset limits are used only for fast smoke tests; full runs leave splits
    # untouched by passing None.
    if limit is None or limit >= len(dataset):
        return dataset
    limited_indices = list(dataset.indices[:limit])
    return Subset(dataset.dataset, limited_indices)


def get_dataloaders(config: Config) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create reproducible Fashion-MNIST train, validation, and test dataloaders."""
    # Build all loaders from one config so training, validation, and testing use
    # the same concept definitions and preprocessing.
    base_dataset = FashionMNISTWithConcepts(config.data_dir(), train=True, config=config)
    train_size = int(0.8 * len(base_dataset))
    val_size = len(base_dataset) - train_size
    # The fixed generator makes the 80/20 train-validation split stable across
    # training runs and report regeneration.
    generator = torch.Generator().manual_seed(config.SEED)
    train_dataset, val_dataset = random_split(base_dataset, [train_size, val_size], generator=generator)
    train_dataset = _limit_subset(train_dataset, config.TRAIN_SUBSET_SIZE)
    val_dataset = _limit_subset(val_dataset, config.VAL_SUBSET_SIZE)

    test_dataset = FashionMNISTWithConcepts(config.data_dir(), train=False, config=config)
    # The official Fashion-MNIST test set is preserved unless a test-only limit
    # is requested by the config.
    if config.TEST_SUBSET_SIZE is not None and config.TEST_SUBSET_SIZE < len(test_dataset):
        test_dataset = Subset(test_dataset, list(range(config.TEST_SUBSET_SIZE)))

    pin_memory = config.DEVICE == "cuda"
    num_workers = config.NUM_WORKERS
    # macOS multiprocessing with torchvision datasets can be fragile in local
    # notebooks, so force single-process loading there.
    if sys.platform == "darwin" and num_workers > 0:
        num_workers = 0
    loader_kwargs = {
        "batch_size": config.BATCH_SIZE,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0 and sys.platform != "win32":
        # Fork avoids some pickling overhead on Unix-like platforms.
        loader_kwargs["multiprocessing_context"] = "fork"
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader


def _resolve_targets(dataset: Dataset) -> Tensor:
    """Resolve raw class targets from a dataset or subset."""
    # Concept weights need class labels even when the training data is wrapped in
    # nested Subset objects.
    if isinstance(dataset, Subset):
        parent_targets = _resolve_targets(dataset.dataset)
        subset_indices = torch.as_tensor(dataset.indices, dtype=torch.long)
        return parent_targets[subset_indices]

    if isinstance(dataset, FashionMNISTWithConcepts):
        raw_targets = torch.as_tensor(dataset.dataset.targets, dtype=torch.long)
        subset_indices = torch.as_tensor(dataset.indices, dtype=torch.long)
        return raw_targets[subset_indices]

    # Fallback for generic datasets used in tests or future extensions.
    targets = [int(dataset[index][1]) for index in range(len(dataset))]
    return torch.tensor(targets, dtype=torch.long)


def compute_concept_weights(train_dataset: Dataset) -> Tensor:
    """Compute BCE positive weights for the eight concept labels."""
    # Compute weights from the actual training split so subset smoke tests and
    # full runs both get matching class-balance correction.
    labels = _resolve_targets(train_dataset)
    # BCE positive weights compensate for rare concepts such as collars and
    # outerwear layers without changing the deterministic concept definitions.
    concept_matrix = torch.stack(
        [_concept_vector_from_label(int(label), Config()) for label in labels],
        dim=0,
    )
    positive_count = concept_matrix.sum(dim=0)
    negative_count = concept_matrix.size(0) - positive_count
    positive_count = torch.clamp(positive_count, min=1.0)
    return (negative_count / positive_count).to(dtype=torch.float32)
