"""Backbone architecture for Fashion-MNIST models."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class SmallCNN(nn.Module):
    """A compact convolutional backbone that outputs 256-dim features."""

    def __init__(self) -> None:
        """Create the convolutional feature extractor and projection head."""
        # Initialize the reusable CNN feature extractor for 28x28 grayscale
        # Fashion-MNIST images.
        super().__init__()
        # Convolutional blocks downsample Fashion-MNIST images while keeping the
        # backbone small enough to count as a custom lightweight CNN.
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),
        )
        # The projection layer standardizes every downstream model on the same
        # 256-dimensional representation.
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        """Encode input images into a 256-dimensional feature vector."""
        # All classifiers and concept heads consume this shared feature vector.
        features = self.features(inputs)
        return self.projection(features)

    def get_feature_dim(self) -> int:
        """Return the output feature dimension."""
        # Keep feature size discoverable by heads instead of duplicating 256.
        return 256
