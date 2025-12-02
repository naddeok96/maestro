"""Noise utilities for creating mixed-difficulty datasets."""

from __future__ import annotations

import enum
import random
from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np
import torch
from torch import Tensor
from torchvision import transforms


class Difficulty(enum.Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class AdditiveGaussianNoise:
    """Add random Gaussian noise to a tensor image."""

    def __init__(self, std: float = 0.05):
        self.std = std

    def __call__(self, img: Tensor) -> Tensor:
        noise = torch.randn_like(img) * self.std
        return torch.clamp(img + noise, 0.0, 1.0)


def make_medium_transform(
    base_transform: transforms.Compose, post_transform: transforms.Compose | None = None
) -> transforms.Compose:
    """Compose base transform with medium difficulty corruption.

    Args:
        base_transform: transform applied before noise (e.g., ToTensor()).
        post_transform: optional transform applied after noise (e.g., Normalize()).
    """
    noise_transforms = transforms.Compose(
        [
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
            transforms.RandomAffine(
                degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)
            ),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    )
    parts = [base_transform, noise_transforms]
    if post_transform is not None:
        parts.append(post_transform)
    return transforms.Compose(parts)


def make_hard_transform(
    base_transform: transforms.Compose, post_transform: transforms.Compose | None = None
) -> transforms.Compose:
    """Compose base transform with hard difficulty corruption."""
    noise_transforms = transforms.Compose(
        [
            transforms.GaussianBlur(kernel_size=5, sigma=(0.5, 2.0)),
            transforms.RandomAffine(
                degrees=20, translate=(0.1, 0.1), scale=(0.9, 1.1)
            ),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            AdditiveGaussianNoise(std=0.1),
            transforms.RandomErasing(p=0.3, scale=(0.02, 0.2)),
        ]
    )
    parts = [base_transform, noise_transforms]
    if post_transform is not None:
        parts.append(post_transform)
    return transforms.Compose(parts)


def _flip_label(label: int, num_classes: int, rng: random.Random, p: float) -> int:
    if rng.random() >= p:
        return label
    choices = [cls for cls in range(num_classes) if cls != label]
    return rng.choice(choices)


def _assign_difficulties(
    length: int, easy_frac: float, med_frac: float, hard_frac: float, seed: int | None
) -> List[Difficulty]:
    if not np.isclose(easy_frac + med_frac + hard_frac, 1.0):
        raise ValueError("Fractions must sum to 1.0")
    rng = np.random.default_rng(seed)
    probs = [easy_frac, med_frac, hard_frac]
    choices = rng.choice(
        [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD], size=length, p=probs
    )
    return list(choices)


@dataclass
class NoisyDifficultyDataset:
    """Wrap a dataset and inject mixed difficulty noise.

    Args:
        base_dataset: torch Dataset returning (image, label).
        base_transform: transform applied to the original example.
        medium_transform: transform applied for medium samples.
        hard_transform: transform applied for hard samples.
        easy_frac/medium_frac/hard_frac: fractions that sum to 1.0.
        p_med_label: probability to flip label for medium difficulty.
        p_hard_label: probability to flip label for hard difficulty.
        num_classes: number of classes in dataset.
        seed: random seed for reproducible assignments and label flips.
    """

    base_dataset: torch.utils.data.Dataset
    base_transform: Callable
    medium_transform: Callable
    hard_transform: Callable
    easy_frac: float
    medium_frac: float
    hard_frac: float
    p_med_label: float
    p_hard_label: float
    num_classes: int
    seed: int | None = None
    return_difficulty: bool = False

    def __post_init__(self):
        self._rng = random.Random(self.seed)
        self.difficulties = _assign_difficulties(
            len(self.base_dataset),
            self.easy_frac,
            self.medium_frac,
            self.hard_frac,
            self.seed,
        )

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Tuple[Tensor, int]:
        image, label = self.base_dataset[idx]
        diff = self.difficulties[idx]
        if diff == Difficulty.EASY:
            image = self.base_transform(image)
            return (image, label, diff.value) if self.return_difficulty else (image, label)

        if diff == Difficulty.MEDIUM:
            image = self.medium_transform(image)
            label = _flip_label(label, self.num_classes, self._rng, self.p_med_label)
            return (image, label, diff.value) if self.return_difficulty else (image, label)

        image = self.hard_transform(image)
        label = _flip_label(label, self.num_classes, self._rng, self.p_hard_label)
        return (image, label, diff.value) if self.return_difficulty else (image, label)


__all__ = [
    "Difficulty",
    "AdditiveGaussianNoise",
    "make_medium_transform",
    "make_hard_transform",
    "NoisyDifficultyDataset",
]
