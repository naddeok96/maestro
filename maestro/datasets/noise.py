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
    base_transform: transforms.Compose,
    post_transform: transforms.Compose | None = None,
    *,
    enable_blur: bool = True,
    enable_affine: bool = True,
    enable_color: bool = True,
    enable_gaussian: bool = False,
    enable_erasing: bool = False,
    blur_sigma: tuple[float, float] = (0.1, 1.5),
    affine_degrees: float = 10,
    affine_translate: tuple[float, float] = (0.05, 0.05),
    affine_scale: tuple[float, float] = (0.95, 1.05),
    color_jitter: tuple[float, float] = (0.15, 0.15),
    gaussian_std: float = 0.05,
    erasing_p: float = 0.3,
    erasing_scale: tuple[float, float] = (0.02, 0.2),
) -> transforms.Compose:
    """Compose base transform with medium difficulty corruption.

    Components can be toggled to build targeted noise recipes while keeping the
    default behavior identical to the original medium pipeline.
    """
    noise_parts: list = []
    if enable_blur:
        noise_parts.append(transforms.GaussianBlur(kernel_size=3, sigma=blur_sigma))
    if enable_affine:
        noise_parts.append(
            transforms.RandomAffine(
                degrees=affine_degrees,
                translate=affine_translate,
                scale=affine_scale,
            )
        )
    if enable_color:
        noise_parts.append(transforms.ColorJitter(brightness=color_jitter[0], contrast=color_jitter[1]))
    if enable_gaussian:
        noise_parts.append(AdditiveGaussianNoise(std=gaussian_std))
    if enable_erasing:
        noise_parts.append(transforms.RandomErasing(p=erasing_p, scale=erasing_scale))

    parts = [base_transform]
    if noise_parts:
        parts.append(transforms.Compose(noise_parts))
    if post_transform is not None:
        parts.append(post_transform)
    return transforms.Compose(parts)


def make_hard_transform(
    base_transform: transforms.Compose,
    post_transform: transforms.Compose | None = None,
    *,
    enable_blur: bool = True,
    enable_affine: bool = True,
    enable_color: bool = True,
    enable_gaussian: bool = True,
    enable_erasing: bool = True,
    blur_sigma: tuple[float, float] = (0.5, 2.0),
    affine_degrees: float = 20,
    affine_translate: tuple[float, float] = (0.1, 0.1),
    affine_scale: tuple[float, float] = (0.9, 1.1),
    color_jitter: tuple[float, float] = (0.3, 0.3),
    gaussian_std: float = 0.1,
    erasing_p: float = 0.3,
    erasing_scale: tuple[float, float] = (0.02, 0.2),
) -> transforms.Compose:
    """Compose base transform with hard difficulty corruption."""
    noise_parts: list = []
    if enable_blur:
        noise_parts.append(transforms.GaussianBlur(kernel_size=5, sigma=blur_sigma))
    if enable_affine:
        noise_parts.append(
            transforms.RandomAffine(
                degrees=affine_degrees,
                translate=affine_translate,
                scale=affine_scale,
            )
        )
    if enable_color:
        noise_parts.append(transforms.ColorJitter(brightness=color_jitter[0], contrast=color_jitter[1]))
    if enable_gaussian:
        noise_parts.append(AdditiveGaussianNoise(std=gaussian_std))
    if enable_erasing:
        noise_parts.append(transforms.RandomErasing(p=erasing_p, scale=erasing_scale))

    parts = [base_transform]
    if noise_parts:
        parts.append(transforms.Compose(noise_parts))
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
