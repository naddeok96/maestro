"""MNIST-like datasets with mixed-difficulty noise wrappers."""

from __future__ import annotations

from typing import Dict, Tuple

from torchvision import datasets, transforms

from .noise import Difficulty, NoisyDifficultyDataset, make_hard_transform, make_medium_transform


MNIST_DATASETS = {
    "mnist": datasets.MNIST,
    "fashion_mnist": datasets.FashionMNIST,
    "kmnist": datasets.KMNIST,
}


def _build_transforms():
    base = transforms.Compose([transforms.ToTensor()])
    medium = make_medium_transform(base)
    hard = make_hard_transform(base)
    val = transforms.Compose([transforms.ToTensor()])
    return base, medium, hard, val


def get_mnist_like_dataset(
    config: Dict, variant: str = "noisy"
) -> Tuple[NoisyDifficultyDataset, datasets.VisionDataset]:
    """Create train/val datasets for MNIST-like classification.

    Args:
        config: experiment configuration dictionary.
        variant: either "noisy" (default) or "clean".

    Returns:
        train_dataset, val_dataset
    """
    dataset_cfg = config.get("dataset", {})
    noise_cfg = config.get("noise", {})
    name = dataset_cfg.get("name")
    dataset_cls = MNIST_DATASETS.get(name)
    if dataset_cls is None:
        raise ValueError(f"Unsupported MNIST-like dataset: {name}")

    base_transform, medium_transform, hard_transform, val_transform = _build_transforms()
    val_dataset = dataset_cls(root="data", train=False, download=True, transform=val_transform)

    if variant == "clean":
        train_dataset = dataset_cls(
            root="data", train=True, download=True, transform=base_transform
        )
    elif variant == "noisy":
        train_base = dataset_cls(root="data", train=True, download=True, transform=None)
        train_dataset = NoisyDifficultyDataset(
            base_dataset=train_base,
            base_transform=base_transform,
            medium_transform=medium_transform,
            hard_transform=hard_transform,
            easy_frac=noise_cfg.get("easy_frac", 0.7),
            medium_frac=noise_cfg.get("medium_frac", 0.2),
            hard_frac=noise_cfg.get("hard_frac", 0.1),
            p_med_label=noise_cfg.get("p_med_label", 0.2),
            p_hard_label=noise_cfg.get("p_hard_label", 0.4),
            num_classes=dataset_cfg.get("num_classes", 10),
            seed=config.get("training", {}).get("seed"),
        )
    else:
        raise ValueError(f"Unknown variant: {variant}")

    return train_dataset, val_dataset


__all__ = ["get_mnist_like_dataset", "Difficulty"]
