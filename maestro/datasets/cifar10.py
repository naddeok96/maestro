"""CIFAR-10 datasets with clean and noisy difficulty variants."""

from __future__ import annotations

from typing import Dict, Tuple

from torchvision import datasets, transforms

from .noise import NoisyDifficultyDataset, make_hard_transform, make_medium_transform

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def _build_transforms():
    """Build transforms for clean/medium/hard variants."""
    normalize = transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
    to_tensor = transforms.Compose([transforms.ToTensor()])

    base = transforms.Compose([transforms.ToTensor(), normalize])
    medium = make_medium_transform(to_tensor, post_transform=normalize)
    hard = make_hard_transform(to_tensor, post_transform=normalize)
    val = transforms.Compose([transforms.ToTensor(), normalize])
    return base, medium, hard, val


def get_cifar10_dataset(config: Dict, variant: str = "noisy") -> Tuple[NoisyDifficultyDataset, datasets.CIFAR10]:
    """Create train/val datasets for CIFAR-10 classification."""
    dataset_cfg = config.get("dataset", {})
    noise_cfg = config.get("noise", {})

    base_transform, medium_transform, hard_transform, val_transform = _build_transforms()

    val_dataset = datasets.CIFAR10(root="data", train=False, download=True, transform=val_transform)

    if variant == "clean":
        train_dataset = datasets.CIFAR10(
            root="data", train=True, download=True, transform=base_transform
        )
    elif variant == "noisy":
        train_base = datasets.CIFAR10(root="data", train=True, download=True, transform=None)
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


__all__ = ["get_cifar10_dataset"]
