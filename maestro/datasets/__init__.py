"""Dataset factory for MAESTRO experiments."""

from __future__ import annotations

from .mnist_like import get_mnist_like_dataset


def get_dataset(config, variant: str | None = None):
    """Return train and validation datasets based on config and optional variant.

    Args:
        config: configuration dictionary with at least `dataset.name`.
        variant: optional variant label such as "clean" or "noisy".

    Returns:
        (train_dataset, val_dataset)
    """
    name = config.get("dataset", {}).get("name")
    if name in {"mnist", "fashion_mnist", "kmnist"}:
        return get_mnist_like_dataset(config, variant=variant or "noisy")
    elif name == "cifar10":
        from .cifar10 import get_cifar10_dataset

        return get_cifar10_dataset(config, variant=variant or "noisy")
    elif name in {"shapes", "shapes_clean", "shapes_noisy"}:
        from .shapes_detection import get_shapes_detection_dataset

        return get_shapes_detection_dataset(config, variant=variant)
    elif name == "atis_mini":
        from .atis import get_atis_dataset

        return get_atis_dataset(config, variant=variant)
    raise ValueError(f"Unsupported dataset: {name}")


__all__ = ["get_dataset"]
