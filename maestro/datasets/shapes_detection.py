"""Synthetic shapes detection datasets with clean/noisy variants."""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from torchvision import transforms

from maestro.datasets.noise import Difficulty

SHAPE_LABELS = {"circle": 0, "square": 1, "triangle": 2}
# NOTE: There are exactly three object classes (circle=0, square=1, triangle=2).
# Background clutter for the noisy variant uses non-class noise (tiny blobs/lines)
# and never draws those shapes at object scale.


def _boxes_overlap(box_a, box_b, thresh: float = 0.0) -> bool:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return False
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    overlap = inter_area / max(min(area_a, area_b), 1e-6)
    return overlap > thresh


def _draw_shape(draw: ImageDraw.ImageDraw, rng: random.Random, shape_id: int, box) -> None:
    x1, y1, x2, y2 = box
    color = tuple(rng.randint(50, 255) for _ in range(3))
    if shape_id == 0:
        draw.ellipse([x1, y1, x2, y2], fill=color)
    elif shape_id == 1:
        draw.rectangle([x1, y1, x2, y2], fill=color)
    else:
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        triangle = [
            (cx, y1),
            (x1, cy + h / 2),
            (x2, cy + h / 2),
        ]
        draw.polygon(triangle, fill=color)


def _assign_difficulties(
    length: int, easy_frac: float, medium_frac: float, hard_frac: float, seed: int
) -> List[Difficulty]:
    if not np.isclose(easy_frac + medium_frac + hard_frac, 1.0):
        raise ValueError("easy/medium/hard fractions must sum to 1.0")
    rng = np.random.default_rng(seed)
    probs = [easy_frac, medium_frac, hard_frac]
    choices = rng.choice(
        [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD], size=length, p=probs
    )
    return list(choices)


class ShapesDetectionDataset(Dataset):
    """On-the-fly synthetic detection dataset."""

    def __init__(
        self,
        variant: str,
        num_samples: int = 5000,
        image_size: int = 64,
        max_objects: int = 3,
        seed: int = 0,
        noise_config: Dict | None = None,
    ):
        self.dataset_name = "shapes"
        self.variant = variant  # clean or noisy
        self.num_samples = num_samples
        self.image_size = image_size
        self.max_objects = max_objects
        self.seed = seed
        self.noise_config = noise_config or {}
        self.use_difficulty = variant == "noisy" and self.noise_config.get("enable_difficulties", True)
        self.return_difficulty = False
        easy_frac = self.noise_config.get("easy_frac", 0.5)
        medium_frac = self.noise_config.get("medium_frac", 0.3)
        hard_frac = self.noise_config.get("hard_frac", 0.2)
        self.difficulties = (
            _assign_difficulties(self.num_samples, easy_frac, medium_frac, hard_frac, seed=self.seed)
            if self.use_difficulty
            else []
        )
        self.difficulty_params = self._build_difficulty_params()
        self.to_tensor = transforms.ToTensor()

    def __len__(self) -> int:
        return self.num_samples

    def _build_difficulty_params(self) -> Dict[Difficulty, Dict]:
        cfg = self.noise_config

        def _range_from_cfg(key: str, default: Tuple[int, int]) -> Tuple[int, int]:
            val = cfg.get(key)
            if isinstance(val, (list, tuple)) and len(val) == 2:
                lo, hi = int(val[0]), int(val[1])
                hi = max(lo, hi)
                return max(1, lo), max(1, hi)
            return default

        def _float_cfg(key: str, default: float) -> float:
            val = cfg.get(key)
            try:
                return float(val)
            except (TypeError, ValueError):
                return default

        def _int_cfg(key: str, default: int) -> int:
            val = cfg.get(key)
            try:
                return int(val)
            except (TypeError, ValueError):
                return default

        base_max = self.max_objects
        params = {
            Difficulty.EASY: {
                "gaussian_std": _float_cfg("easy_gaussian_std", 0.01),
                "clutter_blobs": _range_from_cfg("easy_clutter_blobs", (5, 25)),
                "clutter_lines": _range_from_cfg("easy_clutter_lines", (2, 6)),
                "occluder_intensity": _float_cfg("easy_occluder_intensity", 0.0),
                "min_objects": _int_cfg("easy_min_objects", 1),
                "max_objects": _int_cfg("easy_max_objects", max(1, base_max - 1)),
            },
            Difficulty.MEDIUM: {
                # Match the legacy noisy setting as the medium/default severity.
                "gaussian_std": _float_cfg("medium_gaussian_std", 0.02),
                "clutter_blobs": _range_from_cfg("medium_clutter_blobs", (20, 60)),
                "clutter_lines": _range_from_cfg("medium_clutter_lines", (5, 15)),
                "occluder_intensity": _float_cfg("medium_occluder_intensity", 0.08),
                "min_objects": _int_cfg("medium_min_objects", 1),
                "max_objects": _int_cfg("medium_max_objects", base_max),
            },
            Difficulty.HARD: {
                "gaussian_std": _float_cfg("hard_gaussian_std", 0.05),
                "clutter_blobs": _range_from_cfg("hard_clutter_blobs", (40, 100)),
                "clutter_lines": _range_from_cfg("hard_clutter_lines", (10, 22)),
                "occluder_intensity": _float_cfg("hard_occluder_intensity", 0.2),
                "min_objects": _int_cfg("hard_min_objects", max(2, base_max)),
                "max_objects": _int_cfg("hard_max_objects", base_max + 1),
            },
        }
        for p in params.values():
            p["max_objects"] = max(p.get("min_objects", 1), p.get("max_objects", 1))
        return params

    def _params_for_diff(self, diff: Difficulty | None) -> Dict:
        if diff in self.difficulty_params:
            return self.difficulty_params[diff]
        if self.variant == "clean":
            return self.difficulty_params.get(Difficulty.EASY, {})
        return self.difficulty_params.get(Difficulty.MEDIUM, {})

    def _sample_num_objects(self, rng: random.Random, diff: Difficulty | None) -> int:
        params = self._params_for_diff(diff)
        min_obj = max(1, int(params.get("min_objects", 1)))
        max_obj = max(min_obj, int(params.get("max_objects", self.max_objects)))
        return rng.randint(min_obj, max_obj)

    def _sample_box(self, rng: random.Random, size: int) -> Tuple[int, int, int, int]:
        x1 = rng.randint(0, self.image_size - size)
        y1 = rng.randint(0, self.image_size - size)
        x2 = x1 + size
        y2 = y1 + size
        return x1, y1, x2, y2

    def _add_background_clutter(
        self,
        image: Image.Image,
        rng: random.Random,
        blob_range: Tuple[int, int],
        line_range: Tuple[int, int],
    ) -> None:
        """Add background clutter that is visually distinct from class shapes."""
        draw = ImageDraw.Draw(image)
        width, height = image.size

        # Tiny speckle blobs: rendered as crosses/rects to avoid circle confusion.
        num_blobs = rng.randint(max(1, blob_range[0]), max(blob_range[0], blob_range[1]))
        for _ in range(num_blobs):
            x = rng.randint(1, width - 2)
            y = rng.randint(1, height - 2)
            size = rng.randint(1, 2)
            color = (
                rng.randint(40, 200),
                rng.randint(40, 200),
                rng.randint(40, 200),
            )
            draw.rectangle([x - size, y - size, x + size, y + size], fill=color, outline=None)
            draw.line([x - size, y, x + size, y], fill=color, width=1)
            draw.line([x, y - size, x, y + size], fill=color, width=1)

        # Thin random lines/scribbles to add structured noise.
        num_lines = rng.randint(max(1, line_range[0]), max(line_range[0], line_range[1]))
        for _ in range(num_lines):
            x1 = rng.randint(0, width - 1)
            y1 = rng.randint(0, height - 1)
            x2 = rng.randint(0, width - 1)
            y2 = rng.randint(0, height - 1)
            line_width = rng.randint(1, 2)
            color = (
                rng.randint(50, 200),
                rng.randint(50, 200),
                rng.randint(50, 200),
            )
            draw.line([x1, y1, x2, y2], fill=color, width=line_width)

    def _apply_occluders(self, image: Image.Image, rng: random.Random, intensity: float) -> None:
        if intensity <= 0:
            return
        draw = ImageDraw.Draw(image)
        num_patches = rng.randint(1, max(1, int(round(intensity * 10))))
        for _ in range(num_patches):
            w = rng.randint(self.image_size // 10, self.image_size // 3)
            h = rng.randint(self.image_size // 10, self.image_size // 3)
            x1 = rng.randint(0, max(1, self.image_size - w))
            y1 = rng.randint(0, max(1, self.image_size - h))
            x2 = x1 + w
            y2 = y1 + h
            color = (
                rng.randint(0, 80),
                rng.randint(0, 80),
                rng.randint(0, 80),
            )
            draw.rectangle([x1, y1, x2, y2], fill=color)

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed + idx)
        np_rng = np.random.default_rng(self.seed + idx)
        image = Image.new("RGB", (self.image_size, self.image_size), (0, 0, 0))
        draw = ImageDraw.Draw(image)

        diff = self.difficulties[idx] if self.difficulties else None
        params = self._params_for_diff(diff)
        is_easy = diff == Difficulty.EASY
        num_objects = self._sample_num_objects(rng, diff)
        boxes: List[Tuple[int, int, int, int]] = []
        labels: List[int] = []

        for _ in range(num_objects):
            shape_id = rng.choice(list(SHAPE_LABELS.values()))
            size = rng.randint(self.image_size // 8, self.image_size // 3)
            for _ in range(10):
                box = self._sample_box(rng, size)
                if (self.variant == "clean" or diff == Difficulty.EASY) and any(
                    _boxes_overlap(box, existing, thresh=0.2) for existing in boxes
                ):
                    continue
                _draw_shape(draw, rng, shape_id, box)
                boxes.append(box)
                labels.append(shape_id)
                break

        if len(boxes) == 0:
            shape_id = rng.choice(list(SHAPE_LABELS.values()))
            size = max(self.image_size // 10, 4)
            box = self._sample_box(rng, size)
            _draw_shape(draw, rng, shape_id, box)
            boxes.append(box)
            labels.append(shape_id)

        if self.variant == "noisy" and not is_easy:
            blob_range = params.get("clutter_blobs", (20, 60))
            line_range = params.get("clutter_lines", (5, 15))
            self._add_background_clutter(image, rng, blob_range=blob_range, line_range=line_range)
            self._apply_occluders(image, rng, params.get("occluder_intensity", 0.0))

        if self.variant == "noisy" and not is_easy:
            noise_std = params.get("gaussian_std", 0.02)
            arr = np.array(image).astype(np.float32) / 255.0
            arr = arr + np_rng.normal(loc=0.0, scale=noise_std, size=arr.shape)
            arr = np.clip(arr, 0.0, 1.0)
            img_tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float()
        else:
            img_tensor = self.to_tensor(image)

        boxes_tensor = torch.tensor(
            [[b[0] / self.image_size, b[1] / self.image_size, b[2] / self.image_size, b[3] / self.image_size] for b in boxes],
            dtype=torch.float32,
        )
        labels_tensor = torch.tensor(labels, dtype=torch.long)
        target = {"boxes": boxes_tensor, "labels": labels_tensor}
        if self.return_difficulty:
            diff_label = diff.value if isinstance(diff, Difficulty) else Difficulty.MEDIUM.value
            return img_tensor, target, diff_label
        return img_tensor, target


def get_shapes_detection_dataset(config: Dict, variant: str | None = None) -> Tuple[Dataset, Dataset]:
    dataset_cfg = config.get("dataset", {})
    requested = variant or dataset_cfg.get("variant") or dataset_cfg.get("name")
    if requested in {"shapes_clean", "shapes_noisy"}:
        variant_mode = requested.replace("shapes_", "")
    elif requested in {"clean", "noisy", "shapes"}:
        variant_mode = "clean" if requested == "shapes" else requested
    else:
        raise ValueError(f"Unsupported shapes dataset: {requested}")

    train_samples = dataset_cfg.get("num_samples", 5000)
    val_samples = dataset_cfg.get("num_val_samples", 1000)
    image_size = dataset_cfg.get("image_size", 64)
    max_objects = dataset_cfg.get("max_objects", 3)
    seed = dataset_cfg.get("seed", 0)
    noise_cfg = config.get("noise", {}) if variant_mode == "noisy" else {}

    train_dataset = ShapesDetectionDataset(
        variant=variant_mode,
        num_samples=train_samples,
        image_size=image_size,
        max_objects=max_objects,
        seed=seed,
        noise_config=noise_cfg,
    )
    val_dataset = ShapesDetectionDataset(
        variant=variant_mode,
        num_samples=val_samples,
        image_size=image_size,
        max_objects=max_objects,
        seed=seed + 1337,
        noise_config=noise_cfg,
    )
    return train_dataset, val_dataset


__all__ = ["ShapesDetectionDataset", "get_shapes_detection_dataset"]
