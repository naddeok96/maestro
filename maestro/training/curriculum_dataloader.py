"""Curriculum-aware data loader that samples by difficulty."""

from __future__ import annotations

import random
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


class CurriculumBatchSampler(Sampler):
    """Sample batches according to curriculum weights over difficulty levels."""

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        weights: Dict[str, float],
        shuffle: bool = True,
        seed: Optional[int] = None,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.weights = weights
        self.shuffle = shuffle
        self.seed = seed
        self.difficulty_indices = self._group_by_difficulty()
        self.num_batches = len(dataset) // batch_size
        total_weight = sum(weights.values()) or 1.0
        self.normalized_weights = {k: v / total_weight for k, v in weights.items()}
        self.rng = random.Random(seed)
        self.np_rng = np.random.RandomState(seed)

    def _group_by_difficulty(self) -> Dict[str, List[int]]:
        difficulties = getattr(self.dataset, "difficulties", None)
        if difficulties is None:
            return {"all": list(range(len(self.dataset)))}
        groups: Dict[str, List[int]] = {}
        for idx, diff in enumerate(difficulties):
            key = diff if isinstance(diff, str) else getattr(diff, "value", str(diff))
            groups.setdefault(key, []).append(idx)
        return groups

    def _sample_batch(self) -> List[int]:
        batch_indices: List[int] = []
        for difficulty, weight in self.normalized_weights.items():
            if difficulty not in self.difficulty_indices:
                continue
            num_samples = int(self.batch_size * weight)
            indices_pool = self.difficulty_indices[difficulty]
            if not indices_pool:
                continue
            sampled = self.np_rng.choice(indices_pool, size=num_samples, replace=len(indices_pool) < num_samples)
            batch_indices.extend(sampled.tolist())
        while len(batch_indices) < self.batch_size:
            all_indices: List[int] = []
            all_weights: List[float] = []
            for difficulty, weight in self.normalized_weights.items():
                if difficulty in self.difficulty_indices:
                    all_indices.extend(self.difficulty_indices[difficulty])
                    all_weights.extend([weight] * len(self.difficulty_indices[difficulty]))
            if not all_indices:
                break
            all_weights_arr = np.array(all_weights)
            all_weights_arr = all_weights_arr / all_weights_arr.sum()
            idx = self.np_rng.choice(all_indices, p=all_weights_arr)
            batch_indices.append(int(idx))
        if self.shuffle:
            self.rng.shuffle(batch_indices)
        return batch_indices[: self.batch_size]

    def __iter__(self):
        for _ in range(self.num_batches):
            yield self._sample_batch()

    def __len__(self):
        return self.num_batches


def create_curriculum_dataloader(
    dataset: Dataset,
    batch_size: int,
    weights: Dict[str, float],
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: Optional[int] = None,
    collate_fn=None,
):
    """Create a DataLoader that samples according to curriculum weights."""

    has_difficulties = hasattr(dataset, "difficulties") and bool(getattr(dataset, "difficulties"))
    if not has_difficulties:
        from torch.utils.data import DataLoader

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
        )

    batch_sampler = CurriculumBatchSampler(
        dataset=dataset,
        batch_size=batch_size,
        weights=weights,
        shuffle=shuffle,
        seed=seed,
    )

    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )


__all__ = ["CurriculumBatchSampler", "create_curriculum_dataloader"]
