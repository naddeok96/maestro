from __future__ import annotations

import math
import random
import functools
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler
from torchvision import transforms

from maestro.datasets import get_dataset
from maestro.datasets.cifar10 import CIFAR10_MEAN, CIFAR10_STD
from maestro.datasets.noise import NoisyDifficultyDataset, make_hard_transform, make_medium_transform
from maestro.models import get_model
from maestro.training.train_supervised import (
    evaluate as eval_classification,
    evaluate_by_difficulty as eval_classif_by_diff,
)
from maestro.training.train_shapes_detection import (
    detection_collate as detection_collate_shapes,
    detection_loss as detection_loss_shapes,
    build_targets as build_targets_shapes,
    evaluate_detection_by_difficulty as eval_detection_by_diff,
)
from maestro.training.train_ner import (
    ner_collate as ner_collate_fn,
    evaluate_ner_by_difficulty as eval_ner_by_diff,
)


def _worker_init(tag: str, worker_id: int) -> None:
    """Top-level worker init to keep DataLoader picklable under spawn."""
    try:
        import faulthandler
        import os
        import signal

        faulthandler.enable()
        pid = os.getpid()
        print(f"[dataloader:{tag}] worker {worker_id} pid={pid} started", flush=True)

        def _log_signal(sig, frame):
            print(f"[dataloader:{tag}] worker {worker_id} pid={pid} got signal {sig}", flush=True)
            faulthandler.dump_traceback(file=None, all_threads=True)
            raise SystemExit

        for sig in (signal.SIGTERM, signal.SIGABRT):
            try:
                signal.signal(sig, _log_signal)
            except Exception:
                pass
    except Exception:
        pass


@dataclass
class StudentEnvConfig:
    task_type: str  # "classification" | "detection" | "ner"
    config_path: str  # YAML path
    device: torch.device
    horizon: int
    budget_multiplier: float
    seed: int
    budget_jitter_frac: float = 0.1
    classification_groups: str = "noise_configs"  # "noise_configs" | "difficulty"
    ner_metric: str = "token_acc"  # "token_acc" | "span_f1"
    budget_mode: str = "remaining"  # "remaining" | "per_segment"
    shuffle_groups: bool = False


# Cached noise recipes for dynamically generated curriculum groups.
NOISE_TYPE_CONFIGS: List[Dict[str, object]] = [
    {
        "name": "clean",
        "easy_frac": 1.0,
        "medium_frac": 0.0,
        "hard_frac": 0.0,
        "enable_blur": False,
        "enable_affine": False,
        "enable_color": False,
        "enable_gaussian": False,
        "enable_erasing": False,
        "p_med_label": 0.0,
        "p_hard_label": 0.0,
    },
    {
        "name": "blur_only",
        "easy_frac": 0.55,
        "medium_frac": 0.25,
        "hard_frac": 0.20,
        "enable_blur": True,
        "enable_affine": False,
        "enable_color": False,
        "enable_gaussian": False,
        "enable_erasing": False,
        "p_med_label": 0.05,
        "p_hard_label": 0.15,
    },
    {
        "name": "affine_only",
        "easy_frac": 0.55,
        "medium_frac": 0.25,
        "hard_frac": 0.20,
        "enable_blur": False,
        "enable_affine": True,
        "enable_color": False,
        "enable_gaussian": False,
        "enable_erasing": False,
        "p_med_label": 0.05,
        "p_hard_label": 0.15,
    },
    {
        "name": "color_only",
        "easy_frac": 0.55,
        "medium_frac": 0.25,
        "hard_frac": 0.20,
        "enable_blur": False,
        "enable_affine": False,
        "enable_color": True,
        "enable_gaussian": False,
        "enable_erasing": False,
        "p_med_label": 0.05,
        "p_hard_label": 0.15,
    },
    {
        "name": "gaussian_only",
        "easy_frac": 0.5,
        "medium_frac": 0.3,
        "hard_frac": 0.2,
        "enable_blur": False,
        "enable_affine": False,
        "enable_color": False,
        "enable_gaussian": True,
        "enable_erasing": False,
        "p_med_label": 0.05,
        "p_hard_label": 0.2,
        "gaussian_std": 0.08,
    },
    {
        "name": "erasing_only",
        "easy_frac": 0.55,
        "medium_frac": 0.25,
        "hard_frac": 0.20,
        "enable_blur": False,
        "enable_affine": False,
        "enable_color": False,
        "enable_gaussian": False,
        "enable_erasing": True,
        "p_med_label": 0.05,
        "p_hard_label": 0.2,
    },
    {
        "name": "label_flip_only",
        "easy_frac": 0.6,
        "medium_frac": 0.25,
        "hard_frac": 0.15,
        "enable_blur": False,
        "enable_affine": False,
        "enable_color": False,
        "enable_gaussian": False,
        "enable_erasing": False,
        "p_med_label": 0.15,
        "p_hard_label": 0.4,
    },
    {
        "name": "blur_affine",
        "easy_frac": 0.45,
        "medium_frac": 0.35,
        "hard_frac": 0.20,
        "enable_blur": True,
        "enable_affine": True,
        "enable_color": False,
        "enable_gaussian": False,
        "enable_erasing": False,
        "p_med_label": 0.08,
        "p_hard_label": 0.2,
    },
    {
        "name": "blur_color",
        "easy_frac": 0.45,
        "medium_frac": 0.35,
        "hard_frac": 0.20,
        "enable_blur": True,
        "enable_affine": False,
        "enable_color": True,
        "enable_gaussian": False,
        "enable_erasing": False,
        "p_med_label": 0.1,
        "p_hard_label": 0.25,
    },
    {
        "name": "blur_gaussian",
        "easy_frac": 0.45,
        "medium_frac": 0.35,
        "hard_frac": 0.20,
        "enable_blur": True,
        "enable_affine": False,
        "enable_color": False,
        "enable_gaussian": True,
        "enable_erasing": False,
        "p_med_label": 0.1,
        "p_hard_label": 0.3,
    },
    {
        "name": "color_gaussian",
        "easy_frac": 0.45,
        "medium_frac": 0.35,
        "hard_frac": 0.20,
        "enable_blur": False,
        "enable_affine": False,
        "enable_color": True,
        "enable_gaussian": True,
        "enable_erasing": False,
        "p_med_label": 0.1,
        "p_hard_label": 0.3,
    },
    {
        "name": "affine_color",
        "easy_frac": 0.45,
        "medium_frac": 0.35,
        "hard_frac": 0.20,
        "enable_blur": False,
        "enable_affine": True,
        "enable_color": True,
        "enable_gaussian": False,
        "enable_erasing": False,
        "p_med_label": 0.1,
        "p_hard_label": 0.25,
    },
    {
        "name": "affine_gaussian",
        "easy_frac": 0.4,
        "medium_frac": 0.35,
        "hard_frac": 0.25,
        "enable_blur": False,
        "enable_affine": True,
        "enable_color": False,
        "enable_gaussian": True,
        "enable_erasing": False,
        "p_med_label": 0.1,
        "p_hard_label": 0.3,
    },
    {
        "name": "color_erasing",
        "easy_frac": 0.4,
        "medium_frac": 0.35,
        "hard_frac": 0.25,
        "enable_blur": False,
        "enable_affine": False,
        "enable_color": True,
        "enable_gaussian": False,
        "enable_erasing": True,
        "p_med_label": 0.1,
        "p_hard_label": 0.3,
    },
    {
        "name": "blur_affine_color",
        "easy_frac": 0.4,
        "medium_frac": 0.35,
        "hard_frac": 0.25,
        "enable_blur": True,
        "enable_affine": True,
        "enable_color": True,
        "enable_gaussian": False,
        "enable_erasing": False,
        "p_med_label": 0.12,
        "p_hard_label": 0.35,
    },
    {
        "name": "all_noise",
        "easy_frac": 0.35,
        "medium_frac": 0.4,
        "hard_frac": 0.25,
        "enable_blur": True,
        "enable_affine": True,
        "enable_color": True,
        "enable_gaussian": True,
        "enable_erasing": True,
        "p_med_label": 0.15,
        "p_hard_label": 0.45,
    },
]


class MixedDataset(Dataset):
    """Lightweight view over multiple datasets using explicit (dataset_idx, example_idx) tuples."""

    def __init__(self, datasets: List[torch.utils.data.Dataset], pairs: List[Tuple[int, int]]):
        self.datasets = datasets
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        ds_idx, ex_idx = self.pairs[idx]
        ds_idx = max(0, min(ds_idx, len(self.datasets) - 1))
        dataset = self.datasets[ds_idx]
        ex_idx = ex_idx % max(1, len(dataset))
        return dataset[ex_idx]


class StudentEnv:
    """
    Real teacher-student environment:
      - loads dataset + model from YAML
      - computes per-task budget B0 = budget_multiplier * num_epochs * |train|
      - MAESTRO actions (w_t, eta_t, u_t) control:
          * difficulty mixture (w_t)
          * learning rate (eta_t)
          * usage of remaining budget (u_t)

    Budget calculation (MAESTRO §3.1):
      B0 = budget_multiplier * num_epochs * |train_dataset|
      B0_actual = B0 * (1 + Uniform(-jitter_frac, +jitter_frac))
    This matches the budget used by baseline curricula; episodes consume budget
    via m_t = floor(u_t * B_t) with remaining_budget updated accordingly.
    """

    FIXED_PROBE_SIZE = 64
    FIXED_PROBE_BATCHES = 1

    def __init__(self, cfg: StudentEnvConfig):
        self.cfg = cfg
        self.device = cfg.device
        self.rng = random.Random(cfg.seed)

        import yaml

        with open(cfg.config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        self.training_cfg = self.config.get("training", {})
        self.dataset_cfg = self.config.get("dataset", {})
        self.model_cfg = self.config.get("model", {})

        # Per-episode jitter: slightly vary tiny YOLO width/depth so g_model is not constant.
        if self.cfg.task_type == "detection" and (self.model_cfg.get("name") == "tiny_yolo"):
            width_base = float(self.model_cfg.get("width_mult", 1.0))
            width_jitter = self.rng.uniform(0.9, 1.1)
            self.model_cfg["width_mult"] = max(0.5, width_base * width_jitter)
            extra_flag = bool(self.model_cfg.get("extra_block", False))
            self.model_cfg["extra_block"] = extra_flag or (self.rng.random() < 0.3)
            self.config["model"] = self.model_cfg

        # Per-episode jitter: perturb difficulty ratios so group sizes change (affects g_data).
        if self.cfg.task_type == "detection":
            noise_cfg = dict(self.config.get("noise", {}))
            easy = float(noise_cfg.get("easy_frac", 0.6))
            med = float(noise_cfg.get("medium_frac", 0.25))
            hard = float(noise_cfg.get("hard_frac", 0.15))
            jitter = 0.05
            easy += self.rng.uniform(-jitter, jitter)
            med += self.rng.uniform(-jitter, jitter)
            hard += self.rng.uniform(-jitter, jitter)
            min_floor = 0.05
            easy = max(min_floor, easy)
            med = max(min_floor, med)
            hard = max(min_floor, hard)
            total = easy + med + hard
            easy /= total
            med /= total
            hard /= total
            noise_cfg.update({"easy_frac": easy, "medium_frac": med, "hard_frac": hard})
            self.config["noise"] = noise_cfg

        # For meta-training use noisy variants to match curriculum baselines.
        variant = "noisy"

        # Build datasets
        self.base_train_dataset = None
        self.train_dataset = None
        self.train_datasets: List[torch.utils.data.Dataset] = []
        self.val_dataset = None
        if self.cfg.task_type == "classification":
            train_ds, self.val_dataset = get_dataset(self.config, variant=variant)
            self.train_dataset = train_ds
            self.base_train_dataset = getattr(train_ds, "base_dataset", train_ds)
        else:
            self.train_dataset, self.val_dataset = get_dataset(self.config, variant=variant)
            self.base_train_dataset = self.train_dataset

        # Ensure dataset config carries required fields (e.g., for NER models).
        if self.cfg.task_type == "ner":
            self.dataset_cfg.setdefault("vocab_size", getattr(self.train_dataset, "vocab_size", None))
            self.dataset_cfg.setdefault("num_tags", getattr(self.train_dataset, "num_tags", None))
            self.dataset_cfg.setdefault("padding_idx", getattr(self.train_dataset, "pad_id", 0))
            self.dataset_cfg.setdefault("label_pad_id", self.dataset_cfg.get("label_pad_id", -100))
        self.config["dataset"] = self.dataset_cfg

        # Build model
        self.model = get_model(self.config).to(self.device)

        # Running gradient stats (global EMA over all mini-batches within a segment)
        self.global_grad_ema = None
        self.grad_ema_beta = 0.9
        self.grad_norm_history: List[float] = []
        self.nll_history_per_group: Dict[str, List[float]] = {}
        self.max_history_length = 200

        # Optimizer
        lr = self.training_cfg.get("learning_rate", 1e-3)
        weight_decay = self.training_cfg.get("weight_decay", 0.0)
        self.lr_init = lr
        self.weight_decay = weight_decay
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        # Base loader settings; segment loaders are rebuilt per action using with-replacement sampling.
        self.batch_size = self.training_cfg.get("batch_size", 128 if self.cfg.task_type != "detection" else 32)
        self.num_workers = self.training_cfg.get("num_workers", 2)
        train_collate = None
        val_collate = None
        if self.cfg.task_type == "detection":
            train_collate = detection_collate_shapes
            val_collate = detection_collate_shapes
        elif self.cfg.task_type == "ner":
            train_collate = lambda batch: ner_collate_fn(
                batch,
                pad_id=self.dataset_cfg.get("padding_idx", 0),
                label_pad_id=self.dataset_cfg.get("label_pad_id", -100),
            )
            val_collate = train_collate

        # Add worker_init_fn that enables faulthandler and logs signals for debugging worker deaths.
        self._base_train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.device.type == "cuda",
            collate_fn=train_collate,
            worker_init_fn=self._dataloader_worker_init("base_train"),
        )
        self._val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.device.type == "cuda",
            collate_fn=val_collate,
            worker_init_fn=self._dataloader_worker_init("val"),
        )

        # Budget: B0 = multiplier * num_epochs * |train|
        self.num_epochs = int(self.training_cfg.get("num_epochs", 5))
        self.train_size = len(self.base_train_dataset)
        self.base_budget0 = int(self.cfg.budget_multiplier * self.num_epochs * self.train_size)
        self.remaining_budget = self.base_budget0
        self.horizon = self.cfg.horizon
        self.budget_jitter_frac = max(0.0, float(self.cfg.budget_jitter_frac))
        self.ema_beta = float(self.training_cfg.get("ema_beta", 0.9))
        self.mix_entropy_coef = float(self.training_cfg.get("mix_entropy_coef", 0.01))
        self.action_barrier_coef = float(self.training_cfg.get("action_barrier_coef", 0.0))
        self.usage_extreme_bonus = float(self.training_cfg.get("usage_extreme_bonus", 0.05))
        self.action_eta_min = float(self.training_cfg.get("action_eta_min", 5e-6))
        self.action_eta_max = float(self.training_cfg.get("action_eta_max", 2e-1))

        # Book-keeping for grouped state
        self.step_idx = 0
        self.current_macro = 0.0
        self.prev_macro = 0.0
        self.last_lr = lr
        self.grad_norm_ema = 1.0
        self.last_grad_cos = 0.0
        self.val_losses: List[float] = []
        self.val_loss_ema: float | None = None
        self.train_loss_ema: float | None = None
        self.val_loss_trace: List[float] = []
        self.last_update_ratio_ema: float = 0.0

        # Curriculum groups (datasets or difficulties)
        self.group_names: List[str] = []
        self.index_groups: Dict[str, List[int]] = {}
        self._group_dataset_map: Dict[str, torch.utils.data.Dataset] = {}
        self.episode_seed = self.cfg.seed
        self._episode_counter = 0
        self.per_group_scores: Dict[str, float] = {g: 0.0 for g in self.group_names}
        self.last_seg_train_loss = 0.0
        self.prev_grad_vec: torch.Tensor | None = None
        self.grad_ema: torch.Tensor | None = None
        self.last_update_ratio = 0.0
        self.z_ema: Dict[str, torch.Tensor] = {}
        # Fixed probe indices per group to keep probes stable across segments
        self.probe_indices_by_group: Dict[str, List[int]] = self._build_probe_indices()
        # Model stats cache (structural, inexpensive to reuse across steps)
        self._model_stats: Dict[str, float] | None = None

    # ---------- helpers ----------

    def _base_image_transforms(self) -> Tuple[transforms.Compose, transforms.Compose | None, transforms.Compose]:
        """
        Return (pre_noise_transform, post_transform, clean_transform) for image datasets.
        The clean_transform is applied to easy examples; medium/hard builds on the
        pre/post pair for configurable noise recipes.
        """
        name = (self.dataset_cfg.get("name") or "").lower()
        if name == "cifar10":
            pre = transforms.Compose([transforms.ToTensor()])
            norm = transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
            clean = transforms.Compose([transforms.ToTensor(), norm])
            return pre, norm, clean
        # MNIST-like datasets: simple tensor conversion.
        pre = transforms.Compose([transforms.ToTensor()])
        return pre, None, pre

    def _build_noise_dataset(self, noise_cfg: Dict[str, object], seed: int) -> torch.utils.data.Dataset:
        """Create a NoisyDifficultyDataset with a specific noise recipe."""
        if self.base_train_dataset is None:
            return self.train_dataset

        pre_transform, post_transform, clean_transform = self._base_image_transforms()
        flags = {
            "enable_blur": bool(noise_cfg.get("enable_blur", False)),
            "enable_affine": bool(noise_cfg.get("enable_affine", False)),
            "enable_color": bool(noise_cfg.get("enable_color", False)),
            "enable_gaussian": bool(noise_cfg.get("enable_gaussian", False)),
            "enable_erasing": bool(noise_cfg.get("enable_erasing", False)),
        }
        gaussian_std = float(noise_cfg.get("gaussian_std", 0.08))

        medium_transform = make_medium_transform(
            pre_transform,
            post_transform=post_transform,
            gaussian_std=gaussian_std,
            **flags,
        )
        hard_transform = make_hard_transform(
            pre_transform,
            post_transform=post_transform,
            gaussian_std=max(gaussian_std, 0.1),
            **flags,
        )

        easy_frac = float(noise_cfg.get("easy_frac", 0.6))
        medium_frac = float(noise_cfg.get("medium_frac", 0.25))
        hard_frac = float(noise_cfg.get("hard_frac", 0.15))
        total = easy_frac + medium_frac + hard_frac
        if total <= 0:
            easy_frac, medium_frac, hard_frac = 0.6, 0.25, 0.15
            total = 1.0
        easy_frac /= total
        medium_frac /= total
        hard_frac /= total

        return NoisyDifficultyDataset(
            base_dataset=self.base_train_dataset,
            base_transform=clean_transform,
            medium_transform=medium_transform,
            hard_transform=hard_transform,
            easy_frac=easy_frac,
            medium_frac=medium_frac,
            hard_frac=hard_frac,
            p_med_label=float(noise_cfg.get("p_med_label", 0.1)),
            p_hard_label=float(noise_cfg.get("p_hard_label", 0.3)),
            num_classes=self.dataset_cfg.get("num_classes", 10),
            seed=seed,
        )

    def _sample_noise_configs(self, num_groups: int, episode_rng: random.Random) -> List[Dict[str, object]]:
        """Select clean + all-noise configs with middle configs sampled from the cache."""
        if num_groups <= 1:
            return [NOISE_TYPE_CONFIGS[0]]
        clean_cfg = NOISE_TYPE_CONFIGS[0]
        all_cfg = NOISE_TYPE_CONFIGS[-1]
        pool = NOISE_TYPE_CONFIGS[1:-1]
        pool_copy = list(pool)
        episode_rng.shuffle(pool_copy)
        middle_needed = max(0, num_groups - 2)
        middle = pool_copy[:middle_needed]
        configs = [clean_cfg, *middle]
        if len(configs) < num_groups:
            configs.append(all_cfg)
        else:
            configs[-1] = all_cfg
        return configs[:num_groups]

    def _build_groups(self) -> Tuple[List[str], Dict[str, List[int]]]:
        """
        Build permutation-invariant groups the policy can mix over.
        Priority: dataset difficulties if present; otherwise create deterministic pseudo-groups.
        """
        diffs = getattr(self.train_dataset, "difficulties", None)
        if diffs:
            groups: Dict[str, List[int]] = {}
            for idx, diff in enumerate(diffs):
                key = diff if isinstance(diff, str) else getattr(diff, "value", str(diff))
                groups.setdefault(key, []).append(idx)
            names = sorted(groups.keys())
            return names, groups

        # Fallback: create 3-6 pseudo-groups (sampled) by hashing index to buckets to ensure N>1.
        num_groups = self.rng.randint(3, 6)
        groups = {f"group_{i}": [] for i in range(num_groups)}
        for idx in range(len(self.train_dataset)):
            bucket = idx % num_groups
            groups[f"group_{bucket}"].append(idx)
        return list(groups.keys()), groups

    def _shuffle_groups_invariant(self) -> None:
        """Randomly permute groups to exercise permutation invariance."""
        items = list(self.index_groups.items())
        self.rng.shuffle(items)
        self.group_names = [k for k, _ in items]
        self.index_groups = {k: v for k, v in items}
        self._group_dataset_map = {k: self._group_dataset_map.get(k) for k in self.group_names}

    def _build_probe_indices(self) -> Dict[str, List[int]]:
        """Choose a fixed, small probe set per group to keep observations stable."""
        probe = {}
        probe_size = self.FIXED_PROBE_SIZE
        for g, idxs in self.index_groups.items():
            if not idxs:
                probe[g] = []
                continue
            k = min(len(idxs), probe_size)
            probe[g] = self.rng.sample(list(idxs), k=k)
        return probe

    def _probe_subset_for_group(self, name: str, probe_per_group: int | None = None) -> List[int]:
        """
        Return a stable probe subset for a group, falling back to global sampling
        so every group always has a descriptor.
        """
        if probe_per_group is None:
            probe_per_group = self.FIXED_PROBE_SIZE
        idxs = self.probe_indices_by_group.get(name) or []
        if idxs:
            return idxs[:probe_per_group]
        dataset = self._group_dataset_map.get(name)
        if dataset is None or len(dataset) == 0:
            return []
        # Deterministic fallback using a group-specific seed.
        fallback_rng = random.Random(hash((name, self.cfg.seed)) & 0xFFFFFFFF)
        k = min(len(dataset), probe_per_group)
        return fallback_rng.sample(list(range(len(dataset))), k)

    def _align_action_w(self, w_t: torch.Tensor) -> torch.Tensor:
        """Ensure action weights align with the number of groups without dropping any."""
        w_vec = w_t.detach().cpu().flatten()
        n = len(self.group_names)
        if w_vec.numel() < n:
            pad = torch.full((n - w_vec.numel(),), 1.0 / max(n, 1))
            w_vec = torch.cat([w_vec, pad], dim=0)
        elif w_vec.numel() > n:
            w_vec = w_vec[:n]
        if float(w_vec.sum()) <= 0.0:
            w_vec = torch.ones(n)
        return w_vec / (w_vec.sum() + 1e-8)

    def _action_barrier(self, usage: float, lr_value: float) -> float:
        """Simple barrier to discourage boundary hugging for usage/LR."""
        eps = 1e-6
        lr_min, lr_max = self.action_eta_min, self.action_eta_max
        penalty = 0.0
        penalty += -math.log(max(eps, usage)) - math.log(max(eps, 1.0 - usage))
        penalty += -math.log(max(eps, lr_value - lr_min)) - math.log(max(eps, lr_max - lr_value))
        return self.action_barrier_coef * penalty

    def _reset_budget(self) -> None:
        """
        Reset episode budget with optional jitter.

        Base budget: B0 = budget_multiplier * num_epochs * |train|
        Actual budget: B0 * (1 + jitter), where jitter ~ U(-frac, +frac)
        """
        jitter = self.rng.uniform(-self.budget_jitter_frac, self.budget_jitter_frac)
        budget = int(self.base_budget0 * (1.0 + jitter))
        budget = max(1, budget)
        self.budget0 = budget
        self.remaining_budget = budget

    def _dataset_sizes_by_group(self) -> Dict[str, int]:
        sizes: Dict[str, int] = {}
        for g in self.group_names:
            if g in self._group_dataset_map:
                sizes[g] = len(self._group_dataset_map[g])
            elif g in self.index_groups:
                sizes[g] = len(self.index_groups[g])
        return sizes

    def _longest_param_path(self, module: torch.nn.Module) -> int:
        """Depth of the longest path of parameterized modules."""
        children = list(module.children())
        has_params = any(p.requires_grad for p in module.parameters(recurse=False))
        if not children:
            return 1 if has_params else 0
        child_depths = [self._longest_param_path(ch) for ch in children]
        return (1 if has_params else 0) + (max(child_depths) if child_depths else 0)

    def _dataloader_worker_init(self, tag: str):
        """
        Build a picklable worker_init_fn for DataLoader workers.
        """
        return functools.partial(_worker_init, tag)

    def _estimate_flops(self) -> float:
        """
        Rough forward FLOPs estimate using a single mini-batch and conv/linear hooks.
        Falls back to 2 * num_params if shapes are unavailable.
        """
        num_params = sum(p.numel() for p in self.model.parameters())
        try:
            sample_batch = next(iter(self._base_train_loader))
        except Exception:
            return float(2 * num_params)

        self.model.eval()
        flops_acc = 0.0

        def hook(module, inputs, output):
            nonlocal flops_acc
            try:
                if isinstance(module, torch.nn.Conv2d):
                    out = output
                    if isinstance(out, (list, tuple)):
                        out = out[0]
                    if out is None:
                        return
                    out_h, out_w = out.shape[-2], out.shape[-1]
                    kernel_ops = module.kernel_size[0] * module.kernel_size[1] * (module.in_channels / module.groups)
                    flops_acc += float(kernel_ops * module.out_channels * out_h * out_w)
                elif isinstance(module, torch.nn.Linear):
                    flops_acc += float(module.in_features * module.out_features)
            except Exception:
                pass

        hooks = []
        for m in self.model.modules():
            if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
                hooks.append(m.register_forward_hook(hook))
        try:
            with torch.no_grad():
                if self.cfg.task_type == "classification":
                    images, _labels = sample_batch
                    _ = self.model(images.to(self.device))
                elif self.cfg.task_type == "detection":
                    if len(sample_batch) == 3:
                        images, _targets, _diffs = sample_batch
                    else:
                        images, _targets = sample_batch
                    _ = self.model(images.to(self.device))
                else:  # ner
                    tokens, _labels, lengths = sample_batch[:3]
                    _ = self.model(tokens.to(self.device), lengths=lengths.to(self.device))
        except Exception:
            flops_acc = float(2 * num_params)
        finally:
            for h in hooks:
                h.remove()

        # Forward only; multiply by 2 to account for backward as a coarse proxy.
        if flops_acc <= 0:
            flops_acc = float(2 * num_params)
        return float(2.0 * flops_acc)

    def _precompute_model_stats(self) -> None:
        """Cache structural model features that do not change across steps."""
        num_params = sum(p.numel() for p in self.model.parameters())
        longest_depth = max(1, self._longest_param_path(self.model))
        widths = [p.numel() for _, p in self.model.named_parameters() if p.ndim > 1] or [num_params]
        widths_sorted = sorted(widths)
        median_width = widths_sorted[len(widths_sorted) // 2]
        flops_est = self._estimate_flops()
        self._model_stats = {
            "num_params": float(num_params),
            "longest_depth": float(longest_depth),
            "median_width": float(median_width),
            "flops_est": float(flops_est),
        }

    # ---------- grouped state computation ----------

    def _compute_g_model(self) -> torch.Tensor:
        if self._model_stats is None:
            self._precompute_model_stats()
        stats = self._model_stats or {}
        num_params = stats.get("num_params", 1.0)
        flops = stats.get("flops_est", 2.0 * num_params)
        depth = stats.get("longest_depth", 1.0)
        median_width = stats.get("median_width", num_params)
        # Sparsity via robust threshold (small-magnitude mass around median/IQR)
        with torch.no_grad():
            weights = torch.cat([p.detach().view(-1) for p in self.model.parameters() if p.requires_grad])
            mags = weights.abs()
            if mags.numel() > 0:
                med = torch.quantile(mags, 0.5)
                q25 = torch.quantile(mags, 0.25)
                q75 = torch.quantile(mags, 0.75)
                iqr = q75 - q25
                thresh = torch.clamp(med - 0.5 * iqr, min=1e-6)
                sparsity = float((mags < thresh).float().mean().item())
                sparsity = max(0.0, min(1.0, sparsity))
            else:
                sparsity = 0.0
        feats = [
            math.log(num_params + 1e-8),
            math.log(flops + 1e-8),
            float(depth),
            math.log(max(1.0, median_width)),
            float(sparsity),
        ]
        return torch.tensor(feats, device=self.device, dtype=torch.float32)

    def _compute_g_progress(self) -> torch.Tensor:
        t_over_H = float(self.step_idx) / float(max(1, self.horizon))
        B_over_B0 = float(self.remaining_budget) / float(max(1, self.budget0))
        pg = self.optimizer.param_groups[0]
        lr_now = float(pg.get("lr", self.last_lr))
        betas = pg.get("betas", (0.9, 0.999))
        momentum = float(betas[0]) if isinstance(betas, (list, tuple)) else float(betas)
        log_wd = math.log(pg.get("weight_decay", self.training_cfg.get("weight_decay", 1e-4)) + 1e-8)
        val_loss = self.val_loss_ema if self.val_loss_ema is not None else (self.val_losses[-1] if self.val_losses else 1.0)
        train_loss = self.train_loss_ema if self.train_loss_ema is not None else self.last_seg_train_loss
        train_minus_val = train_loss - val_loss
        val_slope = 0.0
        if len(self.val_loss_trace) >= 2:
            recent_trace = self.val_loss_trace[-5:]
            if len(recent_trace) >= 2:
                xs = list(range(len(recent_trace)))
                ys = recent_trace
                n = float(len(xs))
                mean_x = sum(xs) / n
                mean_y = sum(ys) / n
                num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
                den = sum((x - mean_x) ** 2 for x in xs) + 1e-8
                val_slope = num / den
        # Update-size proxy using last parameter norm change
        upr = self.last_update_ratio_ema
        cos_grad = self.last_grad_cos
        log_gradnorm_ema = math.log(self.grad_norm_ema + 1e-8)
        feats = [
            t_over_H,
            B_over_B0,
            lr_now,
            momentum,
            log_wd,
            float(val_loss),
            train_minus_val,
            float(val_slope),
            upr,
            cos_grad,
            log_gradnorm_ema,
        ]
        return torch.tensor(feats, device=self.device, dtype=torch.float32)

    def _compute_z_list(self) -> List[torch.Tensor]:
        sizes = self._dataset_sizes_by_group()
        z_list: List[torch.Tensor] = []
        probe_per_group = self.FIXED_PROBE_SIZE
        probe_batches = self.FIXED_PROBE_BATCHES
        prev_mode = self.model.training
        # Keep gradients enabled for probes (e.g., RNNs need train mode for backward).
        self.model.train()
        # Helper: logits-based ECE-5
        def _ece5_from_logits(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int | None = None) -> float:
            with torch.no_grad():
                probs = torch.softmax(logits, dim=-1)
                conf, preds = probs.max(dim=-1)
                valid_mask = torch.ones_like(labels, dtype=torch.bool)
                if ignore_index is not None:
                    valid_mask = labels != ignore_index
                if valid_mask.sum() == 0:
                    return 0.1
                conf = conf[valid_mask]
                preds = preds[valid_mask]
                labels_valid = labels[valid_mask]
                bins = torch.linspace(0.0, 1.0, steps=6, device=logits.device)
                ece = torch.tensor(0.0, device=logits.device)
                for i in range(5):
                    mask = (conf >= bins[i]) & (conf < bins[i + 1])
                    if mask.sum() == 0:
                        continue
                    avg_conf = conf[mask].mean()
                    acc = (preds[mask] == labels_valid[mask]).float().mean()
                    ece = ece + torch.abs(acc - avg_conf) * (mask.float().mean())
                return float(ece.item())
        def _ece5_binary(probs: torch.Tensor, labels: torch.Tensor) -> float:
            with torch.no_grad():
                probs = probs.flatten()
                labels = labels.float().flatten()
                bins = torch.linspace(0.0, 1.0, steps=6, device=probs.device)
                ece = torch.tensor(0.0, device=probs.device)
                for i in range(5):
                    mask = (probs >= bins[i]) & (probs < bins[i + 1])
                    if mask.sum() == 0:
                        continue
                    avg_conf = probs[mask].mean()
                    acc = (labels[mask] > 0.5).float().mean()
                    ece = ece + torch.abs(acc - avg_conf) * (mask.float().mean())
                return float(ece.item())

        def _effective_rank(matrix: torch.Tensor) -> float:
            # matrix: (B, D)
            if matrix.numel() == 0:
                return 1.0
            mat = matrix - matrix.mean(dim=0, keepdim=True)
            cov = mat.t().matmul(mat) / max(1, mat.shape[0] - 1)
            # Clamp to keep numerics stable; fall back with jitter if eigendecomposition fails
            try:
                eigvals = torch.linalg.eigvalsh(cov)
            except torch.linalg.LinAlgError:
                trace = torch.trace(cov).abs()
                jitter_scale = float(trace.item()) / max(1, cov.shape[0]) * 1e-6
                eye = torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
                try:
                    eigvals = torch.linalg.eigvalsh(cov + jitter_scale * eye)
                except torch.linalg.LinAlgError:
                    # Last resort: use singular values of the centered matrix
                    svals = torch.linalg.svdvals(mat)
                    eigvals = (svals ** 2) / max(1, mat.shape[0] - 1)
            eigvals = eigvals.clamp(min=1e-8)
            trace = eigvals.sum()
            denom = (eigvals ** 2).sum() + 1e-8
            return float((trace * trace / denom).item())

        def _cos_to_ref(vec: torch.Tensor, ref: torch.Tensor | None) -> float:
            if vec is None or ref is None:
                return 0.0
            if vec.numel() == 0 or ref.numel() == 0:
                return 0.0
            m = min(vec.numel(), ref.numel())
            return float(F.cosine_similarity(vec[:m], ref[:m].to(vec.device), dim=0, eps=1e-8).item())

        for name in self.group_names:
            dataset = self._group_dataset_map.get(name)
            if dataset is None:
                continue
            indices = self._probe_subset_for_group(name, probe_per_group)
            subset = Subset(dataset, indices)
            loader = DataLoader(
                subset,
                batch_size=max(1, min(len(subset), probe_per_group)),
                shuffle=False,
                num_workers=0,
                collate_fn=self._collate_for_task(),
            )
            mean_nll = 0.0
            entropies: List[float] = []
            per_sample_nll: List[float] = []
            grad_norm = max(1e-3, self.grad_norm_ema)
            cos_grad = 0.0
            eff_rank = 1.0
            ece5 = 0.1
            batches_seen = 0
            for batch in loader:
                if batches_seen >= probe_batches:
                    break
                if self.cfg.task_type == "classification":
                    images, labels = batch
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    self.model.zero_grad(set_to_none=True)
                    logits = self.model(images)
                    probs = torch.softmax(logits, dim=-1)
                    entropies.extend(
                        (-probs * torch.log(probs + 1e-8)).sum(dim=-1).detach().cpu().tolist()
                    )
                    nll = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
                    per_sample_nll.extend(nll.detach().cpu().tolist())
                    grad_list = torch.autograd.grad(nll.mean(), [p for p in self.model.parameters() if p.requires_grad], allow_unused=True)
                    grad_chunks = [g.detach().flatten() for g in grad_list if g is not None and g.numel() > 0]
                    grad_vec = torch.cat(grad_chunks) if grad_chunks else torch.tensor([], device=self.device)
                    if grad_vec.numel() > 0:
                        if grad_vec.numel() > 50000:
                            grad_vec = grad_vec[:50000]
                        grad_norm = max(grad_norm, float(grad_vec.norm().item()))
                        if self.global_grad_ema is not None:
                            m = min(grad_vec.numel(), self.global_grad_ema.numel())
                            grad_vec_trunc = grad_vec[:m]
                            global_grad_trunc = self.global_grad_ema[:m].to(grad_vec.device)
                            cos_grad = float(
                                F.cosine_similarity(
                                    grad_vec_trunc.view(1, -1),
                                    global_grad_trunc.view(1, -1),
                                    dim=1,
                                    eps=1e-8,
                                ).item()
                            )
                        else:
                            cos_grad = _cos_to_ref(
                                grad_vec, self.grad_ema if self.grad_ema is not None else self.prev_grad_vec
                            )
                        self.last_grad_cos = 0.9 * self.last_grad_cos + 0.1 * cos_grad
                    eff_rank = _effective_rank(logits.detach())
                    ece5 = _ece5_from_logits(logits, labels)
                elif self.cfg.task_type == "ner":
                    tokens, labels, lengths = batch[:3]
                    tokens = tokens.to(self.device)
                    labels = labels.to(self.device)
                    lengths = lengths.to(self.device)
                    self.model.zero_grad(set_to_none=True)
                    emissions = self.model(tokens, lengths=lengths)
                    probs = torch.softmax(emissions, dim=-1)
                    entropies.extend(
                        (-probs * torch.log(probs + 1e-8)).sum(dim=-1).detach().cpu().view(-1).tolist()
                    )
                    flat_labels = labels.view(-1)
                    ce = torch.nn.functional.cross_entropy(
                        emissions.view(-1, emissions.size(-1)),
                        flat_labels,
                        ignore_index=self.dataset_cfg.get("label_pad_id", -100),
                        reduction="none",
                    )
                    per_sample_nll.extend([float(x) for x in ce.detach().cpu().view(-1)])
                    grad_list = torch.autograd.grad(ce.mean(), [p for p in self.model.parameters() if p.requires_grad], allow_unused=True)
                    grad_chunks = [g.detach().flatten() for g in grad_list if g is not None and g.numel() > 0]
                    grad_vec = torch.cat(grad_chunks) if grad_chunks else torch.tensor([], device=self.device)
                    if grad_vec.numel() > 0:
                        if grad_vec.numel() > 50000:
                            grad_vec = grad_vec[:50000]
                        grad_norm = max(grad_norm, float(grad_vec.norm().item()))
                        if self.global_grad_ema is not None:
                            m = min(grad_vec.numel(), self.global_grad_ema.numel())
                            grad_vec_trunc = grad_vec[:m]
                            global_grad_trunc = self.global_grad_ema[:m].to(grad_vec.device)
                            cos_grad = float(
                                F.cosine_similarity(
                                    grad_vec_trunc.view(1, -1),
                                    global_grad_trunc.view(1, -1),
                                    dim=1,
                                    eps=1e-8,
                                ).item()
                            )
                        else:
                            cos_grad = _cos_to_ref(
                                grad_vec, self.grad_ema if self.grad_ema is not None else self.prev_grad_vec
                            )
                        self.last_grad_cos = 0.9 * self.last_grad_cos + 0.1 * cos_grad
                    eff_rank = _effective_rank(emissions.detach().view(emissions.size(0), -1))
                    ece5 = _ece5_from_logits(emissions.view(-1, emissions.size(-1)), flat_labels, ignore_index=self.dataset_cfg.get("label_pad_id", -100))
                else:  # detection -> use objectness/class entropies + loss proxy
                    if len(batch) == 3:
                        images, targets, _diffs = batch
                    else:
                        images, targets = batch
                    images = images.to(self.device)
                    targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
                    with torch.no_grad():
                        outputs = self.model(images)
                    if isinstance(outputs, dict) and "pred" in outputs:
                        outputs_tensor = outputs["pred"]
                    elif isinstance(outputs, (list, tuple)):
                        outputs_tensor = outputs[0]
                    else:
                        outputs_tensor = outputs
                    # Objectness entropy across grid
                    obj_logits = outputs_tensor[..., 4]
                    obj_probs = torch.sigmoid(obj_logits)
                    obj_ent = (
                        -obj_probs * torch.log(obj_probs + 1e-8)
                        - (1 - obj_probs) * torch.log(1 - obj_probs + 1e-8)
                    )
                    entropies.append(float(obj_ent.mean().item()))
                    # Class entropy on confident cells
                    cls_logits = outputs_tensor[..., 5:]
                    cls_probs = torch.softmax(cls_logits, dim=-1)
                    cls_ent = (-cls_probs * torch.log(cls_probs + 1e-8)).sum(dim=-1)
                    entropies.append(float(cls_ent.mean().item()))
                    flat = outputs_tensor.reshape(outputs_tensor.size(0), -1)
                    if flat.shape[1] > 2048:
                        flat = flat[:, :2048]
                    eff_rank = _effective_rank(flat.detach())
                    loss, _ = detection_loss_shapes(
                        outputs,
                        targets,
                        num_classes=self.dataset_cfg.get("num_classes", 3),
                        device=self.device,
                        weights={
                            "coord": self.training_cfg.get("lambda_coord", 5.0),
                            "obj": self.training_cfg.get("lambda_obj", 1.0),
                            "noobj": self.training_cfg.get("lambda_noobj", 0.5),
                            "cls": self.training_cfg.get("lambda_cls", 1.0),
                        },
                    )
                    per_sample_nll.append(float(loss.item()))
                    grad_norm = max(grad_norm, float(outputs_tensor.detach().norm().item()))
                    try:
                        obj_target, _, cls_target = build_targets_shapes(
                            targets, outputs_tensor.shape[1], device=self.device
                        )
                        ece_obj = _ece5_binary(obj_probs, obj_target)
                        cls_mask = obj_target == 1
                        if cls_mask.any():
                            ece_cls = _ece5_from_logits(cls_logits[cls_mask], cls_target[cls_mask])
                        else:
                            ece_cls = 0.1
                        ece5 = 0.5 * (ece_obj + ece_cls)
                    except Exception:
                        ece5 = 0.1
                batches_seen += 1

            if per_sample_nll:
                vals = torch.tensor(per_sample_nll)
                mean_nll = float(vals.mean().item())
                median_nll = float(torch.quantile(vals, 0.5).item())
                q75 = float(torch.quantile(vals, 0.75).item())
                q25 = float(torch.quantile(vals, 0.25).item())
                iqr_nll = max(0.01, q75 - q25)
            else:
                mean_nll = 1.0
                median_nll = 1.0
                iqr_nll = 0.1
            if name not in self.nll_history_per_group:
                self.nll_history_per_group[name] = []
            self.nll_history_per_group[name].append(median_nll)
            if len(self.nll_history_per_group[name]) > self.max_history_length:
                self.nll_history_per_group[name].pop(0)
            if len(self.nll_history_per_group[name]) >= 10:
                hist_arr = torch.tensor(self.nll_history_per_group[name])
                running_median = float(torch.quantile(hist_arr, 0.5).item())
                running_iqr = float(torch.quantile(hist_arr, 0.75).item() - torch.quantile(hist_arr, 0.25).item())
                running_iqr = max(0.01, running_iqr)
                mean_nll_norm = (mean_nll - running_median) / running_iqr
                iqr_nll_norm = iqr_nll / running_iqr
            else:
                mean_nll_norm = mean_nll
                iqr_nll_norm = iqr_nll
            entropy_mean = float(torch.tensor(entropies).mean().item()) if entropies else 0.5
            # ece5 already computed from logits; fall back if missing
            if ece5 is None:
                ece5 = 0.1
            z_raw = torch.tensor(
                [
                    float(mean_nll_norm),
                    float(iqr_nll_norm),
                    max(0.01, entropy_mean),
                    max(0.01, ece5),
                    math.log(max(1e-3, grad_norm)),
                    float(cos_grad),
                    math.log(max(1.0, eff_rank)),
                    math.log(max(1.0, sizes.get(name, 1))),
                ],
                device=self.device,
                dtype=torch.float32,
            )
            if name in self.z_ema:
                z_raw = self.ema_beta * self.z_ema[name] + (1 - self.ema_beta) * z_raw
            self.z_ema[name] = z_raw.detach()
            z_list.append(z_raw)
        # Restore previous training/eval mode.
        self.model.train(prev_mode)
        return z_list

    def _collate_for_task(self):
        if self.cfg.task_type == "detection":
            return detection_collate_shapes
        if self.cfg.task_type == "ner":
            return lambda batch: ner_collate_fn(
                batch,
                pad_id=self.dataset_cfg.get("padding_idx", 0),
                label_pad_id=self.dataset_cfg.get("label_pad_id", -100),
            )
        return None

    def _compute_val_loss(self) -> float:
        """Compute a validation loss aligned with the paper's progress block."""
        self.model.eval()
        total_loss = 0.0
        total_count = 0
        with torch.no_grad():
            if self.cfg.task_type == "classification":
                for images, labels in self._val_loader:
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    logits = self.model(images)
                    loss = torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
                    total_loss += float(loss.item())
                    total_count += labels.numel()
            elif self.cfg.task_type == "detection":
                weights = {
                    "coord": self.training_cfg.get("lambda_coord", 5.0),
                    "obj": self.training_cfg.get("lambda_obj", 1.0),
                    "noobj": self.training_cfg.get("lambda_noobj", 0.5),
                    "cls": self.training_cfg.get("lambda_cls", 1.0),
                }
                for batch in self._val_loader:
                    if len(batch) == 3:
                        images, targets, _diffs = batch
                    else:
                        images, targets = batch
                    images = images.to(self.device)
                    targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
                    preds = self.model(images)
                    loss, _ = detection_loss_shapes(
                        preds,
                        targets,
                        num_classes=self.dataset_cfg.get("num_classes", 3),
                        device=self.device,
                        weights=weights,
                    )
                    batch_size = images.size(0)
                    total_loss += float(loss.item()) * batch_size
                    total_count += batch_size
            else:  # ner
                for batch in self._val_loader:
                    tokens, labels, lengths = batch[:3]
                    tokens = tokens.to(self.device)
                    labels = labels.to(self.device)
                    lengths = lengths.to(self.device)
                    emissions = self.model(tokens, lengths=lengths)
                    B, T, C = emissions.shape
                    loss = torch.nn.functional.cross_entropy(
                        emissions.view(B * T, C),
                        labels.view(B * T),
                        ignore_index=self.dataset_cfg.get("label_pad_id", -100),
                        reduction="sum",
                    )
                    total_loss += float(loss.item())
                    total_count += B * T
        return total_loss / max(1, total_count)

    def _param_norm(self) -> float:
        with torch.no_grad():
            norms = [p.detach().norm().item() for p in self.model.parameters() if p.requires_grad]
        return sum(norms) / max(1, len(norms))

    # ---------- public API ----------

    def reset(self) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        self._episode_counter += 1
        self.episode_seed = self.cfg.seed + 9973 * self._episode_counter
        self._reset_budget()
        self.step_idx = 0
        self.current_macro = 0.0
        self.prev_macro = 0.0
        self.val_losses = []
        self.grad_norm_ema = 1.0
        self.last_grad_cos = 0.0
        self.prev_grad_vec = None
        self.last_seg_train_loss = 0.0
        self.grad_ema = None
        self.last_update_ratio = 0.0
        self.last_update_ratio_ema = 0.0
        self.val_loss_ema = None
        self.train_loss_ema = None
        self.val_loss_trace = []
        self.z_ema = {}
        self.global_grad_ema = None
        self.grad_norm_history = []
        self.nll_history_per_group = {}

        # Build per-episode datasets/groups for classification (unless explicitly using difficulty groups).
        if (
            self.cfg.task_type == "classification"
            and self.base_train_dataset is not None
            and self.cfg.classification_groups == "noise_configs"
        ):
            episode_rng = random.Random(self.episode_seed)
            num_groups = episode_rng.randint(3, 6)
            configs = self._sample_noise_configs(num_groups, episode_rng)
            self.train_datasets = [
                self._build_noise_dataset(cfg, seed=self.episode_seed + idx) for idx, cfg in enumerate(configs)
            ]
            self.group_names = [str(cfg.get("name", f"group_{idx}")) for idx, cfg in enumerate(configs)]
            self.index_groups = {name: list(range(len(ds))) for name, ds in zip(self.group_names, self.train_datasets)}
            self._group_dataset_map = {name: ds for name, ds in zip(self.group_names, self.train_datasets)}
            # Use the first dataset as the probe source for FLOPs estimation.
            self._base_train_loader = DataLoader(
                self.train_datasets[0],
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                pin_memory=self.device.type == "cuda",
                collate_fn=None,
            )
        else:
            self.train_datasets = [self.train_dataset]
            self.group_names, self.index_groups = self._build_groups()
            self._group_dataset_map = {name: self.train_datasets[0] for name in self.group_names}

        if self.cfg.shuffle_groups:
            self._shuffle_groups_invariant()

        self.per_group_scores = {g: 0.0 for g in self.group_names}
        self.probe_indices_by_group = self._build_probe_indices()

        self._evaluate_and_update_metrics()
        g_model = self._compute_g_model()
        g_progress = self._compute_g_progress()
        z_list = self._compute_z_list()
        return g_model, g_progress, z_list

    def step(
        self,
        w_t: torch.Tensor,
        eta_t: torch.Tensor,
        u_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], float, float, bool, Dict]:
        if self.cfg.budget_mode == "per_segment":
            base_budget = max(1, int(round(float(self.budget0) / max(1, self.horizon))))
        else:
            base_budget = self.remaining_budget
        m_t = max(1, int(round(float(u_t.item()) * float(base_budget)))) if base_budget > 0 else 0
        m_t = min(m_t, self.remaining_budget)
        self.remaining_budget -= m_t
        self.step_idx += 1
        if m_t <= 0:
            g_model = self._compute_g_model()
            g_progress = self._compute_g_progress()
            z_list = self._compute_z_list()
            if self._model_stats is None:
                self._precompute_model_stats()
            stats = self._model_stats or {}
            info = {
                "macro_acc": self.current_macro,
                "spent": 0.0,
                "remaining_budget": self.remaining_budget,
                "budget0": self.budget0,
                "total_loss": self.last_seg_train_loss,
                "mix": {},
                "lr": self.last_lr,
                "usage": float(u_t.item()),
                "num_groups": len(self.group_names),
                "model_num_params": stats.get("num_params"),
                "model_flops_est": stats.get("flops_est"),
                "num_epochs": self.num_epochs,
                "batch_size": self.batch_size,
                "learning_rate": self.lr_init,
                "weight_decay": self.weight_decay,
                "ema_beta": self.ema_beta,
                "mix_entropy_coef": self.mix_entropy_coef,
                "action_barrier_coef": self.action_barrier_coef,
                "action_eta_min": self.action_eta_min,
                "action_eta_max": self.action_eta_max,
                "per_group_scores": {k: float(v) for k, v in self.per_group_scores.items()},
                "group_names": list(self.group_names),
                "dataset_vocab_size": self.dataset_cfg.get("vocab_size"),
                "dataset_num_tags": self.dataset_cfg.get("num_tags"),
            }
            done = self.step_idx >= self.horizon or self.remaining_budget <= 0
            return g_model, g_progress, z_list, 0.0, 0.0, done, info

        # Set LR
        lr_value = float(eta_t.item())
        self.last_lr = lr_value
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr_value

        # Map w_t over groups (pad/trim to keep permutation invariance)
        w_vec = self._align_action_w(w_t)
        weights_dict = {name: float(w) for name, w in zip(self.group_names, w_vec.tolist())}

        if self.cfg.task_type == "classification" and len(self.train_datasets) > 1:
            # Sample groups first (proportional to w_vec), then indices within each dataset.
            probs = w_vec / (w_vec.sum() + 1e-8)
            sample_rng = random.Random(self.episode_seed + self.step_idx)
            pairs: List[Tuple[int, int]] = []
            for _ in range(m_t):
                g_idx = sample_rng.choices(list(range(len(self.train_datasets))), weights=probs.tolist(), k=1)[0]
                ds = self.train_datasets[g_idx]
                if len(ds) == 0:
                    continue
                ex_idx = sample_rng.randrange(len(ds))
                pairs.append((g_idx, ex_idx))
            if not pairs:
                pairs = [(0, 0)]
            sample_rng.shuffle(pairs)

            seg_dataset = MixedDataset(self.train_datasets, pairs)
            seg_loader = DataLoader(
                seg_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                pin_memory=self.device.type == "cuda",
                collate_fn=self._collate_for_task(),
                worker_init_fn=self._dataloader_worker_init("segment"),
            )
        else:
            active_dataset = self.train_datasets[0] if self.train_datasets else self.train_dataset
            per_example_weights = torch.zeros(len(active_dataset), dtype=torch.float)
            for g_name, idxs in self.index_groups.items():
                if not idxs:
                    continue
                w = weights_dict.get(g_name, 0.0)
                per_example_weights[idxs] = w / max(1, len(idxs))
            if float(per_example_weights.sum()) <= 0.0:
                per_example_weights += 1.0 / max(1, len(active_dataset))
            sampler = WeightedRandomSampler(weights=per_example_weights, num_samples=m_t, replacement=True)
            seg_loader = DataLoader(
                active_dataset,
                batch_size=self.batch_size,
                sampler=sampler,
                num_workers=self.num_workers,
                pin_memory=self.device.type == "cuda",
                collate_fn=self._collate_for_task(),
                worker_init_fn=self._dataloader_worker_init("segment"),
            )

        self.model.train()
        total_loss = 0.0
        steps_done = 0
        last_grad_vec = None
        param_norm_before = self._param_norm()

        for batch in seg_loader:
            self.optimizer.zero_grad()

            if self.cfg.task_type == "classification":
                images, labels = batch
                images = images.to(self.device)
                labels = labels.to(self.device)
                logits = self.model(images)
                loss = torch.nn.functional.cross_entropy(logits, labels)
            elif self.cfg.task_type == "detection":
                if len(batch) == 3:
                    images, targets, _diffs = batch
                else:
                    images, targets = batch
                images = images.to(self.device)
                targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
                loss, _ = detection_loss_shapes(
                    self.model(images),
                    targets,
                    num_classes=self.dataset_cfg.get("num_classes", 3),
                    device=self.device,
                    weights={
                        "coord": self.training_cfg.get("lambda_coord", 5.0),
                        "obj": self.training_cfg.get("lambda_obj", 1.0),
                        "noobj": self.training_cfg.get("lambda_noobj", 0.5),
                        "cls": self.training_cfg.get("lambda_cls", 1.0),
                    },
                )
            else:  # ner
                tokens, labels, lengths = batch[:3]
                tokens = tokens.to(self.device)
                labels = labels.to(self.device)
                lengths = lengths.to(self.device)
                emissions = self.model(tokens, lengths=lengths)
                B, T, C = emissions.shape
                loss = torch.nn.functional.cross_entropy(
                    emissions.view(B * T, C),
                    labels.view(B * T),
                    ignore_index=self.dataset_cfg.get("label_pad_id", -100),
                )

            loss.backward()
            grad_vec = torch.cat([p.grad.detach().flatten() for p in self.model.parameters() if p.grad is not None])
            if grad_vec.numel() > 50000:
                grad_vec = grad_vec[:50000]  # keep logging affordable
            if self.global_grad_ema is None or self.global_grad_ema.numel() != grad_vec.numel():
                self.global_grad_ema = grad_vec.detach().cpu()
            else:
                self.global_grad_ema = (
                    self.grad_ema_beta * self.global_grad_ema.to(grad_vec.device) + (1 - self.grad_ema_beta) * grad_vec.detach()
                ).cpu()
            if last_grad_vec is None:
                last_grad_vec = grad_vec.clone()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()
            self.grad_norm_history.append(float(grad_norm.item()))
            if len(self.grad_norm_history) > 100:
                self.grad_norm_history.pop(0)

            # Grad cosine to EMA of previous segment
            if self.prev_grad_vec is not None and self.prev_grad_vec.numel() > 0 and grad_vec.numel() > 0:
                m = min(self.prev_grad_vec.numel(), grad_vec.numel())
                cos_val = F.cosine_similarity(
                    grad_vec[:m], self.prev_grad_vec[:m].to(grad_vec.device), dim=0, eps=1e-8
                )
                self.last_grad_cos = 0.9 * self.last_grad_cos + 0.1 * float(cos_val.item())
            self.prev_grad_vec = grad_vec.detach().cpu()
            if self.grad_ema is None or self.grad_ema.numel() != grad_vec.numel():
                self.grad_ema = grad_vec.detach().cpu()
            else:
                self.grad_ema = 0.9 * self.grad_ema + 0.1 * grad_vec.detach().cpu()

            total_loss += float(loss.item())
            self.grad_norm_ema = 0.9 * self.grad_norm_ema + 0.1 * float(grad_norm.item())
            steps_done += 1

        self.last_seg_train_loss = total_loss / max(1, steps_done)
        param_norm_after = self._param_norm()
        self.last_update_ratio = abs(param_norm_after - param_norm_before) / max(1e-6, param_norm_before)
        if self.train_loss_ema is None:
            self.train_loss_ema = self.last_seg_train_loss
        else:
            self.train_loss_ema = self.ema_beta * self.train_loss_ema + (1 - self.ema_beta) * self.last_seg_train_loss
        self.last_update_ratio_ema = self.ema_beta * self.last_update_ratio_ema + (1 - self.ema_beta) * self.last_update_ratio

        macro_before = self.current_macro
        self._evaluate_and_update_metrics()
        macro_after = self.current_macro
        mix_entropy = -(w_vec * (w_vec + 1e-8).log()).sum()
        barrier_pen = self._action_barrier(float(u_t.item()), lr_value)
        reward = float(macro_after - macro_before)
        usage_bonus = self.usage_extreme_bonus * abs(float(u_t.item()) - 0.5)
        reward += usage_bonus
        cost = float(m_t)

        g_model = self._compute_g_model()
        g_progress = self._compute_g_progress()
        z_list = self._compute_z_list()
        done = self.step_idx >= self.horizon or self.remaining_budget <= 0

        info = {
            "macro_acc": self.current_macro,
            "spent": cost,
            "remaining_budget": self.remaining_budget,
            "budget0": self.budget0,
            "total_loss": self.last_seg_train_loss,
            "mix": weights_dict,
            "lr": lr_value,
            "usage": float(u_t.item()),
            "mix_entropy": float(mix_entropy.item()),
            "barrier_penalty": float(barrier_pen),
            "usage_bonus": float(usage_bonus),
            "per_group_scores": {k: float(v) for k, v in self.per_group_scores.items()},
        }
        if self._model_stats is None:
            self._precompute_model_stats()
        stats = self._model_stats or {}
        info.update(
            {
                "num_groups": len(self.group_names),
                "model_num_params": stats.get("num_params"),
                "model_flops_est": stats.get("flops_est"),
                "num_epochs": self.num_epochs,
                "batch_size": self.batch_size,
                "learning_rate": self.lr_init,
                "weight_decay": self.weight_decay,
                "ema_beta": self.ema_beta,
                "mix_entropy_coef": self.mix_entropy_coef,
                "action_barrier_coef": self.action_barrier_coef,
                "action_eta_min": self.action_eta_min,
                "action_eta_max": self.action_eta_max,
                "group_names": list(self.group_names),
                "dataset_vocab_size": self.dataset_cfg.get("vocab_size"),
                "dataset_num_tags": self.dataset_cfg.get("num_tags"),
            }
        )
        return g_model, g_progress, z_list, float(reward), cost, done, info

    def _evaluate_and_update_metrics(self) -> None:
        self.model.eval()
        val_loss_current: float | None = None
        with torch.no_grad():
            if self.cfg.task_type == "classification":
                acc = eval_classification(self.model, self._val_loader, self.device)
                if hasattr(self.val_dataset, "difficulties"):
                    diff_metrics = eval_classif_by_diff(
                        self.model,
                        self.val_dataset,
                        device=self.device,
                        batch_size=self.batch_size,
                        num_workers=self.num_workers,
                    )
                    per_diff = diff_metrics.get("per_difficulty", {}) if diff_metrics else {}
                    self.per_group_scores = {k: float(v) for k, v in per_diff.items()}
                    self.current_macro = float(diff_metrics.get("macro_accuracy", acc)) if diff_metrics else float(acc)
                else:
                    self.per_group_scores = {g: float(acc) for g in self.group_names}
                    self.current_macro = float(acc)
                if set(self.group_names) - set(self.per_group_scores.keys()):
                    self.per_group_scores = {g: float(self.current_macro) for g in self.group_names}
                val_loss_current = self._compute_val_loss()

            elif self.cfg.task_type == "detection":
                weights = {
                    "coord": self.training_cfg.get("lambda_coord", 5.0),
                    "obj": self.training_cfg.get("lambda_obj", 1.0),
                    "noobj": self.training_cfg.get("lambda_noobj", 0.5),
                    "cls": self.training_cfg.get("lambda_cls", 1.0),
                }
                diff_metrics = eval_detection_by_diff(
                    model=self.model,
                    dataset=self.val_dataset,
                    device=self.device,
                    num_classes=self.dataset_cfg.get("num_classes", 3),
                    weights=weights,
                    batch_size=self.batch_size,
                    num_workers=self.num_workers,
                )
                if diff_metrics is not None:
                    per_diff = diff_metrics.get("per_difficulty", {})
                    per_diff_95 = diff_metrics.get("per_difficulty_map5095", {})
                    merged = {
                        g: float(per_diff_95.get(g, per_diff.get(g, 0.0))) for g in self.group_names
                    }
                    self.per_group_scores = merged
                    # Prefer map@0.5 (macro_accuracy) to match baseline curriculum runs; fall back to mAP@0.5:0.95.
                    macro_map50 = diff_metrics.get("macro_accuracy")
                    macro_map95 = diff_metrics.get("macro_map5095")
                    macro = macro_map50 if macro_map50 is not None else macro_map95
                    self.current_macro = float(macro if macro is not None else 0.0)
                else:
                    self.per_group_scores = {g: 0.0 for g in self.group_names}
                val_loss_current = self._compute_val_loss()

            else:  # ner
                diff_metrics = eval_ner_by_diff(
                    model=self.model,
                    dataset=self.val_dataset,
                    device=self.device,
                    pad_id=self.dataset_cfg.get("padding_idx", 0),
                    label_pad_id=self.dataset_cfg.get("label_pad_id", -100),
                    batch_size=self.batch_size,
                    num_workers=self.num_workers,
                    id_to_label=getattr(self.val_dataset, "label_to_id_inv"),
                    o_tag_id=None,
                    confidence_threshold=self.training_cfg.get("ner_confidence_threshold", 0.0),
                    min_span_len=self.training_cfg.get("min_entity_length", 1),
                    max_span_len=self.training_cfg.get("max_entity_length"),
                )
                if diff_metrics is not None:
                    if self.cfg.ner_metric == "span_f1":
                        per_diff = diff_metrics.get("per_difficulty_span_f1", {})
                        self.current_macro = float(diff_metrics.get("macro_span_f1", 0.0) or 0.0)
                    else:
                        per_diff = diff_metrics.get("per_difficulty_token_acc", {})
                        self.current_macro = float(diff_metrics.get("macro_accuracy", 0.0) or 0.0)
                    self.per_group_scores = {k: float(v) for k, v in per_diff.items()}
                else:
                    self.per_group_scores = {g: 0.0 for g in self.group_names}
                val_loss_current = self._compute_val_loss()
        if val_loss_current is not None:
            self.val_losses.append(val_loss_current)
            if self.val_loss_ema is None:
                self.val_loss_ema = float(val_loss_current)
            else:
                self.val_loss_ema = self.ema_beta * float(self.val_loss_ema) + (1 - self.ema_beta) * float(val_loss_current)
            self.val_loss_trace.append(self.val_loss_ema)
