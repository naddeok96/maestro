#!/usr/bin/env python3
"""Train and evaluate YOLOv8 with standard or live MAESTRO quantile curricula."""

from __future__ import annotations

import argparse
import json
import math
import random
import traceback
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import WeightedRandomSampler
from ultralytics import YOLO
from ultralytics.data.build import InfiniteDataLoader
from ultralytics.utils.tal import make_anchors

from maestro.rl.maestro_policy import MaestroPolicy, MaestroPolicyConfig


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
GROUP_ORDER = ("easy", "medium", "hard")
DEFAULT_POLICY_PATH = Path("results/maestro_meta_training/20251222_105739/maestro_policy_final.pt")
DEFAULT_POLICY_SOURCE_RUN = Path(
    "maestro_search_results/curriculum/shapes/tiny_yolo/"
    "noisy_maestro_multitask_20251222_final_benchmark_mean/"
    "20260313_185211_560417_seed7_noisy_maestro_multitask_20251222_final_benchmark_mean.json"
)
MAX_VECTOR_ELEMS = 50000
MAX_FEATURE_ELEMS = 256
FALLBACK_USAGE = 0.5
DEFAULT_EMA_BETA = 0.9
DEFAULT_GRAD_EMA_BETA = 0.9
DEFAULT_MAX_HISTORY_LENGTH = 200


@dataclass
class QuantileMetadata:
    thresholds: dict[str, float]
    score_stat: str
    records: list[dict[str, Any]]
    counts_by_split: dict[str, dict[str, int]]

    def image_to_group(self, split: str) -> dict[str, str]:
        return {
            str(Path(rec["image_file"]).resolve()): str(rec["group"])
            for rec in self.records
            if rec["split"] == split
        }


@dataclass
class PolicyMetadata:
    policy_path: str
    policy_step: int | None
    policy_episodes_used: int | None
    policy_update_index: int | None
    policy_version: int | None
    source_run: str | None
    action_mode: str
    action_seed: int | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 with standard or live MAESTRO quantile curriculum.")
    sub = parser.add_subparsers(dest="command", required=False)

    train = sub.add_parser("train", help="Train and evaluate one run.")
    train.add_argument("--curriculum", choices=["standard", "maestro"], required=True)
    train.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/data/TGSSE/IJCNN 2023/1 Drone/yolo_format/"),
        help="YOLO dataset root with train/val/test and data.yaml.",
    )
    train.add_argument("--experiment-root", type=Path, required=True, help="Shared output root for the experiment.")
    train.add_argument("--model", type=Path, default=Path("yolov8n.pt"), help="Ultralytics model weights.")
    train.add_argument("--epochs", type=int, default=10)
    train.add_argument("--lessons", type=int, default=3)
    train.add_argument("--batch", type=int, default=128)
    train.add_argument("--imgsz", type=int, default=640)
    train.add_argument("--workers", type=int, default=8)
    train.add_argument("--device", type=str, default="0")
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--optimizer", type=str, default="auto")
    train.add_argument("--lr0", type=float, default=0.01)
    train.add_argument("--weight-decay", type=float, default=0.0005, dest="weight_decay")
    train.add_argument("--warmup-epochs", type=float, default=0.0)
    train.add_argument("--disable-scheduler", action="store_true", help="Disable Ultralytics LR scheduler.")
    train.add_argument("--eval-split", choices=["val", "test"], default="test")
    train.add_argument(
        "--group-stat",
        choices=["mean", "median"],
        default="mean",
        help="Per-image bbox area statistic used for quantile grouping.",
    )
    train.add_argument("--policy-path", type=Path, default=DEFAULT_POLICY_PATH)
    train.add_argument("--policy-source-run", type=Path, default=DEFAULT_POLICY_SOURCE_RUN)
    train.add_argument("--maestro-action-mode", choices=["mean", "stochastic"], default="stochastic")
    train.add_argument("--maestro-usage-mode", choices=["discrete", "continuous_sigmoid"], default="discrete")
    train.add_argument("--maestro-action-seed", type=int, default=0)
    train.add_argument("--maestro-eta-min", type=float, default=5e-6)
    train.add_argument("--maestro-eta-max", type=float, default=2e-1)
    train.add_argument(
        "--maestro-horizon",
        type=int,
        default=None,
        help="Number of MAESTRO control segments. Defaults to --lessons for backward compatibility.",
    )
    train.add_argument("--maestro-budget-mode", choices=["remaining", "per_segment"], default="remaining")
    train.add_argument(
        "--maestro-final-budget-mode",
        choices=["raw", "exhaust"],
        default="raw",
        help="Whether the final segment uses raw StudentEnv budget semantics or exhausts the remaining budget.",
    )
    train.add_argument(
        "--maestro-group-order",
        type=str,
        default="easy,medium,hard",
        help="Comma-separated group order presented to the policy, e.g. easy,medium,hard.",
    )
    train.add_argument("--probe-images-per-group", type=int, default=64)
    train.add_argument("--probe-batch-size", type=int, default=64)
    train.add_argument("--val-loss-batches", type=int, default=0)
    train.add_argument(
        "--compare-with",
        type=Path,
        default=None,
        help="Optional evaluation summary to compare against after this run finishes.",
    )

    compare = sub.add_parser("compare", help="Compare two completed evaluation summaries.")
    compare.add_argument("--standard-summary", type=Path, required=True)
    compare.add_argument("--maestro-summary", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)

    audit = sub.add_parser("audit", help="Audit quantile grouping and sampler mixtures.")
    audit.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/data/TGSSE/IJCNN 2023/1 Drone/yolo_format/"),
        help="YOLO dataset root with train/val/test and data.yaml.",
    )
    audit.add_argument("--output", type=Path, required=True, help="JSON file to write the audit report to.")
    audit.add_argument(
        "--group-stat",
        choices=["mean", "median"],
        default="mean",
        help="Per-image bbox area statistic used for quantile grouping.",
    )
    audit.add_argument("--seed", type=int, default=7)
    audit.add_argument("--sample-count", type=int, default=50000)

    args = parser.parse_args()
    if args.command is None:
        args.command = "train"
    return args


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _tensor_to_list(tensor: torch.Tensor) -> list[float]:
    return [float(x) for x in tensor.detach().cpu().view(-1).tolist()]


def _all_finite(*tensors: torch.Tensor) -> bool:
    return all(bool(torch.isfinite(t).all().item()) for t in tensors)


def _finite_minmax(values: torch.Tensor) -> tuple[float | None, float | None]:
    finite = values[torch.isfinite(values)]
    if finite.numel() == 0:
        return None, None
    return float(finite.min().item()), float(finite.max().item())


def _sanitize_tensor(
    tensor: torch.Tensor, *, name: str, clip_abs: float | None = None
) -> tuple[torch.Tensor, dict[str, Any]]:
    detached = tensor.detach()
    working = detached.float()
    before_cpu = working.cpu()
    min_before, max_before = _finite_minmax(before_cpu)
    nonfinite_count = int((~torch.isfinite(before_cpu)).sum().item())
    if clip_abs is None:
        sanitized = torch.nan_to_num(working, nan=0.0, posinf=0.0, neginf=0.0)
        clipped = sanitized
        clipped_count = 0
    else:
        sanitized = torch.nan_to_num(working, nan=0.0, posinf=clip_abs, neginf=-clip_abs)
        clipped = sanitized.clamp(min=-clip_abs, max=clip_abs)
        clipped_count = int((sanitized.ne(clipped)).sum().item())
    min_after, max_after = _finite_minmax(clipped.cpu())
    report = {
        "name": name,
        "changed": bool(nonfinite_count > 0 or clipped_count > 0),
        "nonfinite_count": nonfinite_count,
        "clipped_count": clipped_count,
        "clip_abs": None if clip_abs is None else float(clip_abs),
        "min_before": min_before,
        "max_before": max_before,
        "min_after": min_after,
        "max_after": max_after,
    }
    return clipped.to(device=detached.device, dtype=detached.dtype), report


def parse_group_order(raw: str) -> tuple[str, ...]:
    parts = tuple(part.strip() for part in str(raw).split(",") if part.strip())
    if len(parts) != len(GROUP_ORDER) or set(parts) != set(GROUP_ORDER):
        raise ValueError(
            f"--maestro-group-order must be a permutation of {','.join(GROUP_ORDER)}; got {raw!r}"
        )
    return parts


def _load_policy_checkpoint(path: Path, device: torch.device) -> tuple[dict[str, torch.Tensor], PolicyMetadata]:
    raw = torch.load(path, map_location=device)
    state_dict: dict[str, torch.Tensor]
    policy_step = None
    policy_episodes_used = None
    policy_update_index = None
    policy_version = None
    if isinstance(raw, dict) and "policy_state" in raw:
        state_dict = raw["policy_state"]
        policy_step = raw.get("step")
        policy_episodes_used = raw.get("episodes_used")
        policy_update_index = raw.get("update_index")
        policy_version = raw.get("version")
    elif isinstance(raw, dict):
        state_dict = raw
    else:
        raise ValueError(f"Unsupported checkpoint payload in {path}")
    meta = PolicyMetadata(
        policy_path=str(path.resolve()),
        policy_step=int(policy_step) if policy_step is not None else None,
        policy_episodes_used=int(policy_episodes_used) if policy_episodes_used is not None else None,
        policy_update_index=int(policy_update_index) if policy_update_index is not None else None,
        policy_version=int(policy_version) if policy_version is not None else None,
        source_run=None,
        action_mode="stochastic",
        action_seed=None,
    )
    return state_dict, meta


def parse_label_areas(label_path: Path) -> list[float]:
    if not label_path.exists():
        return []
    areas: list[float] = []
    with label_path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            parts = raw.strip().split()
            if len(parts) < 5:
                continue
            try:
                width = float(parts[3])
                height = float(parts[4])
            except ValueError:
                continue
            if width > 0 and height > 0:
                areas.append(width * height)
    return areas


def collect_quantile_metadata(dataset_root: Path, group_stat: str) -> QuantileMetadata:
    records: list[dict[str, Any]] = []
    train_scores: list[float] = []
    for split in ("train", "val", "test"):
        images_dir = dataset_root / split / "images"
        labels_dir = dataset_root / split / "labels"
        if not images_dir.exists() or not labels_dir.exists():
            raise FileNotFoundError(f"Missing images/labels for split '{split}' under {dataset_root}")

        for image_path in sorted(images_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTS:
                continue
            label_path = labels_dir / f"{image_path.stem}.txt"
            areas = parse_label_areas(label_path)
            score = float(np.median(areas) if group_stat == "median" else np.mean(areas)) if areas else 0.0
            rec = {
                "split": split,
                "image_file": str(image_path.resolve()),
                "label_file": str(label_path.resolve()),
                "bbox_count": len(areas),
                "bbox_area_score": score,
            }
            records.append(rec)
            if split == "train":
                train_scores.append(score)

    if not train_scores:
        raise RuntimeError("No train-set bbox areas found for quantile grouping.")

    q33 = float(np.quantile(train_scores, 1.0 / 3.0))
    q67 = float(np.quantile(train_scores, 2.0 / 3.0))
    counts_by_split = {split: {name: 0 for name in GROUP_ORDER} for split in ("train", "val", "test")}
    for rec in records:
        score = float(rec["bbox_area_score"])
        if score <= q33:
            group = "hard"
        elif score <= q67:
            group = "medium"
        else:
            group = "easy"
        rec["group"] = group
        counts_by_split[rec["split"]][group] += 1

    return QuantileMetadata(
        thresholds={"q33": q33, "q67": q67},
        score_stat=f"{group_stat}_bbox_area_rel",
        records=records,
        counts_by_split=counts_by_split,
    )


def ensure_metadata(experiment_root: Path, dataset_root: Path, group_stat: str) -> tuple[QuantileMetadata, Path]:
    shared_dir = experiment_root / "shared"
    shared_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = shared_dir / "quantile_metadata.json"
    if metadata_path.exists():
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata = QuantileMetadata(
            thresholds={k: float(v) for k, v in payload["thresholds"].items()},
            score_stat=str(payload["score_stat"]),
            records=list(payload["records"]),
            counts_by_split=dict(payload["counts_by_split"]),
        )
        return metadata, metadata_path

    metadata = collect_quantile_metadata(dataset_root, group_stat=group_stat)
    metadata_path.write_text(
        json.dumps(
            {
                "thresholds": metadata.thresholds,
                "score_stat": metadata.score_stat,
                "records": metadata.records,
                "counts_by_split": metadata.counts_by_split,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return metadata, metadata_path


def normalize_group_weights(weights: dict[str, float], group_counts: Counter[str] | dict[str, int]) -> dict[str, float]:
    active = {}
    for group in GROUP_ORDER:
        count = int(group_counts.get(group, 0))
        active[group] = max(0.0, float(weights.get(group, 0.0))) if count > 0 else 0.0
    total = sum(active.values())
    if total <= 0:
        present = [group for group in GROUP_ORDER if int(group_counts.get(group, 0)) > 0]
        if not present:
            return {group: 0.0 for group in GROUP_ORDER}
        return {group: (1.0 / len(present) if group in present else 0.0) for group in GROUP_ORDER}
    return {group: active[group] / total for group in GROUP_ORDER}


def build_per_example_sampling_weights(
    dataset_groups: list[str],
    group_counts: Counter[str] | dict[str, int],
    weights: dict[str, float],
) -> tuple[torch.Tensor, dict[str, float]]:
    normalized = normalize_group_weights(weights, group_counts)
    per_example = [
        float(normalized.get(group, 0.0)) / max(1, int(group_counts.get(group, 0)))
        for group in dataset_groups
    ]
    return torch.as_tensor(per_example, dtype=torch.double), normalized


def disable_ultralytics_scheduler(trainer) -> None:
    if getattr(trainer, "_maestro_scheduler_disabled", False):
        return
    trainer.scheduler.step = lambda *args, **kwargs: None
    trainer._maestro_scheduler_disabled = True


def simulate_group_mixture_sampling(
    dataset_groups: list[str],
    group_counts: Counter[str] | dict[str, int],
    weights: dict[str, float],
    num_samples: int,
    seed: int,
    preview_count: int = 16,
) -> dict[str, Any]:
    per_example_weights, normalized = build_per_example_sampling_weights(dataset_groups, group_counts, weights)
    num_samples = max(0, int(num_samples))
    if num_samples <= 0 or per_example_weights.numel() == 0:
        return {
            "num_samples": num_samples,
            "target_group_probs": normalized,
            "sampled_group_counts": {group: 0 for group in GROUP_ORDER},
            "sampled_group_probs": {group: 0.0 for group in GROUP_ORDER},
            "abs_error_by_group": {group: abs(float(normalized.get(group, 0.0))) for group in GROUP_ORDER},
            "preview_groups": [],
            "preview_indices": [],
        }
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    sampled_indices = torch.multinomial(per_example_weights, num_samples, replacement=True, generator=generator)
    sampled_counts = {group: 0 for group in GROUP_ORDER}
    preview_groups: list[str] = []
    preview_indices = sampled_indices[: max(0, int(preview_count))].tolist()
    for idx in sampled_indices.tolist():
        sampled_counts[dataset_groups[int(idx)]] += 1
    for idx in preview_indices:
        preview_groups.append(dataset_groups[int(idx)])
    sampled_probs = {
        group: (float(sampled_counts[group]) / float(num_samples) if num_samples > 0 else 0.0) for group in GROUP_ORDER
    }
    return {
        "num_samples": num_samples,
        "target_group_probs": normalized,
        "sampled_group_counts": sampled_counts,
        "sampled_group_probs": sampled_probs,
        "abs_error_by_group": {group: abs(sampled_probs[group] - float(normalized.get(group, 0.0))) for group in GROUP_ORDER},
        "preview_groups": preview_groups,
        "preview_indices": preview_indices,
    }


def build_grouping_audit(metadata: QuantileMetadata) -> dict[str, Any]:
    split_group_scores: dict[str, dict[str, list[float]]] = {
        split: {group: [] for group in GROUP_ORDER} for split in ("train", "val", "test")
    }
    mismatches: list[dict[str, Any]] = []
    for rec in metadata.records:
        split = str(rec["split"])
        score = float(rec["bbox_area_score"])
        group = str(rec["group"])
        split_group_scores[split][group].append(score)
        if score <= metadata.thresholds["q33"]:
            expected = "hard"
        elif score <= metadata.thresholds["q67"]:
            expected = "medium"
        else:
            expected = "easy"
        if group != expected:
            mismatches.append(
                {
                    "split": split,
                    "image_file": rec["image_file"],
                    "score": score,
                    "assigned_group": group,
                    "expected_group": expected,
                }
            )

    split_group_summary = {}
    for split, groups in split_group_scores.items():
        split_group_summary[split] = {}
        for group, values in groups.items():
            arr = np.asarray(values, dtype=np.float64)
            split_group_summary[split][group] = {
                "count": int(arr.size),
                "score_min": None if arr.size == 0 else float(arr.min()),
                "score_median": None if arr.size == 0 else float(np.median(arr)),
                "score_mean": None if arr.size == 0 else float(arr.mean()),
                "score_max": None if arr.size == 0 else float(arr.max()),
            }

    train_sorted = sorted(
        (rec for rec in metadata.records if rec["split"] == "train"),
        key=lambda rec: (float(rec["bbox_area_score"]), str(rec["image_file"])),
    )
    return {
        "thresholds": metadata.thresholds,
        "score_stat": metadata.score_stat,
        "counts_by_split": metadata.counts_by_split,
        "group_semantics": {
            "hard": "small bbox area images at or below train q33",
            "medium": "mid bbox area images between train q33 and q67",
            "easy": "large bbox area images above train q67",
        },
        "assignment_mismatch_count": len(mismatches),
        "assignment_mismatches": mismatches[:10],
        "score_summary_by_split_group": split_group_summary,
        "train_examples": {
            "smallest": train_sorted[:5],
            "largest": train_sorted[-5:],
        },
    }


def write_subset_yaml(
    dataset_root: Path,
    base_data: dict[str, Any],
    split_name: str,
    image_paths: list[str],
    out_dir: Path,
    tag: str,
) -> Path:
    subset_dir = out_dir / "eval_subsets"
    subset_dir.mkdir(parents=True, exist_ok=True)
    txt_path = subset_dir / f"{split_name}_{tag}.txt"
    txt_path.write_text("\n".join(image_paths) + ("\n" if image_paths else ""), encoding="utf-8")

    payload = {
        "path": str(dataset_root.resolve()),
        "train": base_data["train"],
        "val": base_data["val"],
        "test": str(txt_path.resolve()),
        "names": base_data["names"],
    }
    yaml_path = subset_dir / f"{split_name}_{tag}.yaml"
    with yaml_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)
    return yaml_path


def evaluate_groups(
    model_path: Path,
    dataset_root: Path,
    metadata: QuantileMetadata,
    split_name: str,
    out_dir: Path,
    device: str,
    batch: int,
    imgsz: int,
    workers: int,
) -> dict[str, Any]:
    base_data = yaml.safe_load((dataset_root / "data.yaml").read_text(encoding="utf-8"))
    model = YOLO(str(model_path))

    split_records = [rec for rec in metadata.records if rec["split"] == split_name]
    overall = model.val(
        data=str((dataset_root / "data.yaml").resolve()),
        split=split_name,
        batch=batch,
        imgsz=imgsz,
        device=device,
        workers=workers,
        plots=False,
        verbose=False,
    )
    overall_map50 = float(overall.box.map50)

    per_group: dict[str, float] = {}
    group_sizes: dict[str, int] = {}
    for group in GROUP_ORDER:
        image_paths = [rec["image_file"] for rec in split_records if rec["group"] == group]
        group_sizes[group] = len(image_paths)
        if not image_paths:
            per_group[group] = float("nan")
            continue
        subset_yaml = write_subset_yaml(dataset_root, base_data, split_name, image_paths, out_dir, group)
        metrics = model.val(
            data=str(subset_yaml),
            split="test",
            batch=batch,
            imgsz=imgsz,
            device=device,
            workers=workers,
            plots=False,
            verbose=False,
        )
        per_group[group] = float(metrics.box.map50)

    macro_map50 = float(np.nanmean([per_group[g] for g in GROUP_ORDER]))
    return {
        "split": split_name,
        "overall_map50": overall_map50,
        "per_group_map50": per_group,
        "macro_map50": macro_map50,
        "group_sizes": group_sizes,
    }


def compare_summaries(standard_summary_path: Path, maestro_summary_path: Path) -> dict[str, Any]:
    standard = json.loads(standard_summary_path.read_text(encoding="utf-8"))
    maestro = json.loads(maestro_summary_path.read_text(encoding="utf-8"))
    per_group_delta = {}
    for group in GROUP_ORDER:
        std_val = float(standard["evaluation"]["per_group_map50"].get(group, float("nan")))
        mae_val = float(maestro["evaluation"]["per_group_map50"].get(group, float("nan")))
        per_group_delta[group] = mae_val - std_val
    return {
        "standard_summary": str(standard_summary_path.resolve()),
        "maestro_summary": str(maestro_summary_path.resolve()),
        "standard_macro_map50": float(standard["evaluation"]["macro_map50"]),
        "maestro_macro_map50": float(maestro["evaluation"]["macro_map50"]),
        "macro_map50_delta": float(maestro["evaluation"]["macro_map50"]) - float(standard["evaluation"]["macro_map50"]),
        "standard_overall_map50": float(standard["evaluation"]["overall_map50"]),
        "maestro_overall_map50": float(maestro["evaluation"]["overall_map50"]),
        "overall_map50_delta": float(maestro["evaluation"]["overall_map50"]) - float(standard["evaluation"]["overall_map50"]),
        "per_group_map50_delta": per_group_delta,
    }


def _longest_module_param_depth(module: torch.nn.Module) -> int:
    """Proxy structural depth for models whose container modules do not own parameters recursively."""
    max_depth = 0
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        max_depth = max(max_depth, name.count(".") + 1)
    return max_depth


def _flatten_params(model: torch.nn.Module, max_elems: int = MAX_VECTOR_ELEMS) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    total = 0
    for param in model.parameters():
        if not param.requires_grad:
            continue
        flat = param.detach().view(-1)
        if flat.numel() == 0:
            continue
        need = max_elems - total
        if need <= 0:
            break
        flat = flat[:need].float().cpu()
        chunks.append(flat)
        total += flat.numel()
    return torch.cat(chunks) if chunks else torch.tensor([], dtype=torch.float32)


def _flatten_grads(model: torch.nn.Module, max_elems: int = MAX_VECTOR_ELEMS) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    total = 0
    for param in model.parameters():
        if not param.requires_grad or param.grad is None:
            continue
        flat = param.grad.detach().view(-1)
        if flat.numel() == 0:
            continue
        need = max_elems - total
        if need <= 0:
            break
        flat = flat[:need].float().cpu()
        chunks.append(flat)
        total += flat.numel()
    return torch.cat(chunks) if chunks else torch.tensor([], dtype=torch.float32)


def _cosine(a: torch.Tensor | None, b: torch.Tensor | None) -> float:
    if a is None or b is None or a.numel() == 0 or b.numel() == 0:
        return 0.0
    m = min(a.numel(), b.numel())
    if m == 0:
        return 0.0
    return float(F.cosine_similarity(a[:m].view(1, -1), b[:m].view(1, -1), dim=1, eps=1e-8).item())


def _effective_rank(matrix: torch.Tensor) -> float:
    if matrix.numel() == 0 or matrix.ndim != 2 or matrix.shape[0] < 2:
        return 1.0
    centered = matrix - matrix.mean(dim=0, keepdim=True)
    cov = centered.T @ centered / max(1, centered.shape[0] - 1)
    eigvals = torch.linalg.eigvalsh(cov.float()).clamp(min=1e-8)
    trace = eigvals.sum()
    denom = (eigvals * eigvals).sum().clamp(min=1e-8)
    return float((trace * trace / denom).item())


def _binary_entropy(probs: torch.Tensor) -> torch.Tensor:
    probs = probs.clamp(1e-8, 1.0 - 1e-8)
    return -(probs * torch.log(probs) + (1.0 - probs) * torch.log(1.0 - probs))


def _extract_val_loss(metrics: dict[str, Any] | None) -> float | None:
    if not metrics:
        return None
    if hasattr(metrics, "results_dict"):
        metrics = metrics.results_dict
    if not isinstance(metrics, dict):
        return None
    keys = ["val/box_loss", "val/cls_loss", "val/dfl_loss"]
    vals = [_safe_float(metrics.get(key), default=float("nan")) for key in keys]
    if any(math.isnan(v) for v in vals):
        return None
    return float(sum(vals))


def _extract_val_map50(metrics: dict[str, Any] | None) -> float | None:
    if not metrics:
        return None
    if hasattr(metrics, "results_dict"):
        metrics = metrics.results_dict
    if not isinstance(metrics, dict):
        return None
    preferred = ["metrics/mAP50(B)", "mAP50", "val_map50"]
    for key in preferred:
        if key in metrics:
            return _safe_float(metrics[key])
    for key, value in metrics.items():
        if "mAP50" in key and "95" not in key:
            return _safe_float(value)
    return None


class LiveMaestroLessonController:
    """Compute MAESTRO state/action online at lesson boundaries for YOLOv8."""

    def __init__(
        self,
        train_groups: dict[str, str],
        run_dir: Path,
        budget_equiv_epochs: int,
        total_lessons: int,
        seed: int,
        policy_path: Path,
        policy_source_run: Path | None,
        action_mode: str,
        usage_mode: str,
        action_seed: int | None,
        budget_mode: str,
        final_budget_mode: str,
        eta_min: float,
        eta_max: float,
        group_order: tuple[str, ...],
        probe_images_per_group: int,
        probe_batch_size: int,
        val_loss_batches: int,
    ) -> None:
        self.train_groups = train_groups
        self.run_dir = run_dir
        self.budget_equiv_epochs = budget_equiv_epochs
        self.total_lessons = total_lessons
        self.seed = seed
        self.policy_path = policy_path
        self.policy_source_run = policy_source_run
        self.action_mode = action_mode
        self.usage_mode = usage_mode
        self.action_seed = action_seed
        self.budget_mode = budget_mode
        self.final_budget_mode = final_budget_mode
        self.eta_min = float(eta_min)
        self.eta_max = float(eta_max)
        self.group_order = group_order
        self.probe_images_per_group = probe_images_per_group
        self.probe_batch_size = probe_batch_size
        self.val_loss_batches = val_loss_batches

        self.policy: MaestroPolicy | None = None
        self.policy_meta: PolicyMetadata | None = None
        self.dataset_image_files: list[str] = []
        self.dataset_groups: list[str] = []
        self.group_counts: Counter[str] = Counter()
        self.group_to_indices: dict[str, list[int]] = {name: [] for name in self.group_order}
        self.probe_indices_by_group: dict[str, list[int]] = {name: [] for name in self.group_order}
        self.model_stats: dict[str, float] | None = None

        self.lesson_records: list[dict[str, Any]] = []
        self.epoch_records: list[dict[str, Any]] = []
        self.current_lesson: dict[str, Any] | None = None
        self.initial_val_loss: float | None = None
        self.val_loss_trace: list[float] = []
        self.train_loss_trace: list[float] = []
        self.train_loss_ema: float | None = None
        self.val_loss_ema: float | None = None
        self.ema_beta = DEFAULT_EMA_BETA
        self.grad_ema_beta = DEFAULT_GRAD_EMA_BETA
        self.max_history_length = DEFAULT_MAX_HISTORY_LENGTH
        self.grad_norm_ema = 1.0
        self.last_grad_cos = 0.0
        self.last_update_ratio_ema = 0.0
        self.last_update_ratio = 0.0
        self.last_seg_train_loss = 0.0
        self.global_grad_ema: torch.Tensor | None = None
        self.prev_grad_vec: torch.Tensor | None = None
        self.grad_ema: torch.Tensor | None = None
        self.nll_history_per_group: dict[str, list[float]] = {name: [] for name in self.group_order}
        self.z_ema: dict[str, torch.Tensor] = {}
        self.optimizer_step_patched = False
        self.scheduler_disabled = False
        self.train_size = 0
        self.budget0 = 0
        self.remaining_budget = 0
        self.actual_samples_seen = 0
        self.current_lesson_num_samples = 0
        self.current_segment_param_norm_before: float | None = None
        self.lesson_epoch_schedule = self._build_lesson_epoch_schedule()
        self.active_lesson_index: int | None = None
        self.current_lesson_total_epochs = 0
        self.current_lesson_epochs_remaining = 0
        self.current_lesson_remaining_samples = 0
        self.current_epoch_num_samples = 0
        self.current_segment_train_loss_weighted = 0.0
        self.current_segment_sample_count = 0
        self.last_epoch_recorded: int | None = None

    def _device(self, trainer) -> torch.device:
        return trainer.device if isinstance(trainer.device, torch.device) else torch.device(trainer.device)

    def _state_payload(self, g_model: torch.Tensor, g_progress: torch.Tensor, z_list: list[torch.Tensor]) -> dict[str, Any]:
        return {
            "g_model": _tensor_to_list(g_model),
            "g_progress": _tensor_to_list(g_progress),
            "group_order": list(self.group_order),
            "z_by_group": {group: _tensor_to_list(z) for group, z in zip(self.group_order, z_list)},
        }

    def _sanitize_state_inputs(
        self, g_model: torch.Tensor, g_progress: torch.Tensor, z_list: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], dict[str, Any]]:
        g_model_clean, g_model_report = _sanitize_tensor(g_model, name="g_model")
        g_progress_clean, g_progress_report = _sanitize_tensor(g_progress, name="g_progress")
        z_list_clean: list[torch.Tensor] = []
        z_reports: list[dict[str, Any]] = []
        for group, z in zip(self.group_order, z_list):
            z_clean, z_report = _sanitize_tensor(z, name=f"z_{group}")
            z_list_clean.append(z_clean)
            z_reports.append(z_report)
        sanitize_report = {
            "changed": bool(g_model_report["changed"] or g_progress_report["changed"] or any(r["changed"] for r in z_reports)),
            "reports": [g_model_report, g_progress_report, *z_reports],
        }
        return g_model_clean, g_progress_clean, z_list_clean, sanitize_report

    def _build_lesson_epoch_schedule(self) -> list[int]:
        base = max(1, int(self.budget_equiv_epochs)) // max(1, self.total_lessons)
        remainder = max(1, int(self.budget_equiv_epochs)) % max(1, self.total_lessons)
        schedule = []
        for lesson_idx in range(self.total_lessons):
            schedule.append(base + (1 if lesson_idx < remainder else 0))
        return schedule

    def _lesson_index_for_epoch(self, epoch: int) -> int:
        cursor = 0
        for lesson_index, span in enumerate(self.lesson_epoch_schedule):
            cursor += span
            if epoch < cursor:
                return lesson_index
        return max(0, self.total_lessons - 1)

    def _lesson_bounds(self, lesson_index: int) -> tuple[int, int]:
        start = sum(self.lesson_epoch_schedule[:lesson_index])
        end = start + self.lesson_epoch_schedule[lesson_index] - 1
        return start, end

    def _inspect_policy_inputs(
        self, policy: MaestroPolicy, g_model: torch.Tensor, g_progress: torch.Tensor, z_list: list[torch.Tensor]
    ) -> dict[str, Any]:
        state, phi_out, mix_logits = policy._action_params(g_model, g_progress, z_list)
        raw_eta_mu = policy.lr_head(state).squeeze(-1)
        raw_u_mu = policy.usage_head(state).squeeze(-1)
        raw_value = policy.value_head(state).squeeze(-1)
        return {
            "state": _tensor_to_list(state),
            "mix_logits": _tensor_to_list(mix_logits),
            "raw_eta_mu": _tensor_to_list(raw_eta_mu),
            "raw_u_mu": _tensor_to_list(raw_u_mu),
            "raw_value": _tensor_to_list(raw_value),
            "all_finite": _all_finite(state, phi_out, mix_logits, raw_eta_mu, raw_u_mu, raw_value),
        }

    def _fallback_action(
        self, trainer, z_list: list[torch.Tensor], reason: str, policy_debug: dict[str, Any]
    ) -> tuple[MaestroAction, dict[str, Any]]:
        device = self._device(trainer)
        scores = torch.tensor(
            [float(z[0].detach().cpu().item()) if z.numel() > 0 else 0.0 for z in z_list],
            device=device,
            dtype=torch.float32,
        )
        scores = torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        if float(scores.abs().sum().item()) == 0.0:
            scores = torch.linspace(0.0, 1.0, steps=max(1, len(self.group_order)), device=device, dtype=torch.float32)
        scores = scores - scores.mean()
        weights = F.softmax(scores, dim=0)
        policy_config = self.policy.config if self.policy is not None else MaestroPolicyConfig()
        current_lr = self._current_lr(trainer)
        eta_value = min(policy_config.eta_max, max(policy_config.eta_min, current_lr))
        eta = torch.tensor(eta_value, device=device, dtype=torch.float32)
        usage = torch.tensor(FALLBACK_USAGE, device=device, dtype=torch.float32)
        zero = torch.zeros((), device=device, dtype=torch.float32)
        debug = {
            "source": "fallback",
            "reason": reason,
            "difficulty_scores": _tensor_to_list(scores),
            "fallback_eta": float(eta.item()),
            "fallback_usage": float(usage.item()),
            "policy_debug": policy_debug,
        }
        action = MaestroAction(
            w=weights.detach(),
            eta=eta.detach(),
            u=usage.detach(),
            log_prob=zero,
            value=zero,
            mix_entropy=zero,
            usage_entropy=zero,
        )
        return action, debug

    def _write_trace(self, *, status: str, error: dict[str, Any] | None = None) -> None:
        payload = {
            "policy": None if self.policy_meta is None else self.policy_meta.__dict__,
            "group_order": list(self.group_order),
            "horizon": int(self.total_lessons),
            "lessons": self.lesson_records,
            "epochs": self.epoch_records,
            "initial_val_loss": self.initial_val_loss,
            "budget_equiv_epochs": int(self.budget_equiv_epochs),
            "budget_mode": self.budget_mode,
            "final_budget_mode": self.final_budget_mode,
            "usage_mode": self.usage_mode,
            "eta_min": float(self.eta_min),
            "eta_max": float(self.eta_max),
            "train_size": int(self.train_size),
            "budget0": int(self.budget0),
            "remaining_budget": int(self.remaining_budget),
            "actual_samples_seen": int(self.actual_samples_seen),
            "status": status,
            "error": error,
        }
        (self.run_dir / "maestro_live_lesson_trace.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load_policy(self, trainer) -> MaestroPolicy:
        if self.policy is not None:
            return self.policy
        device = self._device(trainer)
        policy = MaestroPolicy(MaestroPolicyConfig(eta_min=self.eta_min, eta_max=self.eta_max)).to(device)
        state_dict, meta = _load_policy_checkpoint(self.policy_path, device)
        policy.load_state_dict(state_dict)
        policy.eval()
        meta.source_run = str(self.policy_source_run.resolve()) if self.policy_source_run and self.policy_source_run.exists() else None
        meta.action_mode = self.action_mode
        meta.action_seed = self.action_seed
        self.policy = policy
        self.policy_meta = meta
        return policy

    def _ensure_dataset_context(self, trainer) -> None:
        if self.dataset_image_files:
            return
        dataset = trainer.train_loader.dataset
        self.dataset_image_files = [str(Path(p).resolve()) for p in getattr(dataset, "im_files", [])]
        self.dataset_groups = [self.train_groups.get(path, "medium") for path in self.dataset_image_files]
        self.train_size = len(self.dataset_image_files)
        self.budget0 = self.train_size * max(1, self.budget_equiv_epochs)
        self.remaining_budget = self.budget0
        self.group_counts = Counter(self.dataset_groups)
        for idx, group in enumerate(self.dataset_groups):
            self.group_to_indices.setdefault(group, []).append(idx)
        for offset, group in enumerate(self.group_order):
            indices = self.group_to_indices.get(group, [])
            if not indices:
                self.probe_indices_by_group[group] = []
                continue
            rng = random.Random(self.seed + 1000 + offset)
            if len(indices) <= self.probe_images_per_group:
                chosen = list(indices)
            else:
                chosen = rng.sample(indices, self.probe_images_per_group)
            self.probe_indices_by_group[group] = sorted(chosen)

    def _disable_scheduler(self, trainer) -> None:
        if self.scheduler_disabled:
            return
        disable_ultralytics_scheduler(trainer)
        self.scheduler_disabled = True

    def _param_norm(self, model: torch.nn.Module) -> float:
        with torch.no_grad():
            norms = [p.detach().norm().item() for p in model.parameters() if p.requires_grad]
        return sum(norms) / max(1, len(norms))

    def _patch_optimizer_step(self, trainer) -> None:
        if self.optimizer_step_patched:
            return

        def optimizer_step_with_stats() -> None:
            trainer.scaler.unscale_(trainer.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), max_norm=5.0)
            grad_vec = _flatten_grads(trainer.model).float()
            if grad_vec.numel() > 0:
                grad_vec = torch.nan_to_num(grad_vec, nan=0.0, posinf=0.0, neginf=0.0)
            if grad_vec.numel() > 0:
                grad_norm_value = float(grad_norm.item())
                if not math.isfinite(grad_norm_value):
                    grad_norm_value = float(grad_vec.norm().item())
                grad_norm_value = max(1e-6, grad_norm_value)
                self.grad_norm_ema = 0.9 * self.grad_norm_ema + 0.1 * grad_norm_value
                if self.prev_grad_vec is not None and self.prev_grad_vec.numel() > 0:
                    cos_val = _cosine(grad_vec, self.prev_grad_vec)
                    if math.isfinite(cos_val):
                        self.last_grad_cos = 0.9 * self.last_grad_cos + 0.1 * cos_val
                self.prev_grad_vec = grad_vec.clone()
                if self.grad_ema is None or self.grad_ema.numel() != grad_vec.numel():
                    self.grad_ema = grad_vec.clone()
                else:
                    self.grad_ema = 0.9 * self.grad_ema + 0.1 * grad_vec
                if self.global_grad_ema is None or self.global_grad_ema.numel() != grad_vec.numel():
                    self.global_grad_ema = grad_vec.clone()
                else:
                    self.global_grad_ema = self.grad_ema_beta * self.global_grad_ema + (1.0 - self.grad_ema_beta) * grad_vec
            trainer.scaler.step(trainer.optimizer)
            trainer.scaler.update()
            trainer.optimizer.zero_grad()
            if trainer.ema:
                trainer.ema.update(trainer.model)

        trainer.optimizer_step = optimizer_step_with_stats
        self.optimizer_step_patched = True

    def _estimate_flops(self, trainer) -> float:
        model = trainer.model
        num_params = sum(p.numel() for p in model.parameters())
        flops_acc = 0.0
        prev_mode = model.training

        def hook(module: torch.nn.Module, _inputs, output) -> None:
            nonlocal flops_acc
            try:
                if isinstance(module, torch.nn.Conv2d):
                    out = output[0] if isinstance(output, (list, tuple)) else output
                    out_h, out_w = out.shape[-2], out.shape[-1]
                    kernel_ops = module.kernel_size[0] * module.kernel_size[1] * (module.in_channels / module.groups)
                    flops_acc += float(kernel_ops * module.out_channels * out_h * out_w)
                elif isinstance(module, torch.nn.Linear):
                    flops_acc += float(module.in_features * module.out_features)
            except Exception:
                pass

        hooks = []
        for module in model.modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                hooks.append(module.register_forward_hook(hook))
        try:
            model.eval()
            sample_batch = next(iter(trainer.train_loader))
            sample_batch = trainer.preprocess_batch(sample_batch)
            with torch.no_grad():
                _ = model(sample_batch["img"])
        except Exception:
            flops_acc = float(2 * num_params)
        finally:
            model.train(prev_mode)
            for handle in hooks:
                handle.remove()
        if flops_acc <= 0:
            flops_acc = float(2 * num_params)
        return float(2.0 * flops_acc)

    def _compute_g_model(self, trainer) -> torch.Tensor:
        device = self._device(trainer)
        if self.model_stats is None:
            num_params = sum(p.numel() for p in trainer.model.parameters())
            widths = [p.numel() for p in trainer.model.parameters() if p.ndim > 1] or [num_params]
            widths_sorted = sorted(widths)
            median_width = widths_sorted[len(widths_sorted) // 2]
            self.model_stats = {
                "num_params": float(num_params),
                "longest_depth": float(max(1, _longest_module_param_depth(trainer.model))),
                "median_width": float(median_width),
                "flops_est": float(self._estimate_flops(trainer)),
            }
        weights = torch.cat([p.detach().view(-1).float() for p in trainer.model.parameters() if p.requires_grad])
        if weights.numel() > 0:
            mags = weights.abs()
            med = torch.quantile(mags, 0.5)
            q25 = torch.quantile(mags, 0.25)
            q75 = torch.quantile(mags, 0.75)
            thresh = torch.clamp(med - 0.5 * (q75 - q25), min=1e-6)
            sparsity = float((mags < thresh).float().mean().item())
        else:
            sparsity = 0.0
        feats = [
            math.log(self.model_stats["num_params"] + 1e-8),
            math.log(self.model_stats["flops_est"] + 1e-8),
            float(self.model_stats["longest_depth"]),
            math.log(max(1.0, self.model_stats["median_width"])),
            sparsity,
        ]
        return torch.tensor(feats, device=device, dtype=torch.float32)

    def _estimate_val_loss(self, trainer, max_batches: int | None = None) -> float:
        model = trainer.model
        prev_mode = model.training
        model.eval()
        total = 0.0
        count = 0
        try:
            with torch.no_grad():
                for batch_idx, batch in enumerate(trainer.test_loader):
                    batch = trainer.preprocess_batch(batch)
                    preds = model(batch["img"])
                    _loss_total, loss_items = model.loss(batch, preds)
                    loss_value = float(loss_items.sum().item())
                    batch_size = int(batch["img"].shape[0])
                    total += loss_value * batch_size
                    count += batch_size
                    if max_batches is not None and max_batches > 0 and batch_idx + 1 >= max_batches:
                        break
        finally:
            model.train(prev_mode)
        return total / max(1, count)

    def _current_lr(self, trainer) -> float:
        return float(trainer.optimizer.param_groups[0].get("lr", 0.0))

    def _compute_g_progress(self, trainer, lesson_index: int, current_epoch: int) -> torch.Tensor:
        device = self._device(trainer)
        _ = current_epoch
        budget_ratio = float(self.remaining_budget) / float(max(1, self.budget0))
        pg = trainer.optimizer.param_groups[0]
        if "betas" in pg:
            momentum = float(pg["betas"][0])
        else:
            momentum = float(pg.get("momentum", 0.0))
        weight_decay = float(pg.get("weight_decay", 0.0))
        val_loss = self.val_loss_ema
        if val_loss is None:
            val_loss = self.initial_val_loss if self.initial_val_loss is not None else 1.0
        train_loss = self.train_loss_ema if self.train_loss_ema is not None else self.last_seg_train_loss
        val_slope = 0.0
        if len(self.val_loss_trace) >= 2:
            recent = self.val_loss_trace[-5:]
            xs = np.arange(len(recent), dtype=np.float32)
            ys = np.asarray(recent, dtype=np.float32)
            coeffs = np.polyfit(xs, ys, deg=1)
            val_slope = float(coeffs[0])
        feats = [
            float(lesson_index) / float(max(1, self.total_lessons)),
            float(budget_ratio),
            self._current_lr(trainer),
            momentum,
            math.log(weight_decay + 1e-8),
            float(val_loss),
            float(train_loss - val_loss),
            float(val_slope),
            float(self.last_update_ratio_ema),
            float(self.last_grad_cos),
            math.log(self.grad_norm_ema + 1e-8),
        ]
        return torch.tensor(feats, device=device, dtype=torch.float32)

    def _build_probe_batch(self, trainer, indices: list[int]) -> dict[str, Any]:
        dataset = trainer.train_loader.dataset
        items = [dataset[i] for i in indices]
        batch = dataset.collate_fn(items)
        return trainer.preprocess_batch(batch)

    def _extract_detection_train_feats(self, preds_train: Any) -> list[torch.Tensor]:
        if isinstance(preds_train, dict):
            if "one2many" in preds_train and isinstance(preds_train["one2many"], list):
                return preds_train["one2many"]
            if "pred" in preds_train and isinstance(preds_train["pred"], list):
                return preds_train["pred"]
        if isinstance(preds_train, (list, tuple)):
            if preds_train and all(isinstance(x, torch.Tensor) for x in preds_train):
                return list(preds_train)
            if len(preds_train) >= 2 and isinstance(preds_train[1], list):
                return preds_train[1]
        raise TypeError(f"Unsupported detection prediction type: {type(preds_train)!r}")

    def _ece5_from_detection_batch(self, preds_train: list[torch.Tensor], batch: dict[str, Any], criterion) -> float:
        feats = preds_train
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], criterion.no, -1) for xi in feats], 2).split(
            (criterion.reg_max * 4, criterion.nc), 1
        )
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=pred_scores.device, dtype=dtype) * criterion.stride[0]
        anchor_points, stride_tensor = make_anchors(feats, criterion.stride, 0.5)

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = criterion.preprocess(targets, batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        pred_bboxes = criterion.bbox_decode(anchor_points, pred_distri)
        _, _, target_scores, _fg_mask, _ = criterion.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        conf = pred_scores.detach().sigmoid().amax(dim=-1).reshape(-1)
        target = target_scores.amax(dim=-1).reshape(-1).to(conf.dtype)
        bins = torch.linspace(0.0, 1.0, steps=6, device=conf.device)
        ece = torch.tensor(0.0, device=conf.device)
        for idx in range(5):
            if idx < 4:
                mask = (conf >= bins[idx]) & (conf < bins[idx + 1])
            else:
                mask = (conf >= bins[idx]) & (conf <= bins[idx + 1])
            if mask.sum() == 0:
                continue
            avg_conf = conf[mask].mean()
            avg_target = target[mask].mean()
            ece = ece + torch.abs(avg_target - avg_conf) * (mask.float().mean())
        return float(ece.item())

    def _compute_z_for_group(self, trainer, group: str) -> torch.Tensor:
        device = self._device(trainer)
        indices = self.probe_indices_by_group.get(group, [])
        group_size = len(self.group_to_indices.get(group, []))
        if not indices:
            return torch.tensor([1.0, 0.1, 0.5, 0.1, math.log(1e-3), 0.0, math.log(1.0), math.log(1.0)], device=device)

        model = trainer.model
        prev_mode = model.training
        per_probe_losses: list[float] = []
        entropies: list[float] = []
        grad_norm = max(1e-3, self.grad_norm_ema)
        cos_grad = 0.0
        ece5 = 0.1
        eff_rank = 1.0

        try:
            model.train()
            with torch.no_grad():
                batch = self._build_probe_batch(
                    trainer,
                    indices[: min(len(indices), max(1, self.probe_batch_size), self.probe_images_per_group)],
                )
                preds_train = self._extract_detection_train_feats(model(batch["img"]))
                _loss_total, loss_items = model.loss(batch, preds_train)
                per_probe_losses.append(float(loss_items.sum().item()))

                batch_size = int(batch["img"].shape[0])
                raw_outputs = torch.cat([xi.view(batch_size, xi.shape[1], -1) for xi in preds_train], dim=2)
                cls_logits = raw_outputs[:, model.criterion.reg_max * 4 :, :].permute(0, 2, 1).contiguous()
                obj_probs = torch.sigmoid(cls_logits).amax(dim=-1)
                obj_ent = -obj_probs * torch.log(obj_probs + 1e-8) - (1.0 - obj_probs) * torch.log(1.0 - obj_probs + 1e-8)
                entropies.append(float(obj_ent.mean().item()))
                if cls_logits.shape[-1] > 1:
                    cls_probs = torch.softmax(cls_logits, dim=-1)
                    cls_ent = (-cls_probs * torch.log(cls_probs + 1e-8)).sum(dim=-1)
                    entropies.append(float(cls_ent.mean().item()))
                else:
                    entropies.append(0.0)

                flat_outputs = torch.cat([xi.detach().reshape(batch_size, -1) for xi in preds_train], dim=1)
                if flat_outputs.shape[1] > 2048:
                    flat_outputs = flat_outputs[:, :2048]
                eff_rank = _effective_rank(flat_outputs)
                grad_norm = max(1e-3, float(raw_outputs.detach().norm().item()))
                if getattr(model, "criterion", None) is not None:
                    ece5 = self._ece5_from_detection_batch(preds_train, batch, model.criterion)
        finally:
            model.train(prev_mode)

        vals = torch.tensor(per_probe_losses, dtype=torch.float32)
        mean_nll = float(vals.mean().item()) if vals.numel() else 1.0
        median_nll = float(torch.quantile(vals, 0.5).item()) if vals.numel() else 1.0
        q75 = float(torch.quantile(vals, 0.75).item()) if vals.numel() else 1.1
        q25 = float(torch.quantile(vals, 0.25).item()) if vals.numel() else 1.0
        iqr_nll = max(0.01, q75 - q25)

        history = self.nll_history_per_group[group]
        history.append(median_nll)
        if len(history) > self.max_history_length:
            history.pop(0)
        if len(history) >= 10:
            hist = torch.tensor(history, dtype=torch.float32)
            running_median = float(torch.quantile(hist, 0.5).item())
            running_iqr = float((torch.quantile(hist, 0.75) - torch.quantile(hist, 0.25)).item())
            running_iqr = max(0.01, running_iqr)
            mean_nll_norm = (mean_nll - running_median) / running_iqr
            iqr_nll_norm = iqr_nll / running_iqr
        else:
            mean_nll_norm = mean_nll
            iqr_nll_norm = iqr_nll

        entropy_mean = float(np.mean(entropies)) if entropies else 0.5
        z = torch.tensor(
            [
                float(mean_nll_norm),
                float(iqr_nll_norm),
                max(0.01, float(entropy_mean)),
                max(0.01, float(ece5)),
                math.log(max(1e-3, grad_norm)),
                float(cos_grad),
                math.log(max(1.0, eff_rank)),
                math.log(max(1.0, group_size)),
            ],
            device=device,
            dtype=torch.float32,
        )
        if group in self.z_ema:
            z = self.ema_beta * self.z_ema[group] + (1.0 - self.ema_beta) * z
        self.z_ema[group] = z.detach()
        return z

    def _compute_state(self, trainer, lesson_index: int, current_epoch: int) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], dict[str, Any]]:
        g_model = self._compute_g_model(trainer)
        g_progress = self._compute_g_progress(trainer, lesson_index=lesson_index, current_epoch=current_epoch)
        z_list = [self._compute_z_for_group(trainer, group) for group in self.group_order]
        state_payload = self._state_payload(g_model, g_progress, z_list)
        return g_model, g_progress, z_list, state_payload

    def _base_budget_for_lesson(self) -> int:
        if self.budget_mode == "per_segment":
            return max(1, int(round(float(self.budget0) / max(1, self.total_lessons))))
        return max(1, int(self.remaining_budget))

    def _segment_num_samples_from_usage(self, raw_u: float, lesson_index: int) -> tuple[int, dict[str, Any]]:
        remaining_budget_before = max(0, int(self.remaining_budget))
        if remaining_budget_before <= 0:
            return 0, {
                "budget_mode": self.budget_mode,
                "remaining_budget_before": remaining_budget_before,
                "base_budget": 0,
                "usage_requested": float(raw_u),
                "usage_applied": 0.0,
                "requested_num_samples": 0,
                "actual_num_samples": 0,
                "exact_budget_override": False,
            }

        base_budget = min(remaining_budget_before, self._base_budget_for_lesson())
        requested = max(1, int(round(float(raw_u) * float(base_budget))))
        if self.final_budget_mode == "exhaust" and lesson_index + 1 >= self.total_lessons:
            actual = remaining_budget_before
            exact_override = requested != actual
        else:
            actual = min(requested, remaining_budget_before)
            exact_override = False
        usage_applied = float(actual) / float(max(1, base_budget))
        return actual, {
            "budget_mode": self.budget_mode,
            "remaining_budget_before": remaining_budget_before,
            "base_budget": int(base_budget),
            "usage_requested": float(raw_u),
            "usage_applied": float(usage_applied),
            "requested_num_samples": int(requested),
            "actual_num_samples": int(actual),
            "exact_budget_override": bool(exact_override),
        }

    def _set_lesson_lr(self, trainer, lr: float) -> None:
        for group in trainer.optimizer.param_groups:
            group["lr"] = float(lr)
            group["initial_lr"] = float(lr)

    def _sampling_seed(self, epoch: int) -> int:
        return int(self.seed + epoch)

    def _rebuild_train_loader(self, trainer, weights: dict[str, float], epoch: int, num_samples: int) -> dict[str, float]:
        dataset = trainer.train_loader.dataset
        per_example_weights, normalized = build_per_example_sampling_weights(self.dataset_groups, self.group_counts, weights)
        generator = torch.Generator()
        generator.manual_seed(self._sampling_seed(epoch))
        sampler = WeightedRandomSampler(
            weights=per_example_weights,
            num_samples=max(1, int(num_samples)),
            replacement=True,
            generator=generator,
        )
        trainer.train_loader = InfiniteDataLoader(
            dataset=dataset,
            batch_size=trainer.train_loader.batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=trainer.train_loader.num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=getattr(dataset, "collate_fn", None),
            drop_last=False,
        )
        return normalized

    def _audit_lesson_sampling(self, weights: dict[str, float], epoch: int, num_samples: int) -> dict[str, Any]:
        audit = simulate_group_mixture_sampling(
            dataset_groups=self.dataset_groups,
            group_counts=self.group_counts,
            weights=weights,
            num_samples=num_samples,
            seed=self._sampling_seed(epoch),
        )
        audit["train_group_counts"] = {group: int(self.group_counts.get(group, 0)) for group in GROUP_ORDER}
        return audit

    def _activate_lesson(self, trainer, current_epoch: int, lesson_index: int) -> None:
        policy = self._load_policy(trainer)
        g_model_raw, g_progress_raw, z_list_raw, raw_state_payload = self._compute_state(
            trainer, lesson_index=lesson_index, current_epoch=current_epoch
        )
        g_model, g_progress, z_list, sanitize_report = self._sanitize_state_inputs(
            g_model_raw, g_progress_raw, z_list_raw
        )
        sanitized_state_payload = self._state_payload(g_model, g_progress, z_list)

        if self.action_mode == "stochastic" and self.action_seed is not None:
            action_seed = int(self.action_seed) + lesson_index
            torch.manual_seed(action_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(action_seed)
        else:
            action_seed = None

        policy_debug = self._inspect_policy_inputs(policy, g_model, g_progress, z_list)
        if not policy_debug["all_finite"]:
            action, action_debug = self._fallback_action(
                trainer,
                z_list=z_list,
                reason="nonfinite_policy_inputs",
                policy_debug=policy_debug,
            )
        else:
            if self.action_mode == "mean":
                action = policy.act_mean(g_model, g_progress, z_list, usage_mode=self.usage_mode)
                action_debug = {
                    "source": "policy_mean",
                    "policy_debug": policy_debug,
                }
            else:
                action = policy.act(g_model, g_progress, z_list, usage_mode=self.usage_mode)
                action_debug = {
                    "source": "policy_stochastic",
                    "policy_debug": policy_debug,
                    "action_seed": action_seed,
                }

        if not _all_finite(action.w, action.eta.view(1), action.u.view(1), action.log_prob.view(1), action.value.view(1)):
            action, action_debug = self._fallback_action(
                trainer,
                z_list=z_list,
                reason="nonfinite_policy_action",
                policy_debug=policy_debug,
            )

        raw_weights = [float(x) for x in action.w.detach().cpu().tolist()]
        weights_sum = sum(raw_weights)
        if weights_sum <= 0:
            raw_weights = [1.0 / len(self.group_order) for _ in self.group_order]
        else:
            raw_weights = [x / weights_sum for x in raw_weights]
        weights = {group: weight for group, weight in zip(self.group_order, raw_weights)}
        eta = float(action.eta.detach().cpu().item())
        usage = float(action.u.detach().cpu().item())
        num_samples, budget_info = self._segment_num_samples_from_usage(usage, lesson_index=lesson_index)
        self.remaining_budget = max(0, self.remaining_budget - num_samples)
        self.actual_samples_seen += num_samples
        self.current_lesson_num_samples = num_samples
        lesson_start_epoch, lesson_end_epoch = self._lesson_bounds(lesson_index)
        segment_epochs = self.lesson_epoch_schedule[lesson_index]
        normalized_weights = build_per_example_sampling_weights(self.dataset_groups, self.group_counts, weights)[1]
        self._set_lesson_lr(trainer, eta)
        self.current_segment_param_norm_before = self._param_norm(trainer.model)
        sampling_audit = self._audit_lesson_sampling(weights=weights, epoch=current_epoch, num_samples=num_samples)
        self.active_lesson_index = lesson_index
        self.current_lesson_total_epochs = segment_epochs
        self.current_lesson_epochs_remaining = segment_epochs
        self.current_lesson_remaining_samples = num_samples
        self.current_segment_train_loss_weighted = 0.0
        self.current_segment_sample_count = 0

        record = {
            "lesson_index": lesson_index + 1,
            "group_order": list(self.group_order),
            "start_epoch": lesson_start_epoch + 1,
            "end_epoch": lesson_end_epoch + 1,
            "segment_epochs": segment_epochs,
            "weights": weights,
            "normalized_weights": normalized_weights,
            "eta": eta,
            "usage": usage,
            "usage_applied": float(budget_info["usage_applied"]),
            "usage_mode": self.usage_mode,
            "num_samples": int(num_samples),
            "budget_info": {
                **budget_info,
                "remaining_budget_after": int(self.remaining_budget),
                "actual_samples_seen": int(self.actual_samples_seen),
            },
            "sampling_audit": sampling_audit,
            "epoch_sample_plan": [],
            "state_raw": raw_state_payload,
            "state_sanitized": sanitized_state_payload,
            "state_sanitize_report": sanitize_report,
            "action_debug": {
                **action_debug,
                "weights": raw_weights,
                "group_order": list(self.group_order),
                "eta": eta,
                "usage": usage,
                "usage_mode": self.usage_mode,
                "log_prob": float(action.log_prob.detach().cpu().item()),
                "value": float(action.value.detach().cpu().item()),
                "mix_entropy": float(action.mix_entropy.detach().cpu().item()),
                "usage_entropy": float(action.usage_entropy.detach().cpu().item()),
            },
            "group_counts": dict(self.group_counts),
            "action_mode": self.action_mode,
            "action_seed": action_seed,
        }
        self.lesson_records.append(record)
        self.current_lesson = record
        print(
            f"[maestro-live] lesson={record['lesson_index']} epoch={record['start_epoch']} "
            f"eta={eta:.6f} usage={usage:.3f} usage_applied={record['usage_applied']:.3f} "
            f"samples={num_samples} remaining={self.remaining_budget} source={record['action_debug']['source']} "
            f"order={','.join(self.group_order)} sanitized={sanitize_report['changed']} "
            f"weights={json.dumps(weights, sort_keys=True)}",
            flush=True,
        )
        self._write_trace(status="running")

    def _prepare_epoch_loader(self, trainer, current_epoch: int) -> None:
        if self.current_lesson is None or self.current_lesson_epochs_remaining <= 0:
            raise RuntimeError("No active lesson available to prepare epoch loader")
        if self.current_lesson_epochs_remaining == 1:
            num_samples = self.current_lesson_remaining_samples
        else:
            num_samples = (self.current_lesson_remaining_samples + self.current_lesson_epochs_remaining - 1) // self.current_lesson_epochs_remaining
        num_samples = max(1, int(num_samples))
        self.current_epoch_num_samples = num_samples
        self.current_lesson_remaining_samples = max(0, int(self.current_lesson_remaining_samples - num_samples))
        self.current_lesson_epochs_remaining = max(0, int(self.current_lesson_epochs_remaining - 1))
        self.current_lesson["epoch_sample_plan"].append(
            {
                "epoch": int(current_epoch) + 1,
                "num_samples": int(num_samples),
                "lesson_remaining_samples_after_plan": int(self.current_lesson_remaining_samples),
                "lesson_remaining_epochs_after_plan": int(self.current_lesson_epochs_remaining),
            }
        )
        self._rebuild_train_loader(trainer, weights=self.current_lesson["weights"], epoch=current_epoch, num_samples=num_samples)
        self._set_lesson_lr(trainer, float(self.current_lesson["eta"]))

    def on_pretrain_routine_end(self, trainer) -> None:
        self._ensure_dataset_context(trainer)
        self.remaining_budget = self.budget0
        self.actual_samples_seen = 0
        self.current_lesson_num_samples = 0
        self.current_segment_param_norm_before = None
        self._disable_scheduler(trainer)
        self._patch_optimizer_step(trainer)
        self.grad_norm_ema = 1.0
        self.last_grad_cos = 0.0
        self.last_update_ratio = 0.0
        self.last_update_ratio_ema = 0.0
        self.last_seg_train_loss = 0.0
        self.prev_grad_vec = None
        self.grad_ema = None
        self.global_grad_ema = None
        self.train_loss_ema = None
        self.val_loss_ema = None
        self.last_epoch_recorded = None
        self.nll_history_per_group = {name: [] for name in self.group_order}
        self.z_ema = {}
        if getattr(trainer, "loss_items", None) is None:
            trainer.loss_items = torch.zeros(3, device=self._device(trainer), dtype=torch.float32)
        epoch_prev = getattr(trainer, "epoch", None)
        trainer.epoch = -1
        initial_metrics = trainer.validator(trainer)
        if epoch_prev is None:
            delattr(trainer, "epoch")
        else:
            trainer.epoch = epoch_prev
        initial_val_loss = _extract_val_loss(initial_metrics)
        if initial_val_loss is None:
            initial_val_loss = self._estimate_val_loss(trainer, max_batches=self.val_loss_batches)
        self.initial_val_loss = float(initial_val_loss)
        self.val_loss_trace = [float(self.initial_val_loss)]
        self.val_loss_ema = float(self.initial_val_loss)

    def on_train_epoch_start(self, trainer) -> None:
        epoch = int(trainer.epoch)
        self._ensure_dataset_context(trainer)
        lesson_index = self._lesson_index_for_epoch(epoch)
        if self.active_lesson_index != lesson_index:
            self._activate_lesson(trainer, current_epoch=epoch, lesson_index=lesson_index)
        self._prepare_epoch_loader(trainer, current_epoch=epoch)

    def on_train_batch_start(self, trainer) -> None:
        if self.current_lesson is not None:
            self._set_lesson_lr(trainer, float(self.current_lesson["eta"]))

    def on_fit_epoch_end(self, trainer) -> None:
        epoch_num = int(trainer.epoch) + 1
        if self.last_epoch_recorded == epoch_num:
            return
        self.last_epoch_recorded = epoch_num
        train_loss = float(trainer.tloss.sum().item()) if isinstance(trainer.tloss, torch.Tensor) else _safe_float(trainer.tloss, 0.0)
        val_loss = _extract_val_loss(trainer.metrics)
        if val_loss is None:
            val_loss = self._estimate_val_loss(trainer, max_batches=self.val_loss_batches)
        val_map50 = _extract_val_map50(trainer.metrics)
        self.current_segment_train_loss_weighted += train_loss * max(1, int(self.current_epoch_num_samples))
        self.current_segment_sample_count += max(1, int(self.current_epoch_num_samples))
        segment_boundary = bool(self.current_lesson is not None and int(trainer.epoch) + 1 >= int(self.current_lesson["end_epoch"]))
        if segment_boundary:
            self.last_seg_train_loss = self.current_segment_train_loss_weighted / max(1, self.current_segment_sample_count)
            if self.train_loss_ema is None:
                self.train_loss_ema = self.last_seg_train_loss
            else:
                self.train_loss_ema = self.ema_beta * self.train_loss_ema + (1.0 - self.ema_beta) * self.last_seg_train_loss
            if self.val_loss_ema is None:
                self.val_loss_ema = val_loss
            else:
                self.val_loss_ema = self.ema_beta * self.val_loss_ema + (1.0 - self.ema_beta) * val_loss
            param_norm_after = self._param_norm(trainer.model)
            if self.current_segment_param_norm_before is not None:
                self.last_update_ratio = abs(param_norm_after - self.current_segment_param_norm_before) / max(
                    1e-6, self.current_segment_param_norm_before
                )
                self.last_update_ratio_ema = self.ema_beta * self.last_update_ratio_ema + (1.0 - self.ema_beta) * self.last_update_ratio
            self.current_segment_param_norm_before = None
            self.current_segment_train_loss_weighted = 0.0
            self.current_segment_sample_count = 0
            self.train_loss_trace.append(self.last_seg_train_loss)
            self.val_loss_trace.append(val_loss)
        self.epoch_records.append(
            {
                "epoch": epoch_num,
                "lesson_index": self.current_lesson["lesson_index"] if self.current_lesson else None,
                "num_samples": int(self.current_epoch_num_samples),
                "samples_seen_cumulative": int(self.actual_samples_seen),
                "remaining_budget": int(self.remaining_budget),
                "train_loss": train_loss,
                "val_loss": float(val_loss),
                "val_map50": None if val_map50 is None else float(val_map50),
                "segment_boundary": segment_boundary,
                "lr": self._current_lr(trainer),
                "update_ratio_ema": float(self.last_update_ratio_ema),
                "grad_norm_ema": float(self.grad_norm_ema),
                "grad_cos_ema": float(self.last_grad_cos),
            }
        )
        self._write_trace(status="running")

    def on_train_end(self, _trainer) -> None:
        self._write_trace(status="completed")


def build_live_maestro_callbacks(args: argparse.Namespace, metadata: QuantileMetadata, run_dir: Path):
    train_groups = metadata.image_to_group("train")
    maestro_horizon = int(args.maestro_horizon) if args.maestro_horizon is not None else int(args.lessons)
    group_order = parse_group_order(args.maestro_group_order)
    controller = LiveMaestroLessonController(
        train_groups=train_groups,
        run_dir=run_dir,
        budget_equiv_epochs=int(args.epochs),
        total_lessons=maestro_horizon,
        seed=int(args.seed),
        policy_path=args.policy_path.resolve(),
        policy_source_run=args.policy_source_run.resolve() if args.policy_source_run is not None else None,
        action_mode=str(args.maestro_action_mode),
        usage_mode=str(args.maestro_usage_mode),
        action_seed=args.maestro_action_seed,
        budget_mode=str(args.maestro_budget_mode),
        final_budget_mode=str(args.maestro_final_budget_mode),
        eta_min=float(args.maestro_eta_min),
        eta_max=float(args.maestro_eta_max),
        group_order=group_order,
        probe_images_per_group=int(args.probe_images_per_group),
        probe_batch_size=int(args.probe_batch_size),
        val_loss_batches=int(args.val_loss_batches),
    )
    return controller, {
        "on_pretrain_routine_end": controller.on_pretrain_routine_end,
        "on_train_epoch_start": controller.on_train_epoch_start,
        "on_train_batch_start": controller.on_train_batch_start,
        "on_fit_epoch_end": controller.on_fit_epoch_end,
        "on_train_end": controller.on_train_end,
    }


def run_training(args: argparse.Namespace) -> Path:
    if args.curriculum == "maestro" and args.lessons < 1:
        raise ValueError("--lessons must be >= 1 for curriculum=maestro")
    if args.curriculum == "maestro" and args.maestro_horizon is not None and int(args.maestro_horizon) < 1:
        raise ValueError("--maestro-horizon must be >= 1 for curriculum=maestro")
    if args.curriculum == "maestro" and args.maestro_horizon is not None and int(args.maestro_horizon) > int(args.epochs):
        raise ValueError("--maestro-horizon must be <= --epochs for the current YOLOv8 adapter")
    if args.curriculum == "maestro" and float(args.maestro_eta_min) <= 0.0:
        raise ValueError("--maestro-eta-min must be > 0 for curriculum=maestro")
    if args.curriculum == "maestro" and float(args.maestro_eta_min) >= float(args.maestro_eta_max):
        raise ValueError("--maestro-eta-min must be < --maestro-eta-max for curriculum=maestro")
    if args.curriculum == "maestro":
        parse_group_order(args.maestro_group_order)
    dataset_root = args.dataset_root.resolve()
    experiment_root = args.experiment_root.resolve()
    run_dir = experiment_root / args.curriculum
    run_dir.mkdir(parents=True, exist_ok=True)

    metadata, metadata_path = ensure_metadata(experiment_root, dataset_root, group_stat=args.group_stat)

    seed_everything(args.seed)
    model = YOLO(str(args.model.resolve()))
    controller = None
    if args.curriculum == "maestro":
        controller, callbacks = build_live_maestro_callbacks(args=args, metadata=metadata, run_dir=run_dir)
        for event, callback in callbacks.items():
            model.add_callback(event, callback)
    elif args.disable_scheduler:
        model.add_callback("on_pretrain_routine_end", disable_ultralytics_scheduler)

    train_kwargs = {
        "data": str((dataset_root / "data.yaml").resolve()),
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": args.device,
        "workers": args.workers,
        "seed": args.seed,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "close_mosaic": 0,
        "amp": False,
        "project": str(run_dir),
        "name": "train",
        "exist_ok": True,
        "verbose": True,
        "deterministic": True,
        "val": True,
    }
    try:
        model.train(**train_kwargs)
    except Exception as exc:
        if controller is not None:
            controller._write_trace(
                status="failed",
                error={
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
        raise

    best_weights = run_dir / "train" / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Expected trained weights at {best_weights}")

    evaluation = evaluate_groups(
        model_path=best_weights,
        dataset_root=dataset_root,
        metadata=metadata,
        split_name=args.eval_split,
        out_dir=run_dir,
        device=args.device,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
    )

    lesson_trace_path = run_dir / "maestro_live_lesson_trace.json"
    summary = {
        "curriculum": args.curriculum,
        "dataset_root": str(dataset_root),
        "metadata_path": str(metadata_path.resolve()),
        "score_stat": metadata.score_stat,
        "thresholds": metadata.thresholds,
        "counts_by_split": metadata.counts_by_split,
        "model": str(args.model.resolve()),
        "train_args": {
            "equivalent_epochs": args.epochs,
            "lessons": args.lessons,
            "maestro_horizon": None if args.curriculum != "maestro" else (args.maestro_horizon or args.lessons),
            "ultralytics_epochs": args.epochs,
            "batch": args.batch,
            "imgsz": args.imgsz,
            "workers": args.workers,
            "device": args.device,
            "seed": args.seed,
            "optimizer": args.optimizer,
            "lr0": args.lr0,
            "weight_decay": args.weight_decay,
            "warmup_epochs": args.warmup_epochs,
            "disable_scheduler": bool(args.disable_scheduler),
            "amp": False,
            "maestro_usage_mode": None if args.curriculum != "maestro" else args.maestro_usage_mode,
            "maestro_budget_mode": None if args.curriculum != "maestro" else args.maestro_budget_mode,
            "maestro_final_budget_mode": None if args.curriculum != "maestro" else args.maestro_final_budget_mode,
            "maestro_group_order": None if args.curriculum != "maestro" else list(parse_group_order(args.maestro_group_order)),
            "maestro_eta_min": None if args.curriculum != "maestro" else float(args.maestro_eta_min),
            "maestro_eta_max": None if args.curriculum != "maestro" else float(args.maestro_eta_max),
        },
        "maestro_source": None
        if controller is None or controller.policy_meta is None
        else {
            **controller.policy_meta.__dict__,
            "policy_source_run_exists": bool(args.policy_source_run and args.policy_source_run.exists()),
        },
        "lesson_trace_path": str(lesson_trace_path.resolve()) if lesson_trace_path.exists() else None,
        "weights_path": str(best_weights.resolve()),
        "target_total_samples": None if controller is None else int(controller.budget0),
        "actual_total_samples": None if controller is None else int(controller.actual_samples_seen),
        "evaluation": evaluation,
    }
    summary_path = run_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps({"summary_path": str(summary_path.resolve()), "evaluation": evaluation}, indent=2), flush=True)

    if args.compare_with is not None and args.compare_with.exists():
        comparison = compare_summaries(args.compare_with.resolve(), summary_path.resolve())
        comparison_path = experiment_root / "comparison.json"
        comparison_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        print(json.dumps({"comparison_path": str(comparison_path.resolve()), "comparison": comparison}, indent=2), flush=True)

    return summary_path


def run_compare(args: argparse.Namespace) -> None:
    comparison = compare_summaries(args.standard_summary.resolve(), args.maestro_summary.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps(comparison, indent=2), flush=True)


def run_audit(args: argparse.Namespace) -> None:
    dataset_root = args.dataset_root.resolve()
    metadata = collect_quantile_metadata(dataset_root, group_stat=args.group_stat)
    grouping_audit = build_grouping_audit(metadata)
    train_groups = metadata.image_to_group("train")
    train_records = [rec for rec in metadata.records if rec["split"] == "train"]
    train_image_files = [str(Path(rec["image_file"]).resolve()) for rec in train_records]
    dataset_groups = [train_groups.get(path, "medium") for path in train_image_files]
    group_counts = Counter(dataset_groups)

    sample_count = max(1, int(args.sample_count))
    sampler_checks = {
        "uniform": {"easy": 1.0 / 3.0, "medium": 1.0 / 3.0, "hard": 1.0 / 3.0},
        "easy_heavy": {"easy": 0.80, "medium": 0.15, "hard": 0.05},
        "medium_heavy": {"easy": 0.10, "medium": 0.80, "hard": 0.10},
        "hard_heavy": {"easy": 0.05, "medium": 0.15, "hard": 0.80},
    }
    sampler_audits = {
        name: simulate_group_mixture_sampling(
            dataset_groups=dataset_groups,
            group_counts=group_counts,
            weights=weights,
            num_samples=sample_count,
            seed=int(args.seed) + offset,
        )
        for offset, (name, weights) in enumerate(sampler_checks.items())
    }

    payload = {
        "dataset_root": str(dataset_root),
        "seed": int(args.seed),
        "sample_count": sample_count,
        "grouping": grouping_audit,
        "train_group_counts": {group: int(group_counts.get(group, 0)) for group in GROUP_ORDER},
        "sampler_checks": sampler_audits,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


def main() -> None:
    args = parse_args()
    if args.command == "compare":
        run_compare(args)
    elif args.command == "audit":
        run_audit(args)
    else:
        run_training(args)


if __name__ == "__main__":
    main()
