"""Supervised training entrypoint for noisy MNIST-like experiments."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib import patches
import torch.nn.functional as F
from maestro.datasets.cifar10 import CIFAR10_MEAN, CIFAR10_STD
from sklearn.metrics import accuracy_score, f1_score
from torch import nn, optim
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from torchvision.ops import box_iou
from tqdm import tqdm

from maestro.datasets import get_dataset
from maestro.datasets.noise import Difficulty
from maestro.models import get_model
from maestro.models.tiny_yolo import tiny_yolo_postprocess
from maestro.training.curriculum_dataloader import create_curriculum_dataloader
from maestro.training.curriculum_schedulers import SegmentMetrics, get_scheduler


def make_run_id(variant: str | None, seed: int | None) -> str:
    """Create a consistent run identifier for saving artifacts."""
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = variant if variant is not None else "run"
    if seed is not None:
        return f"{run_id}_seed{seed}_{suffix}"
    return f"{run_id}_{suffix}"


def set_seed(seed: int | None) -> None:
    """Set seeds for reproducibility."""
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_curriculum_kwargs(arg: Optional[str]) -> Dict:
    """Parse curriculum config from JSON string or file path."""
    if not arg:
        return {}
    path = Path(arg)
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    try:
        return json.loads(arg)
    except Exception:
        print(f"[curriculum] Could not parse curriculum config: {arg}. Using defaults.")
        return {}


def auto_adjust_batch_size(training_cfg: Dict) -> int:
    """Adjust batch size using env overrides and heuristics."""
    base = training_cfg.get("batch_size", 128)
    override = os.environ.get("BATCH_SIZE_OVERRIDE")
    if override:
        try:
            base = int(override)
            print(f"[batch-size] Using override batch size: {base}")
        except ValueError:
            print(f"[batch-size] Invalid BATCH_SIZE_OVERRIDE={override}, ignoring.")
    multiplier = float(os.environ.get("BATCH_SIZE_MULTIPLIER", "1.0"))
    base = max(1, int(base * multiplier))

    if torch.cuda.is_available() and os.environ.get("AUTO_MAX_BATCH", "1").lower() not in {"1", "true", "yes"}:
        try:
            dev = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(dev)
            if props.total_memory < 8 * 1024**3:
                adjusted = max(1, base // 2)
                if adjusted != base:
                    print(f"[batch-size] Auto-adjusting for small GPU memory: {base} -> {adjusted}")
                    base = adjusted
        except Exception:
            pass
    training_cfg["batch_size"] = base
    return base


def compute_ner_class_weights(
    dataset: torch.utils.data.Dataset,
    num_tags: int,
    o_tag_id: int | None = None,
    o_tag_weight_multiplier: float = 0.3,
    power: float = 0.5,
) -> torch.Tensor:
    counts = torch.zeros(num_tags, dtype=torch.float)
    for i in range(len(dataset)):
        tokens, labels = dataset[i][:2]
        for lab in labels:
            counts[int(lab.item())] += 1

    counts = counts.clamp(min=1.0)
    weights = counts.pow(-power)
    weights /= weights.mean()

    if o_tag_id is not None:
        weights[o_tag_id] *= o_tag_weight_multiplier

    return weights


def token_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    weight: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Focal loss for token classification with optional class weights."""
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    valid_mask = targets != ignore_index
    if not valid_mask.any():
        return logits.new_tensor(0.0)
    log_probs = log_probs[valid_mask]
    probs = probs[valid_mask]
    targets = targets[valid_mask].long()
    target_one_hot = F.one_hot(targets, num_classes=log_probs.size(-1)).float()
    pt = (probs * target_one_hot).sum(dim=-1)
    focal_factor = (1 - pt).pow(gamma)
    ce = -(log_probs * target_one_hot)
    if weight is not None:
        ce = ce * weight.to(logits.device)
    loss = (focal_factor.unsqueeze(-1) * ce).sum(dim=-1)
    return loss.mean()


def apply_confidence_threshold(
    logits: torch.Tensor,
    preds: torch.Tensor,
    mask: torch.Tensor | None,
    o_tag_id: int | None,
    threshold: float,
) -> torch.Tensor:
    """Force low-confidence predictions to 'O'."""
    if o_tag_id is None or threshold <= 0:
        return preds
    probs = torch.softmax(logits, dim=-1)
    pred_probs = probs.gather(-1, preds.unsqueeze(-1)).squeeze(-1)
    below = pred_probs < threshold
    if mask is not None:
        below = below & mask
    adjusted = preds.clone()
    adjusted[below] = o_tag_id
    return adjusted


def crf_label_smoothing_loss(
    emissions: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    smoothing: float,
) -> torch.Tensor:
    """Token-level smoothing loss to blend with CRF NLL."""
    smoothing = float(max(0.0, smoothing))
    if smoothing <= 0:
        return emissions.new_tensor(0.0)
    num_tags = emissions.size(-1)
    smoothed = torch.full(
        (*labels.shape, num_tags),
        fill_value=smoothing / num_tags,
        device=emissions.device,
    )
    smoothed.scatter_(
        -1,
        labels.unsqueeze(-1),
        (1 - smoothing) + smoothing / num_tags,
    )
    log_probs = F.log_softmax(emissions, dim=-1)
    token_loss = -(smoothed * log_probs).sum(dim=-1)
    token_loss = (token_loss * mask.float()).sum() / mask.float().sum().clamp(min=1.0)
    return token_loss


def save_history_plots(
    history: List[Dict],
    run_dir: Path,
    run_id: str,
) -> str | None:
    """
    Given a per-epoch history (list of dicts with 'epoch' and metric keys),
    create a single PNG with one subplot per metric (excluding 'epoch').

    Returns:
        The string path to the saved image, or None if history is empty
        or metrics are not plottable.
    """
    if not history:
        return None

    epochs = [h.get("epoch", i + 1) for i, h in enumerate(history)]

    all_keys = set()
    for h in history:
        all_keys.update(h.keys())
    metric_keys = sorted(k for k in all_keys if k != "epoch")

    metric_values: Dict[str, List[float]] = {}
    for key in metric_keys:
        vals = [h.get(key) for h in history]
        if any(v is not None for v in vals):
            metric_values[key] = vals

    if not metric_values:
        return None

    import math

    num_metrics = len(metric_values)
    n_cols = min(3, num_metrics)
    n_rows = math.ceil(num_metrics / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows))
    axes = np.array(axes).reshape(-1)

    for ax_idx, (metric_name, vals) in enumerate(metric_values.items()):
        ax = axes[ax_idx]
        y = [float(v) if v is not None else np.nan for v in vals]
        ax.plot(epochs, y, marker="o", linewidth=1.5)
        ax.set_title(metric_name, fontsize=10)
        ax.set_xlabel("epoch")
        ax.grid(True, linestyle="--", alpha=0.3)

    for ax in axes[len(metric_values) :]:
        ax.axis("off")

    fig.tight_layout()
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / f"{run_id}_history.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return str(out_path)


def _tune_batch_size_classification(
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    training_cfg: Dict,
    device: torch.device,
) -> int:
    """Increase batch size until OOM using a quick forward/backward probe."""
    if os.environ.get("AUTO_MAX_BATCH", "1").lower() not in {"1", "true", "yes"}:
        return training_cfg.get("batch_size", 128)

    base = training_cfg.get("batch_size", 128)
    max_factor = int(os.environ.get("AUTO_MAX_BATCH_MAX_FACTOR", "8"))
    candidate = base
    best = base
    criterion = nn.CrossEntropyLoss()
    while candidate <= max(base * max_factor, base):
        try:
            loader = DataLoader(dataset, batch_size=candidate, shuffle=False, num_workers=0)
            batch = next(iter(loader))
            images, labels = batch
            images = images.to(device)
            labels = labels.to(device)
            model.train()
            model.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            del loader, batch, images, labels, outputs, loss
            if device.type == "cuda":
                torch.cuda.empty_cache()
            best = candidate
            candidate *= 2
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                break
            raise
    if best != base:
        print(f"[batch-size] AUTO_MAX_BATCH enabled: {base} -> {best}")
    training_cfg["batch_size"] = best
    return best


def build_dataloaders(
    config: Dict, device: torch.device, variant: str, model: torch.nn.Module | None = None
) -> Tuple[DataLoader, DataLoader, torch.utils.data.Dataset]:
    train_dataset, val_dataset = get_dataset(config, variant=variant)
    training_cfg = config.get("training", {})
    batch_size = auto_adjust_batch_size(training_cfg)
    if model is not None:
        batch_size = _tune_batch_size_classification(model, train_dataset, training_cfg, device)
    num_workers = training_cfg.get("num_workers", 2)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    return train_loader, val_loader, train_dataset


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / max(total, 1)


def evaluate_by_difficulty(
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> Dict:
    """Compute per-difficulty accuracy on a noisy dataset."""
    original_flag = getattr(dataset, "return_difficulty", False)
    dataset.return_difficulty = True  # type: ignore[attr-defined]
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    stats = {Difficulty.EASY.value: {"correct": 0, "total": 0},
             Difficulty.MEDIUM.value: {"correct": 0, "total": 0},
             Difficulty.HARD.value: {"correct": 0, "total": 0}}
    model.eval()
    with torch.no_grad():
        for images, labels, diffs in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1)
            for diff, pred, target in zip(diffs, preds, labels):
                key = diff if isinstance(diff, str) else getattr(diff, "value", str(diff))
                if key not in stats:
                    continue
                stats[key]["correct"] += int(pred.item() == target.item())
                stats[key]["total"] += 1
    dataset.return_difficulty = original_flag  # type: ignore[attr-defined]
    per_diff = {}
    for k, v in stats.items():
        total = max(v["total"], 1)
        per_diff[k] = v["correct"] / total
    macro = sum(per_diff.values()) / len(per_diff)
    return {"per_difficulty": per_diff, "macro_accuracy": macro}


def _unnormalize_image(image: torch.Tensor, dataset_name: str | None) -> torch.Tensor:
    if dataset_name == "cifar10":
        mean = torch.tensor(CIFAR10_MEAN, device=image.device).view(-1, 1, 1)
        std = torch.tensor(CIFAR10_STD, device=image.device).view(-1, 1, 1)
        image = image * std + mean
    return image


def _tensor_to_display_image(image: torch.Tensor, dataset_name: str | None) -> np.ndarray:
    """Convert CHW tensor to numpy image suitable for plotting."""
    image = _unnormalize_image(image, dataset_name)
    image = image.detach().cpu().clamp(0, 1)
    if image.shape[0] == 1:
        return image.squeeze(0).numpy()
    return image.permute(1, 2, 0).numpy()


def save_classification_examples(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    run_dir: Path,
    run_id: str,
    dataset_name: str | None,
    class_names: List[str] | None = None,
    num_examples: int = 12,
) -> List[str]:
    """Save a small set of val predictions as JSON + image grid."""
    model.eval()
    examples = []
    grid_images: List[np.ndarray] = []
    preds_out: List[int] = []
    labels_out: List[int] = []
    correct_flags: List[bool] = []
    collected = 0
    with torch.no_grad():
        for images, labels in loader:
            images_device = images.to(device)
            labels_device = labels.to(device)
            logits = model(images_device)
            preds = torch.argmax(logits, dim=1)
            for img, pred, label in zip(images, preds.cpu(), labels_device.cpu()):
                pred_int = int(pred.item())
                label_int = int(label.item())
                examples.append(
                    {
                        "pred": pred_int,
                        "label": label_int,
                        "correct": bool(pred_int == label_int),
                    }
                )
                grid_images.append(_tensor_to_display_image(img, dataset_name))
                preds_out.append(pred_int)
                labels_out.append(label_int)
                correct_flags.append(bool(pred_int == label_int))
                collected += 1
                if collected >= num_examples:
                    break
            if collected >= num_examples:
                break
    run_dir.mkdir(parents=True, exist_ok=True)
    ex_path = run_dir / f"{run_id}_examples_classification.json"
    with ex_path.open("w", encoding="utf-8") as f:
        json.dump(examples, f, indent=2)
    example_paths = [str(ex_path)]

    if grid_images:
        cols = min(6, num_examples)
        rows = math.ceil(len(grid_images) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.2))
        axes = np.array(axes).reshape(-1)
        for ax_idx, ax in enumerate(axes):
            if ax_idx >= len(grid_images):
                ax.axis("off")
                continue
            img = grid_images[ax_idx]
            pred = preds_out[ax_idx]
            label = labels_out[ax_idx]
            correct = correct_flags[ax_idx]
            cmap = "gray" if img.ndim == 2 else None
            ax.imshow(img, cmap=cmap)
            ax.axis("off")
            label_name = str(label)
            pred_name = str(pred)
            if class_names and 0 <= label < len(class_names):
                label_name = class_names[label]
            if class_names and 0 <= pred < len(class_names):
                pred_name = class_names[pred]
            title_color = "green" if correct else "red"
            ax.set_title(f"pred: {pred_name}\ntrue: {label_name}", fontsize=8, color=title_color)

        fig.tight_layout()
        grid_path = run_dir / f"{run_id}_examples_grid.png"
        fig.savefig(grid_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        example_paths.append(str(grid_path))

    return example_paths


def train_variant_classification(
    config: Dict, variant: str, curriculum_name: Optional[str] = None, curriculum_kwargs: Optional[Dict] = None
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training_cfg = config.get("training", {})
    dataset_name = config.get("dataset", {}).get("name")
    model_name = config.get("model", {}).get("name")
    suffix = variant if not curriculum_name else f"{variant}_{curriculum_name}"
    results_root = Path("results") / ("curriculum" if curriculum_name else "")
    run_id = make_run_id(suffix, training_cfg.get("seed"))
    run_dir = results_root / str(dataset_name) / str(model_name) / suffix
    set_seed(training_cfg.get("seed"))

    model = get_model(config).to(device)
    train_loader, val_loader, train_dataset = build_dataloaders(config, device, variant, model=model)

    lr = training_cfg.get("learning_rate", 1e-3)
    weight_decay = training_cfg.get("weight_decay", 0.0)
    optimizer_name = training_cfg.get("optimizer", "adam").lower()
    if optimizer_name == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    elif optimizer_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    criterion = nn.CrossEntropyLoss()
    num_epochs = training_cfg.get("num_epochs", 5)
    base_batch_size = training_cfg.get("batch_size", 128)
    num_workers = training_cfg.get("num_workers", 2)
    pin_memory = device.type == "cuda"

    scheduler = None
    curriculum_history: List[Dict] = []
    difficulty_names = ["easy", "medium", "hard"]
    if curriculum_name and variant != "clean":
        if hasattr(train_dataset, "difficulties") and getattr(train_dataset, "difficulties"):
            seen: List[str] = []
            for diff in getattr(train_dataset, "difficulties"):
                name = diff if isinstance(diff, str) else getattr(diff, "value", str(diff))
                if name not in seen:
                    seen.append(name)
            if seen:
                difficulty_names = seen
        difficulty_scores_default = {"easy": 0.1, "medium": 0.5, "hard": 0.9}
        difficulty_scores = {
            name: difficulty_scores_default.get(name, float(idx + 1)) for idx, name in enumerate(difficulty_names)
        }
        scheduler = get_scheduler(
            name=curriculum_name,
            dataset_names=difficulty_names,
            difficulty_scores=difficulty_scores,
            total_segments=num_epochs,
            base_lr=training_cfg.get("learning_rate", 1e-3),
            **(curriculum_kwargs or {}),
        )
        print(f"Using curriculum: {curriculum_name}")

    best_val_acc = 0.0
    history: List[Dict] = []
    prev_segment_metrics: Optional[SegmentMetrics] = None
    last_difficulty_metrics: Optional[Dict] = None

    for epoch in range(1, num_epochs + 1):
        if scheduler is not None:
            weights, new_lr, usage = scheduler.step(prev_segment_metrics)
            weights_dict = {name: float(w) for name, w in zip(difficulty_names, weights)}
            for param_group in optimizer.param_groups:
                param_group["lr"] = new_lr
            curriculum_history.append(
                {"epoch": epoch, "weights": weights_dict, "lr": new_lr, "usage": usage}
            )
            train_loader_epoch = create_curriculum_dataloader(
                dataset=train_dataset,
                batch_size=base_batch_size,
                weights=weights_dict,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=pin_memory,
                seed=training_cfg.get("seed"),
            )
        else:
            train_loader_epoch = train_loader

        model.train()
        running_loss = 0.0
        for images, labels in tqdm(train_loader_epoch, desc=f"Epoch {epoch}/{num_epochs}"):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)

        train_loss = running_loss / max(len(train_loader_epoch.dataset), 1)
        val_acc = evaluate(model, val_loader, device)
        best_val_acc = max(best_val_acc, val_acc)

        difficulty_metrics_epoch = None
        if scheduler is not None and hasattr(train_dataset, "difficulties"):
            difficulty_metrics_epoch = evaluate_by_difficulty(
                model=model,
                dataset=train_dataset,
                device=device,
                batch_size=base_batch_size,
                num_workers=num_workers,
            )
            last_difficulty_metrics = difficulty_metrics_epoch
            per_scores = difficulty_metrics_epoch.get("per_difficulty") if difficulty_metrics_epoch else {}
            prev_segment_metrics = SegmentMetrics(
                per_dataset_score=per_scores or {},
                macro_score=val_acc,
                segment_idx=epoch - 1,
            )
        history.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc})
        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f} val_acc={val_acc:.4f} "
            f"best_val_acc={best_val_acc:.4f}"
        )

    final_val_acc = history[-1]["val_acc"] if history else 0.0

    difficulty_metrics = last_difficulty_metrics
    if difficulty_metrics is None and hasattr(train_dataset, "difficulties"):
        difficulty_metrics = evaluate_by_difficulty(
            model=model,
            dataset=train_dataset,
            device=device,
            batch_size=training_cfg.get("batch_size", 128),
            num_workers=training_cfg.get("num_workers", 2),
        )

    class_names = getattr(train_dataset, "classes", None)
    if class_names is None and hasattr(train_dataset, "base_dataset"):
        class_names = getattr(train_dataset.base_dataset, "classes", None)

    example_paths = save_classification_examples(
        model=model,
        loader=val_loader,
        device=device,
        run_dir=run_dir,
        run_id=run_id,
        dataset_name=dataset_name,
        class_names=class_names,
    )
    history_plot_path = save_history_plots(history, run_dir, run_id)
    if history_plot_path is not None:
        example_paths.append(history_plot_path)

    return {
        "dataset": dataset_name,
        "model": model_name,
        "variant": variant,
        "curriculum": curriculum_name,
        "final_val_accuracy": final_val_acc,
        "best_val_accuracy": best_val_acc,
        "difficulty_accuracies": difficulty_metrics.get("per_difficulty") if difficulty_metrics else None,
        "difficulty_macro_accuracy": difficulty_metrics.get("macro_accuracy") if difficulty_metrics else None,
        "history": history,
        "curriculum_history": curriculum_history if scheduler else None,
        "config": config,
        "metric_name": "accuracy",
        "final_metric": final_val_acc,
        "best_metric": best_val_acc,
        "run_id": run_id,
        "example_paths": example_paths,
    }


def atis_collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor]],
    pad_id: int,
    label_pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # batch: list of (tokens, labels), each [T]
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    max_len = int(lengths.max().item())

    padded_seqs = []
    padded_labels = []
    for s, l in zip(seqs, labels):
        pad_len = max_len - s.size(0)
        if pad_len > 0:
            s = torch.cat([s, torch.full((pad_len,), pad_id, dtype=torch.long)])
            l = torch.cat([l, torch.full((pad_len,), label_pad_id, dtype=torch.long)])
        padded_seqs.append(s)
        padded_labels.append(l)

    return (
        torch.stack(padded_seqs, dim=0),   # [B, T]
        torch.stack(padded_labels, dim=0), # [B, T]
        lengths,                           # [B]
    )


def evaluate_ner_metrics(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    label_pad_id: int,
    o_tag_id: int | None,
    confidence_threshold: float = 0.0,
) -> Dict[str, float]:
    model.eval()
    y_true_parts: List[torch.Tensor] = []
    y_pred_parts: List[torch.Tensor] = []
    token_true_parts: List[torch.Tensor] = []
    token_pred_parts: List[torch.Tensor] = []

    with torch.no_grad():
        for input_ids, labels, lengths in loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            lengths = lengths.to(device)

            logits = model(input_ids, lengths=lengths)  # [B, T, C]
            if hasattr(model, "use_crf") and getattr(model, "use_crf") and getattr(model, "crf", None) is not None:
                mask = labels != label_pad_id
                preds = model.decode(logits, mask=mask)  # [B, T]
            else:
                preds = logits.argmax(dim=-1)  # [B, T]

            mask = labels != label_pad_id
            if confidence_threshold > 0:
                preds = apply_confidence_threshold(logits, preds, mask, o_tag_id, confidence_threshold)
            labels_masked = labels[mask]
            preds_masked = preds[mask]

            if labels_masked.numel() == 0:
                continue

            token_true_parts.append(labels_masked.detach().cpu())
            token_pred_parts.append(preds_masked.detach().cpu())

            labels_flat = labels_masked
            preds_flat = preds_masked

            if o_tag_id is not None:
                keep = labels_flat != o_tag_id
                labels_flat = labels_flat[keep]
                preds_flat = preds_flat[keep]

            if labels_flat.numel() == 0:
                continue

            y_true_parts.append(labels_flat.detach().cpu())
            y_pred_parts.append(preds_flat.detach().cpu())

    if not token_true_parts:
        return {"macro_f1": 0.0, "micro_f1": 0.0, "token_acc": 0.0}

    if not y_true_parts:
        return {"macro_f1": 0.0, "micro_f1": 0.0, "token_acc": 0.0}

    token_true = torch.cat(token_true_parts).numpy()
    token_pred = torch.cat(token_pred_parts).numpy()
    token_acc = float(accuracy_score(token_true, token_pred))

    y_true = torch.cat(y_true_parts).numpy()
    y_pred = torch.cat(y_pred_parts).numpy()

    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    micro_f1 = float(f1_score(y_true, y_pred, average="micro"))

    return {"macro_f1": macro_f1, "micro_f1": micro_f1, "token_acc": token_acc}


def train_variant_ner(
    config: Dict, variant: str, curriculum_name: Optional[str] = None, curriculum_kwargs: Optional[Dict] = None
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training_cfg = config.get("training", {})
    dataset_name = config.get("dataset", {}).get("name")
    model_name = config.get("model", {}).get("name")
    suffix = variant if not curriculum_name else f"{variant}_{curriculum_name}"
    results_root = Path("results") / ("curriculum" if curriculum_name else "")
    run_id = make_run_id(suffix, training_cfg.get("seed"))
    run_dir = results_root / str(dataset_name) / str(model_name) / suffix
    set_seed(training_cfg.get("seed"))

    ner_conf_threshold = float(training_cfg.get("ner_confidence_threshold", 0.0))
    o_tag_weight_multiplier = float(training_cfg.get("o_tag_weight_multiplier", 0.3))
    label_smoothing = float(training_cfg.get("label_smoothing", 0.0))
    label_smoothing = max(0.0, min(label_smoothing, 0.99))
    use_focal_loss = bool(training_cfg.get("use_focal_loss", False))
    focal_gamma = float(training_cfg.get("focal_gamma", 2.0))

    # 1) build dataset first
    train_dataset, val_dataset = get_dataset(config, variant=variant)

    ds_cfg = config.setdefault("dataset", {})
    ds_cfg["vocab_size"] = getattr(train_dataset, "vocab_size")
    ds_cfg["num_tags"] = getattr(train_dataset, "num_tags")

    pad_id = ds_cfg.get("padding_idx", 0)
    label_pad_id = ds_cfg.get("label_pad_id", -100)

    # 2) build model now that vocab_size/num_tags are known
    model = get_model(config).to(device)
    use_crf = getattr(model, "use_crf", False) and getattr(model, "crf", None) is not None

    batch_size = auto_adjust_batch_size(training_cfg)
    num_workers = training_cfg.get("num_workers", 0)

    base_batch_size = batch_size
    train_loader = DataLoader(
        train_dataset,
        batch_size=base_batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=lambda b: atis_collate_fn(b, pad_id, label_pad_id),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=lambda b: atis_collate_fn(b, pad_id, label_pad_id),
    )

    lr = training_cfg.get("learning_rate", 1e-3)
    weight_decay = training_cfg.get("weight_decay", 0.0)
    optimizer_name = training_cfg.get("optimizer", "adam").lower()
    if optimizer_name == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    elif optimizer_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    max_grad_norm = 5.0

    # locate O-tag id if available
    o_tag_id = None
    label_to_id = getattr(train_dataset, "label_to_id", None)
    if isinstance(label_to_id, dict):
        o_tag_id = label_to_id.get("O")

    num_tags = ds_cfg["num_tags"]
    class_weights = compute_ner_class_weights(
        train_dataset,
        num_tags,
        o_tag_id,
        o_tag_weight_multiplier=o_tag_weight_multiplier,
    ).to(device)

    criterion = None
    if not use_crf:
        criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=label_pad_id,
        )
    num_epochs = training_cfg.get("num_epochs", 20)
    scheduler = None
    curriculum_history: List[Dict] = []
    difficulty_names = ["easy", "medium", "hard"]
    if curriculum_name and variant != "clean":
        if hasattr(train_dataset, "difficulties") and getattr(train_dataset, "difficulties"):
            seen: List[str] = []
            for diff in getattr(train_dataset, "difficulties"):
                name = diff if isinstance(diff, str) else getattr(diff, "value", str(diff))
                if name not in seen:
                    seen.append(name)
            if seen:
                difficulty_names = seen
        difficulty_scores_default = {"easy": 0.1, "medium": 0.5, "hard": 0.9}
        difficulty_scores = {
            name: difficulty_scores_default.get(name, float(idx + 1)) for idx, name in enumerate(difficulty_names)
        }
        scheduler = get_scheduler(
            name=curriculum_name,
            dataset_names=difficulty_names,
            difficulty_scores=difficulty_scores,
            total_segments=num_epochs,
            base_lr=lr,
            **(curriculum_kwargs or {}),
        )
        print(f"Using curriculum: {curriculum_name}")

    best_micro_f1 = 0.0
    history: List[Dict] = []
    prev_segment_metrics: Optional[SegmentMetrics] = None
    last_difficulty_metrics: Optional[Dict] = None

    for epoch in range(1, num_epochs + 1):
        if scheduler is not None:
            weights, new_lr, usage = scheduler.step(prev_segment_metrics)
            weights_dict = {name: float(w) for name, w in zip(difficulty_names, weights)}
            for param_group in optimizer.param_groups:
                param_group["lr"] = new_lr
            curriculum_history.append(
                {"epoch": epoch, "weights": weights_dict, "lr": new_lr, "usage": usage}
            )
            train_loader_epoch = create_curriculum_dataloader(
                dataset=train_dataset,
                batch_size=base_batch_size,
                weights=weights_dict,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=False,
                seed=training_cfg.get("seed"),
                collate_fn=lambda b: atis_collate_fn(b, pad_id, label_pad_id),
            )
        else:
            train_loader_epoch = train_loader

        model.train()
        running_loss = 0.0
        total_tokens = 0

        for input_ids, labels, lengths in tqdm(train_loader_epoch, desc=f"Epoch {epoch}/{num_epochs}"):
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            lengths = lengths.to(device)

            optimizer.zero_grad()
            emissions = model(input_ids, lengths=lengths)  # [B, T, C]

            mask = labels != label_pad_id
            if use_crf:
                labels_for_crf = labels.clone()
                labels_for_crf = labels_for_crf.masked_fill(~mask, 0)
                log_likelihood = model.crf(emissions, labels_for_crf, mask=mask, reduction="token_mean")
                crf_loss = -log_likelihood
                if label_smoothing > 0:
                    smoothing_loss = crf_label_smoothing_loss(emissions, labels_for_crf, mask, label_smoothing)
                    loss = (1 - label_smoothing) * crf_loss + label_smoothing * smoothing_loss
                else:
                    loss = crf_loss
                num_effective = mask.sum().item()
            else:
                if use_focal_loss:
                    loss = token_focal_loss(
                        emissions,
                        labels,
                        gamma=focal_gamma,
                        weight=class_weights,
                        ignore_index=label_pad_id,
                    )
                else:
                    B, T, C = emissions.shape
                    loss = criterion(
                        emissions.view(B * T, C),
                        labels.view(B * T),
                    )
                num_effective = mask.sum().item()

            loss.backward()
            clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            running_loss += loss.item() * num_effective
            total_tokens += num_effective

        train_loss = running_loss / max(total_tokens, 1)
        metrics = evaluate_ner_metrics(
            model,
            val_loader,
            device,
            label_pad_id,
            o_tag_id,
            confidence_threshold=ner_conf_threshold,
        )
        val_macro_f1 = metrics["macro_f1"]
        val_micro_f1 = metrics["micro_f1"]
        val_token_acc = metrics["token_acc"]

        best_micro_f1 = max(best_micro_f1, val_micro_f1)

        if scheduler is not None:
            per_scores = {}
            prev_segment_metrics = SegmentMetrics(
                per_dataset_score=per_scores,
                macro_score=val_micro_f1,
                segment_idx=epoch - 1,
            )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_macro_f1": val_macro_f1,
                "val_micro_f1": val_micro_f1,
                "val_token_acc": val_token_acc,
            }
        )
        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f} val_micro_f1={val_micro_f1:.4f} "
            f"val_macro_f1={val_macro_f1:.4f} best_val_micro_f1={best_micro_f1:.4f}"
        )

    final_micro_f1 = history[-1]["val_micro_f1"] if history else 0.0
    final_macro_f1 = history[-1]["val_macro_f1"] if history else 0.0
    final_token_acc = history[-1]["val_token_acc"] if history else 0.0

    history_plot_path = save_history_plots(history, run_dir, run_id)
    example_paths: List[str] = []
    if history_plot_path is not None:
        example_paths.append(history_plot_path)

    result = {
        "dataset": dataset_name,
        "model": model_name,
        "variant": variant,
        "curriculum": curriculum_name,

        # We still keep these fields for backward compatibility, but the
        # canonical NER metric will be span_f1.
        "final_val_accuracy": final_micro_f1,   # micro F1 reused here
        "best_val_accuracy": best_micro_f1,

        "difficulty_accuracies": None,
        "difficulty_macro_accuracy": None,
        "history": history,
        "curriculum_history": curriculum_history if scheduler else None,
        "config": config,

        # Use span_f1 as the metric name for NER everywhere.
        "metric_name": "span_f1",

        # For this script we treat micro F1 as "span_f1" summary.
        "final_span_f1": final_micro_f1,
        "best_span_f1": best_micro_f1,

        # And expose the same value via the generic fields used by the collector.
        "final_metric": final_micro_f1,
        "best_metric": best_micro_f1,

        "final_val_token_acc": final_token_acc,
        "final_val_macro_f1": final_macro_f1,
        "run_id": run_id,
        "example_paths": example_paths,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    return result


def detection_collate_fn(batch):
    if batch and len(batch[0]) == 3:
        images, targets, diffs = zip(*batch)
        images = torch.stack(images, dim=0)
        return images, list(targets), list(diffs)
    images, targets = zip(*batch)
    images = torch.stack(images, dim=0)
    return images, list(targets)


def xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return torch.stack([x1, y1, x2, y2], dim=-1)


def bbox_iou(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    pred = xywh_to_xyxy(pred_boxes)
    target = xywh_to_xyxy(target_boxes)

    x1 = torch.max(pred[..., 0], target[..., 0])
    y1 = torch.max(pred[..., 1], target[..., 1])
    x2 = torch.min(pred[..., 2], target[..., 2])
    y2 = torch.min(pred[..., 3], target[..., 3])

    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    pred_area = (pred[..., 2] - pred[..., 0]).clamp(min=0) * (pred[..., 3] - pred[..., 1]).clamp(min=0)
    target_area = (target[..., 2] - target[..., 0]).clamp(min=0) * (target[..., 3] - target[..., 1]).clamp(min=0)
    union = pred_area + target_area - inter + 1e-6
    return inter / union


def build_detection_targets(
    targets: List[Dict[str, torch.Tensor]],
    grid_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = len(targets)
    obj_target = torch.zeros((batch_size, grid_size, grid_size), device=device)
    box_target = torch.zeros((batch_size, grid_size, grid_size, 4), device=device)
    cls_target = torch.full((batch_size, grid_size, grid_size), -1, device=device, dtype=torch.long)

    for b_idx, tgt in enumerate(targets):
        boxes = tgt["boxes"]
        labels = tgt["labels"]
        for box, label in zip(boxes, labels):
            cx = float((box[0] + box[2]) / 2)
            cy = float((box[1] + box[3]) / 2)
            w = float(box[2] - box[0])
            h = float(box[3] - box[1])
            gx = min(int(cx * grid_size), grid_size - 1)
            gy = min(int(cy * grid_size), grid_size - 1)
            if obj_target[b_idx, gy, gx] == 1:
                continue
            obj_target[b_idx, gy, gx] = 1
            box_target[b_idx, gy, gx] = torch.tensor([cx, cy, w, h], device=device)
            cls_target[b_idx, gy, gx] = int(label.item())

    return obj_target, box_target, cls_target


def detection_loss(
    preds: torch.Tensor,
    targets: List[Dict[str, torch.Tensor]],
    num_classes: int,
    device: torch.device,
    weights: Dict[str, float],
) -> Tuple[torch.Tensor, Dict[str, float]]:
    expected_channels = 5 + num_classes
    if preds.shape[-1] != expected_channels:
        raise ValueError(f"Expected {expected_channels} prediction channels, got {preds.shape[-1]}")
    _batch, S, S2, _ = preds.shape
    if S != S2:
        raise ValueError(f"Prediction grid must be square, got {S}x{S2}")
    grid_size = S
    obj_target, box_target, cls_target = build_detection_targets(targets, grid_size, device)

    # ---- YOLO-style coordinate parameterization ----
    tx_ty = torch.sigmoid(preds[..., 0:2])  # offsets within each cell
    tw_th = torch.sigmoid(preds[..., 2:4])  # normalized widths/heights

    gy, gx = torch.meshgrid(
        torch.arange(grid_size, device=device),
        torch.arange(grid_size, device=device),
        indexing="ij",
    )
    gx = gx.unsqueeze(0)  # (1, S, S)
    gy = gy.unsqueeze(0)  # (1, S, S)

    cx = (tx_ty[..., 0] + gx) / grid_size
    cy = (tx_ty[..., 1] + gy) / grid_size
    w = tw_th[..., 0]
    h = tw_th[..., 1]
    pred_box = torch.stack([cx, cy, w, h], dim=-1)  # (B, S, S, 4)
    pred_obj = preds[..., 4]
    pred_cls = preds[..., 5:]

    bce = nn.BCEWithLogitsLoss(reduction="none")
    mse = nn.MSELoss()
    ce = nn.CrossEntropyLoss()

    obj_loss_all = bce(pred_obj, obj_target)
    obj_pos = obj_loss_all[obj_target == 1]
    obj_neg = obj_loss_all[obj_target == 0]
    obj_loss = torch.tensor(0.0, device=device)
    if obj_pos.numel() > 0:
        obj_loss = obj_loss + weights["obj"] * obj_pos.mean()
    if obj_neg.numel() > 0:
        obj_loss = obj_loss + weights["noobj"] * obj_neg.mean()

    obj_mask = obj_target == 1
    box_loss = torch.tensor(0.0, device=device)
    cls_loss = torch.tensor(0.0, device=device)
    num_obj = int(obj_mask.sum().item())
    if obj_mask.any():
        box_loss = weights["coord"] * mse(pred_box[obj_mask], box_target[obj_mask])
        cls_loss = weights["cls"] * ce(pred_cls[obj_mask], cls_target[obj_mask])

    total_loss = box_loss + obj_loss + cls_loss

    cls_acc = 0.0
    mean_iou = 0.0
    map50 = 0.0
    if obj_mask.any():
        with torch.no_grad():
            pred_labels = pred_cls[obj_mask].argmax(dim=-1)
            cls_acc = float((pred_labels == cls_target[obj_mask]).float().mean().item())
            ious = bbox_iou(pred_box[obj_mask], box_target[obj_mask])
            mean_iou = float(ious.mean().item())
            map50 = float((ious > 0.5).float().mean().item())

    per_image: List[Dict[str, float]] = []
    batch_size = preds.shape[0]
    for b_idx in range(batch_size):
        mask_b = obj_target[b_idx] == 1
        num_obj_b = int(mask_b.sum().item())
        img_metrics = {"num_obj": num_obj_b, "cls_acc": 0.0, "mean_iou": 0.0, "map50": 0.0}
        if num_obj_b > 0:
            pred_labels_b = pred_cls[b_idx][mask_b].argmax(dim=-1)
            img_metrics["cls_acc"] = float((pred_labels_b == cls_target[b_idx][mask_b]).float().mean().item())
            ious_b = bbox_iou(pred_box[b_idx][mask_b], box_target[b_idx][mask_b])
            img_metrics["mean_iou"] = float(ious_b.mean().item())
            img_metrics["map50"] = float((ious_b > 0.5).float().mean().item())
        per_image.append(img_metrics)

    metrics = {
        "cls_acc": cls_acc,
        "mean_iou": mean_iou,
        "map50": map50,
        "num_obj": num_obj,
        "coord_loss": float(box_loss.detach().item()),
        "obj_loss": float(obj_loss.detach().item()),
        "cls_loss": float(cls_loss.detach().item()),
        "per_image": per_image,
    }
    return total_loss, metrics


def detection_batch_accuracy(
    detections: List[Dict[str, torch.Tensor]],
    targets: List[Dict[str, torch.Tensor]],
    match_iou_thresh: float = 0.5,
) -> Tuple[float, int, int, List[Dict[str, int]]]:
    matched_total = 0
    total_gt = 0
    per_image: List[Dict[str, int]] = []
    for det, tgt in zip(detections, targets):
        gt_boxes = tgt.get("boxes")
        gt_labels = tgt.get("labels")
        det_boxes = det.get("boxes")
        det_labels = det.get("labels")
        if gt_boxes is None or gt_labels is None or det_boxes is None or det_labels is None:
            continue
        gt_count = int(gt_boxes.size(0))
        matched = 0

        if gt_count > 0 and det_boxes.numel() > 0:
            ious = box_iou(gt_boxes, det_boxes)
            used_dets = torch.zeros(det_labels.shape[0], dtype=torch.bool, device=det_labels.device)
            for gt_idx in range(gt_count):
                cls_mask = det_labels == gt_labels[gt_idx]
                available_mask = cls_mask & ~used_dets
                if not available_mask.any():
                    continue
                ious_cls = ious[gt_idx][available_mask]
                if not ious_cls.numel():
                    continue
                best_iou, best_rel_idx = ious_cls.max(dim=0)
                if float(best_iou.item()) >= match_iou_thresh:
                    matched += 1
                    det_indices = available_mask.nonzero(as_tuple=False).squeeze(1)
                    used_dets[det_indices[best_rel_idx]] = True

        matched_total += matched
        total_gt += gt_count
        per_image.append({"matched": matched, "total": gt_count})

    acc = matched_total / max(total_gt, 1)
    return acc, matched_total, total_gt, per_image


def evaluate_detection_by_difficulty(
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    conf_thresh: float,
    nms_iou_thresh: float,
    match_iou_thresh: float,
):
    if not getattr(dataset, "difficulties", None):
        return None
    original_flag = getattr(dataset, "return_difficulty", False)
    dataset.return_difficulty = True  # type: ignore[attr-defined]
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=detection_collate_fn,
    )
    stats: Dict[str, Dict[str, int]] = {}
    model.eval()
    with torch.no_grad():
        for images, targets, diffs in loader:
            images = images.to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            preds = model(images)
            dets = tiny_yolo_postprocess(preds, conf_thresh=conf_thresh, iou_thresh=nms_iou_thresh)
            _, _matched, _total, per_image = detection_batch_accuracy(
                dets, targets, match_iou_thresh=match_iou_thresh
            )
            for diff_label, img_stats in zip(diffs, per_image):
                key = diff_label if isinstance(diff_label, str) else getattr(diff_label, "value", str(diff_label))
                stats.setdefault(key, {"matched": 0, "total": 0})
                stats[key]["matched"] += img_stats.get("matched", 0)
                stats[key]["total"] += img_stats.get("total", 0)
    dataset.return_difficulty = original_flag  # type: ignore[attr-defined]
    per_diff = {k: (v["matched"] / max(v["total"], 1)) for k, v in stats.items()}
    macro = sum(per_diff.values()) / len(per_diff) if per_diff else None
    return {"per_difficulty": per_diff, "macro_accuracy": macro}


CLASS_COLORS = {
    0: "#1f77b4",
    1: "#2ca02c",
    2: "#d62728",
}


def _tensor_to_np_detection(image: torch.Tensor) -> np.ndarray:
    arr = image.detach().cpu().clamp(0, 1)
    if arr.shape[0] == 1:
        return arr.squeeze(0).numpy()
    return arr.permute(1, 2, 0).numpy()


def _plot_boxes(ax, image_np: np.ndarray, boxes: List[torch.Tensor], labels: List[int]) -> None:
    height, width = image_np.shape[0], image_np.shape[1]
    for box, label in zip(boxes, labels):
        if box is None:
            continue
        box_np = torch.as_tensor(box).detach().cpu().numpy()
        if box_np.ndim == 1:
            x1, y1, x2, y2 = box_np
        else:
            x1, y1, x2, y2 = box_np.tolist()
        rect = patches.Rectangle(
            (x1 * width, y1 * height),
            (x2 - x1) * width,
            (y2 - y1) * height,
            linewidth=2,
            edgecolor=CLASS_COLORS.get(int(label), "#ff7f0e"),
            facecolor="none",
        )
        ax.add_patch(rect)


def save_detection_examples(
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    device: torch.device,
    run_dir: Path,
    run_id: str,
    num_examples: int = 5,
    score_thresh: float = 0.3,
    nms_iou_thresh: float = 0.5,
) -> List[str]:
    model.eval()
    example_dir = run_dir / "examples"
    example_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    for idx in range(min(num_examples, len(dataset))):
        image, target = dataset[idx]
        img_np = _tensor_to_np_detection(image)

        with torch.no_grad():
            preds = model(image.unsqueeze(0).to(device))
        dets = tiny_yolo_postprocess(preds, conf_thresh=score_thresh, iou_thresh=nms_iou_thresh)
        det = dets[0] if dets else {"boxes": torch.empty((0, 4)), "labels": torch.empty((0,))}

        gt_boxes = target.get("boxes") if isinstance(target, dict) else None
        gt_labels = target.get("labels") if isinstance(target, dict) else None

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax in axes:
            ax.axis("off")

        axes[0].imshow(img_np)
        axes[0].set_title("input", fontsize=10)

        axes[1].imshow(img_np)
        if gt_boxes is not None and gt_labels is not None:
            _plot_boxes(
                axes[1],
                img_np,
                boxes=[box for box in gt_boxes],
                labels=[int(lbl.item()) for lbl in gt_labels],
            )
        axes[1].set_title("ground truth", fontsize=10)

        axes[2].imshow(img_np)
        pred_boxes = [b for b in det.get("boxes", [])]
        pred_labels = [int(lbl.item()) for lbl in det.get("labels", [])]
        if pred_boxes:
            _plot_boxes(axes[2], img_np, pred_boxes, pred_labels)
        axes[2].set_title("predictions", fontsize=10)

        fig.tight_layout()

        out_path = example_dir / f"{run_id}_det_{idx}.png"
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(out_path))

    return saved


def run_detection_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer | None,
    device: torch.device,
    num_classes: int,
    weights: Dict[str, float],
    compute_detection_acc: bool = False,
    conf_thresh: float = 0.5,
    nms_iou_thresh: float = 0.5,
    match_iou_thresh: float = 0.5,
) -> Dict[str, float]:
    train_mode = optimizer is not None
    model.train(train_mode)
    total_loss = 0.0
    total_samples = 0
    total_cls = 0.0
    total_iou = 0.0
    total_obj = 0
    total_map50 = 0.0
    total_coord_loss = 0.0
    total_obj_loss = 0.0
    total_cls_loss = 0.0
    det_matched = 0
    det_total = 0

    for batch in tqdm(loader, desc="train" if train_mode else "val"):
        if len(batch) == 3:
            images, targets, _diffs = batch
        else:
            images, targets = batch
        images = images.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        preds = model(images)
        loss, metrics = detection_loss(preds, targets, num_classes, device, weights)

        if train_mode:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        batch_size = images.size(0)
        total_samples += batch_size
        total_loss += loss.item() * batch_size
        total_cls += metrics["cls_acc"] * metrics["num_obj"]
        total_iou += metrics["mean_iou"] * metrics["num_obj"]
        total_map50 += metrics["map50"] * metrics["num_obj"]
        total_obj += metrics["num_obj"]
        total_coord_loss += metrics.get("coord_loss", 0.0) * batch_size
        total_obj_loss += metrics.get("obj_loss", 0.0) * batch_size
        total_cls_loss += metrics.get("cls_loss", 0.0) * batch_size

        if compute_detection_acc:
            dets = tiny_yolo_postprocess(preds.detach(), conf_thresh=conf_thresh, iou_thresh=nms_iou_thresh)
            _, matched, total_gt, _ = detection_batch_accuracy(
                dets, targets, match_iou_thresh=match_iou_thresh
            )
            det_matched += matched
            det_total += total_gt

    avg_loss = total_loss / max(total_samples, 1)
    cls_acc = total_cls / max(total_obj, 1)
    mean_iou = total_iou / max(total_obj, 1)

    map50 = total_map50 / max(total_obj, 1)
    coord_loss = total_coord_loss / max(total_samples, 1)
    obj_loss_avg = total_obj_loss / max(total_samples, 1)
    cls_loss_avg = total_cls_loss / max(total_samples, 1)
    det_acc = det_matched / max(det_total, 1) if compute_detection_acc else None

    return {
        "loss": avg_loss,
        "cls_acc": cls_acc,
        "mean_iou": mean_iou,
        "map50": map50,
        "num_obj": total_obj,
        "coord_loss": coord_loss,
        "obj_loss": obj_loss_avg,
        "cls_loss": cls_loss_avg,
        "det_acc": det_acc,
    }


def train_variant_detection(
    config: Dict, variant: str, curriculum_name: Optional[str] = None, curriculum_kwargs: Optional[Dict] = None
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training_cfg = config.get("training", {})
    dataset_cfg = config.get("dataset", {})
    dataset_name_cfg = dataset_cfg.get("name", "shapes")
    model_name = config.get("model", {}).get("name", "tiny_yolo")
    suffix = variant if not curriculum_name else f"{variant}_{curriculum_name}"
    results_root = Path("results") / ("curriculum" if curriculum_name else "")
    run_id = make_run_id(suffix, training_cfg.get("seed"))
    run_dir = results_root / str(dataset_name_cfg) / str(model_name) / suffix
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(training_cfg.get("seed"))

    model = get_model(config).to(device)

    loss_weights = {
        "coord": training_cfg.get("lambda_coord", 5.0),
        "obj": training_cfg.get("lambda_obj", 1.0),
        "noobj": training_cfg.get("lambda_noobj", 0.5),
        "cls": training_cfg.get("lambda_cls", 1.0),
    }

    num_epochs = training_cfg.get("num_epochs", 10)
    num_classes = dataset_cfg.get("num_classes", 3)

    train_dataset, val_dataset = get_dataset(config, variant=variant)
    dataset_name = getattr(train_dataset, "dataset_name", dataset_name_cfg)

    batch_size = auto_adjust_batch_size(training_cfg)
    num_workers = training_cfg.get("num_workers", 2)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=detection_collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=detection_collate_fn,
    )

    lr = training_cfg.get("learning_rate", 1e-3)
    weight_decay = training_cfg.get("weight_decay", 0.0)
    optimizer_name = training_cfg.get("optimizer", "adam").lower()
    if optimizer_name == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    elif optimizer_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    conf_thresh = training_cfg.get("conf_thresh", 0.5)
    nms_iou_thresh = training_cfg.get("nms_iou_thresh", 0.5)
    match_iou_thresh = training_cfg.get("match_iou_thresh", 0.5)

    scheduler = None
    curriculum_history: List[Dict] = []
    difficulty_names = ["easy", "medium", "hard"]
    if curriculum_name and variant != "clean":
        if hasattr(train_dataset, "difficulties") and getattr(train_dataset, "difficulties"):
            seen: List[str] = []
            for diff in getattr(train_dataset, "difficulties"):
                name = diff if isinstance(diff, str) else getattr(diff, "value", str(diff))
                if name not in seen:
                    seen.append(name)
            if seen:
                difficulty_names = seen
        difficulty_scores_default = {"easy": 0.1, "medium": 0.5, "hard": 0.9}
        difficulty_scores = {
            name: difficulty_scores_default.get(name, float(idx + 1)) for idx, name in enumerate(difficulty_names)
        }
        scheduler = get_scheduler(
            name=curriculum_name,
            dataset_names=difficulty_names,
            difficulty_scores=difficulty_scores,
            total_segments=num_epochs,
            base_lr=lr,
            **(curriculum_kwargs or {}),
        )
        print(f"Using curriculum: {curriculum_name}")

    history = []
    best_det_acc = 0.0
    best_map50 = 0.0
    prev_segment_metrics: Optional[SegmentMetrics] = None
    last_difficulty_metrics: Optional[Dict] = None

    for epoch in range(1, num_epochs + 1):
        print(f"\n=== Epoch {epoch}/{num_epochs} (variant={variant}) ===")
        if scheduler is not None:
            weights, new_lr, usage = scheduler.step(prev_segment_metrics)
            weights_dict = {name: float(w) for name, w in zip(difficulty_names, weights)}
            for param_group in optimizer.param_groups:
                param_group["lr"] = new_lr
            curriculum_history.append(
                {"epoch": epoch, "weights": weights_dict, "lr": new_lr, "usage": usage}
            )
            train_loader_epoch = create_curriculum_dataloader(
                dataset=train_dataset,
                batch_size=batch_size,
                weights=weights_dict,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=device.type == "cuda",
                seed=training_cfg.get("seed"),
                collate_fn=detection_collate_fn,
            )
        else:
            train_loader_epoch = train_loader

        train_stats = run_detection_epoch(
            model,
            train_loader_epoch,
            optimizer,
            device=device,
            num_classes=num_classes,
            weights=loss_weights,
            compute_detection_acc=False,
            conf_thresh=conf_thresh,
            nms_iou_thresh=nms_iou_thresh,
            match_iou_thresh=match_iou_thresh,
        )
        val_stats = run_detection_epoch(
            model,
            val_loader,
            optimizer=None,
            device=device,
            num_classes=num_classes,
            weights=loss_weights,
            compute_detection_acc=True,
            conf_thresh=conf_thresh,
            nms_iou_thresh=nms_iou_thresh,
            match_iou_thresh=match_iou_thresh,
        )
        val_map50 = val_stats.get("map50", 0.0)
        val_det_acc = val_stats.get("det_acc") or 0.0
        best_map50 = max(best_map50, val_map50)
        best_det_acc = max(best_det_acc, val_det_acc)

        difficulty_metrics_epoch = None
        if scheduler is not None and getattr(train_dataset, "difficulties", None):
            difficulty_metrics_epoch = evaluate_detection_by_difficulty(
                model=model,
                dataset=train_dataset,
                device=device,
                batch_size=batch_size,
                num_workers=num_workers,
                conf_thresh=conf_thresh,
                nms_iou_thresh=nms_iou_thresh,
                match_iou_thresh=match_iou_thresh,
            )
            last_difficulty_metrics = difficulty_metrics_epoch
            per_scores = difficulty_metrics_epoch.get("per_difficulty") if difficulty_metrics_epoch else {}
            prev_segment_metrics = SegmentMetrics(
                per_dataset_score=per_scores or {},
                macro_score=val_map50,
                segment_idx=epoch - 1,
            )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_stats["loss"],
                "train_coord_loss": train_stats.get("coord_loss"),
                "train_obj_loss": train_stats.get("obj_loss"),
                "train_cls_loss": train_stats.get("cls_loss"),
                "val_loss": val_stats["loss"],
                "val_coord_loss": val_stats.get("coord_loss"),
                "val_obj_loss": val_stats.get("obj_loss"),
                "val_cls_loss": val_stats.get("cls_loss"),
                "val_cls_acc": val_stats["cls_acc"],
                "val_mean_iou": val_stats["mean_iou"],
                "val_map50": val_map50,
                "val_det_acc": val_det_acc,
            }
        )
        print(
            f"train_loss={train_stats['loss']:.4f} "
            f"(coord={train_stats['coord_loss']:.4f}, obj={train_stats['obj_loss']:.4f}, cls={train_stats['cls_loss']:.4f}) "
            f"val_loss={val_stats['loss']:.4f} "
            f"(coord={val_stats['coord_loss']:.4f}, obj={val_stats['obj_loss']:.4f}, cls={val_stats['cls_loss']:.4f}) "
            f"val_cls_acc={val_stats['cls_acc']:.4f} "
            f"val_mean_iou={val_stats['mean_iou']:.4f} "
            f"val_map50={val_map50:.4f} "
            f"val_det_acc={val_det_acc:.4f}"
        )

    example_paths = save_detection_examples(
        model=model,
        dataset=val_dataset,
        device=device,
        run_dir=run_dir,
        run_id=run_id,
        score_thresh=training_cfg.get("vis_score_thresh", conf_thresh),
        nms_iou_thresh=training_cfg.get("vis_nms_iou_thresh", nms_iou_thresh),
    )
    history_plot_path = save_history_plots(history, run_dir, run_id)
    if history_plot_path is not None:
        example_paths.append(history_plot_path)

    final_map50 = history[-1].get("val_map50") if history else 0.0
    final_det_acc = history[-1].get("val_det_acc") if history else 0.0
    difficulty_metrics = last_difficulty_metrics
    eval_dataset = train_dataset
    if getattr(val_dataset, "difficulties", None):
        eval_dataset = val_dataset

    if difficulty_metrics is None and getattr(eval_dataset, "difficulties", None):
        difficulty_metrics = evaluate_detection_by_difficulty(
            model=model,
            dataset=eval_dataset,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            conf_thresh=conf_thresh,
            nms_iou_thresh=nms_iou_thresh,
            match_iou_thresh=match_iou_thresh,
        )

    return {
        "dataset": dataset_name,
        "model": model_name,
        "variant": variant,
        "curriculum": curriculum_name,
        "final_val_accuracy": final_map50,
        "best_val_accuracy": best_map50,
        "difficulty_accuracies": difficulty_metrics["per_difficulty"] if difficulty_metrics else None,
        "difficulty_macro_accuracy": difficulty_metrics["macro_accuracy"] if difficulty_metrics else None,
        "history": history,
        "config": config,
        "metric_name": "map50",
        "final_metric": final_map50,
        "best_metric": best_map50,
        "final_detection_accuracy": final_det_acc,
        "best_detection_accuracy": best_det_acc,
        "final_map50": final_map50,
        "best_map50": best_map50,
        "curriculum_history": curriculum_history if scheduler else None,
        "run_id": run_id,
        "example_paths": example_paths,
    }


def train_variant(
    config: Dict, variant: str, curriculum_name: Optional[str] = None, curriculum_kwargs: Optional[Dict] = None
) -> Dict:
    dataset_name = config.get("dataset", {}).get("name")
    model_name = config.get("model", {}).get("name")

    if dataset_name == "atis_mini" and model_name == "bilstm_tagger":
        return train_variant_ner(config, variant, curriculum_name=curriculum_name, curriculum_kwargs=curriculum_kwargs)
    elif dataset_name in {"shapes", "shapes_clean", "shapes_noisy"} and model_name == "tiny_yolo":
        return train_variant_detection(
            config, variant, curriculum_name=curriculum_name, curriculum_kwargs=curriculum_kwargs
        )
    else:
        return train_variant_classification(
            config, variant, curriculum_name=curriculum_name, curriculum_kwargs=curriculum_kwargs
        )


def save_results(result: Dict) -> Path:
    dataset = result.get("dataset", "unknown")
    model = result.get("model", "unknown")
    variant = result.get("variant", "unknown") or "unknown"
    curriculum = result.get("curriculum")
    variant_dir = variant if not curriculum else f"{variant}_{curriculum}"
    run_id = result.get("run_id")
    seed = result.get("config", {}).get("training", {}).get("seed")
    if not run_id:
        run_id = make_run_id(variant_dir, seed)
    base_dir = Path("results") / ("curriculum" if curriculum else "")
    out_dir = base_dir / dataset / model / variant_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_id}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Supervised training with noisy datasets")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--curriculum",
        type=str,
        default=None,
        help="Curriculum scheduler name (uniform, easy_to_hard, hard_to_easy, linucb, thompson, pbt, bohb)",
    )
    parser.add_argument(
        "--curriculum-config",
        type=str,
        default=None,
        help="JSON string or path to curriculum config file with scheduler kwargs",
    )
    return parser.parse_args()


def resolve_variants(config: Dict) -> List[str]:
    """Return experiment variants, allowing env override MAESTRO_VARIANT_OVERRIDE."""
    env_override = os.environ.get("MAESTRO_VARIANT_OVERRIDE")
    if env_override:
        variants = [v.strip() for v in env_override.split(",") if v.strip()]
        if variants:
            return variants
    return config.get("experiment", {}).get("variants", ["clean", "noisy"])


def main():
    args = parse_args()
    config = load_config(args.config)
    curriculum_kwargs = load_curriculum_kwargs(args.curriculum_config)
    variants: List[str] = resolve_variants(config)
    for variant in variants:
        if args.curriculum and variant == "clean":
            print(f"\n=== Skipping clean variant (curriculum set): {variant} ===")
            continue
        use_curriculum = args.curriculum is not None and variant != "clean"
        if use_curriculum:
            print(f"\n=== Training variant: {variant} with curriculum: {args.curriculum} ===")
            result = train_variant(
                config,
                variant,
                curriculum_name=args.curriculum,
                curriculum_kwargs=curriculum_kwargs,
            )
        else:
            print(f"\n=== Training variant: {variant} ===")
            result = train_variant(config, variant)
        out_path = save_results(result)
        print(f"[{variant}] Final val acc: {result['final_val_accuracy']:.4f}")
        print(f"[{variant}] Best  val acc: {result['best_val_accuracy']:.4f}")
        if result.get("difficulty_accuracies"):
            per = result["difficulty_accuracies"]
            print(
                f"[{variant}] Difficulty accs: easy={per.get('easy', 0):.4f} "
                f"medium={per.get('medium', 0):.4f} hard={per.get('hard', 0):.4f} "
                f"macro={result.get('difficulty_macro_accuracy', 0):.4f}"
            )
        print(f"[{variant}] Saved results to: {out_path}")


if __name__ == "__main__":
    main()
