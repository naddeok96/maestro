"""Training entrypoint for synthetic shapes detection with a tiny YOLO-style model."""

from __future__ import annotations

import argparse
import json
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
from torchvision.ops import box_iou, nms
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from maestro.datasets import get_dataset
from maestro.datasets.noise import Difficulty
from maestro.models import get_model
from maestro.training.curriculum_dataloader import create_curriculum_dataloader
from maestro.training.curriculum_schedulers import SegmentMetrics, get_scheduler


def make_run_id(seed: int | None, suffix: str | None = None) -> str:
    """Create a run identifier shared across artifacts."""
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if seed is not None and suffix:
        return f"{run_id}_seed{seed}_{suffix}"
    if seed is not None:
        return f"{run_id}_seed{seed}"
    if suffix:
        return f"{run_id}_{suffix}"
    return run_id


def set_seed(seed: int | None) -> None:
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
    """Parse curriculum config from JSON string or path."""
    if not arg:
        return {}
    path = Path(arg)
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    try:
        return json.loads(arg)
    except Exception:
        print(f"[curriculum] Unable to parse curriculum config: {arg}. Using defaults.")
        return {}


def save_history_plots(
    history: List[Dict],
    run_dir: Path,
    run_id: str,
) -> str | None:
    """
    Given a per-epoch history (list of dicts with 'epoch' and metric keys),
    create a single PNG with one subplot per metric (excluding 'epoch').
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


def auto_adjust_batch_size(training_cfg: Dict) -> int:
    base = training_cfg.get("batch_size", 32)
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


def _tune_batch_size_detection(
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    training_cfg: Dict,
    device: torch.device,
    loss_weights: Dict[str, float],
    num_classes: int,
) -> int:
    if os.environ.get("AUTO_MAX_BATCH", "1").lower() not in {"1", "true", "yes"}:
        return training_cfg.get("batch_size", 32)

    base = training_cfg.get("batch_size", 32)
    max_factor = int(os.environ.get("AUTO_MAX_BATCH_MAX_FACTOR", "8"))
    candidate = base
    best: int | None = None
    max_candidate = max(base * max_factor, base)
    images = targets = preds = loss = loader = None
    while 1 <= candidate <= max_candidate:
        try:
            loader = DataLoader(
                dataset,
                batch_size=candidate,
                shuffle=False,
                num_workers=0,
                collate_fn=detection_collate,
            )
            batch = next(iter(loader))
            if len(batch) == 3:
                images, targets, _diffs = batch
            else:
                images, targets = batch
            images = images.to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            model.train()
            model.zero_grad(set_to_none=True)
            preds = model(images)
            loss, _ = detection_loss(preds, targets, num_classes, device, loss_weights)
            loss.backward()
            del loader, images, targets, preds, loss
            if device.type == "cuda":
                torch.cuda.empty_cache()
            best = candidate
            candidate *= 2
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                # If we have not found a workable batch size yet, shrink and retry.
                if best is None and candidate > 1:
                    candidate = max(candidate // 2, 1)
                    continue
                break
            raise
        finally:
            loader = None
            images = None
            targets = None
            preds = None
            loss = None
    if best is None:
        best = max(1, min(candidate, base))
        print(f"[batch-size] Unable to fit batch size {base}, falling back to {best}")
    elif best != base:
        print(f"[batch-size] AUTO_MAX_BATCH enabled: {base} -> {best}")
    training_cfg["batch_size"] = best
    return best


def detection_collate(batch):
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


def detection_batch_accuracy(
    detections: List[List[Dict[str, float]]],
    targets: List[Dict[str, torch.Tensor]],
    match_iou_thresh: float = 0.5,
) -> Tuple[float, int]:
    matched_total = 0
    total_gt = 0
    for dets, tgt in zip(detections, targets):
        gt_boxes = tgt.get("boxes")
        gt_labels = tgt.get("labels")
        if gt_boxes is None or gt_labels is None:
            continue
        total_gt += gt_boxes.size(0)
        if not dets:
            continue
        det_boxes = []
        det_labels = []
        for det in dets:
            box_xywh = det.get("box_xywh")
            label = det.get("label")
            if box_xywh is None or label is None:
                continue
            det_boxes.append(xywh_to_xyxy(box_xywh.unsqueeze(0))[0])
            det_labels.append(int(label))
        if not det_boxes:
            continue
        det_boxes_t = torch.stack(det_boxes, dim=0).to(gt_boxes.device)
        det_labels_t = torch.tensor(det_labels, device=gt_boxes.device, dtype=torch.long)
        ious = box_iou(det_boxes_t, gt_boxes)
        used_det = torch.zeros(det_boxes_t.size(0), dtype=torch.bool, device=gt_boxes.device)
        for gt_idx, gt_label in enumerate(gt_labels):
            candidates = (det_labels_t == int(gt_label.item())) & (~used_det)
            if not bool(candidates.any()):
                continue
            candidate_indices = torch.nonzero(candidates, as_tuple=False).squeeze(1)
            ious_gt = ious[candidate_indices, gt_idx]
            if ious_gt.numel() == 0:
                continue
            best_idx_rel = torch.argmax(ious_gt)
            if float(ious_gt[best_idx_rel].item()) >= match_iou_thresh:
                matched_total += 1
                used_det[candidate_indices[best_idx_rel]] = True
    return matched_total, total_gt


def _nms(boxes_xyxy: torch.Tensor, scores: torch.Tensor, iou_thresh: float = 0.5) -> List[int]:
    """Simple NMS to filter overlapping detections."""
    if boxes_xyxy.numel() == 0:
        return []
    keep: List[int] = []
    idxs = torch.argsort(scores, descending=True)
    while idxs.numel() > 0:
        current = idxs[0]
        keep.append(int(current.item()))
        if idxs.numel() == 1:
            break
        current_box = boxes_xyxy[current]
        rest = boxes_xyxy[idxs[1:]]
        x1 = torch.maximum(current_box[0], rest[:, 0])
        y1 = torch.maximum(current_box[1], rest[:, 1])
        x2 = torch.minimum(current_box[2], rest[:, 2])
        y2 = torch.minimum(current_box[3], rest[:, 3])
        inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        area_current = (current_box[2] - current_box[0]).clamp(min=0) * (current_box[3] - current_box[1]).clamp(min=0)
        area_rest = (rest[:, 2] - rest[:, 0]).clamp(min=0) * (rest[:, 3] - rest[:, 1]).clamp(min=0)
        union = area_current + area_rest - inter + 1e-6
        ious = inter / union
        idxs = idxs[1:][ious <= iou_thresh]
    return keep


def build_targets(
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
    obj_target, box_target, cls_target = build_targets(targets, grid_size, device)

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
        # Keep IoUs for downstream mAP@[.5:.95] approximation
        if num_obj_b > 0:
            img_metrics["ious"] = ious_b.detach().cpu()
        else:
            img_metrics["ious"] = torch.tensor([])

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


ID_TO_SHAPE = {0: "circle", 1: "square", 2: "triangle"}


def _tensor_to_np(image: torch.Tensor) -> np.ndarray:
    """Convert CHW tensor in [0,1] to HxWxC numpy array."""
    arr = image.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return arr


def decode_predictions(
    preds: torch.Tensor,
    score_thresh: float = 0.4,
    max_detections: int = 5,
    nms_iou_thresh: float = 0.45,
    pre_nms_topk: int = 200,
    max_per_class: int | None = 3,
) -> List[Dict[str, float]]:
    """Convert raw model outputs into a small list of predicted boxes."""
    preds = preds[0]  # (S, S, 5+C)
    device = preds.device
    S = preds.shape[0]

    tx_ty = torch.sigmoid(preds[..., 0:2])
    tw_th = torch.sigmoid(preds[..., 2:4])
    obj_scores = torch.sigmoid(preds[..., 4])
    cls_logits = preds[..., 5:]
    cls_probs = torch.softmax(cls_logits, dim=-1)
    cls_scores, cls_labels = cls_probs.max(dim=-1)

    gy, gx = torch.meshgrid(
        torch.arange(S, device=device),
        torch.arange(S, device=device),
        indexing="ij",
    )
    cx = (tx_ty[..., 0] + gx) / S
    cy = (tx_ty[..., 1] + gy) / S
    w = tw_th[..., 0]
    h = tw_th[..., 1]
    pred_boxes = torch.stack([cx, cy, w, h], dim=-1)

    scores = cls_scores * obj_scores

    flat_scores = scores.reshape(-1)
    flat_boxes = pred_boxes.reshape(-1, 4)
    flat_labels = cls_labels.reshape(-1)

    keep = flat_scores > score_thresh
    if not bool(keep.any()):
        return []
    kept_scores = flat_scores[keep]
    kept_boxes = flat_boxes[keep]
    kept_labels = flat_labels[keep]

    # Keep only the top-scoring candidates before NMS to reduce cost.
    if kept_scores.numel() > pre_nms_topk:
        topk_vals, topk_idx = torch.topk(kept_scores, k=pre_nms_topk)
        kept_scores = topk_vals
        kept_boxes = kept_boxes[topk_idx]
        kept_labels = kept_labels[topk_idx]

    kept_xyxy = xywh_to_xyxy(kept_boxes)
    kept_entries: List[Tuple[float, int]] = []
    unique_labels = torch.unique(kept_labels)
    for lbl in unique_labels:
        mask = kept_labels == lbl
        if not bool(mask.any()):
            continue
        label_indices = torch.nonzero(mask, as_tuple=False).squeeze(1)
        cls_boxes = kept_xyxy[mask]
        cls_scores = kept_scores[mask]
        cls_keep = nms(cls_boxes, cls_scores, nms_iou_thresh)
        if max_per_class is not None and cls_keep.numel() > max_per_class:
            cls_keep = cls_keep[:max_per_class]
        for local_idx in cls_keep:
            global_idx = int(label_indices[local_idx].item())
            kept_entries.append((float(kept_scores[global_idx].item()), global_idx))

    kept_entries = sorted(kept_entries, key=lambda x: x[0], reverse=True)
    outputs: List[Dict[str, float]] = []
    for _score, idx in kept_entries[:max_detections]:
        outputs.append(
            {
                "score": float(kept_scores[idx].item()),
                "label": int(kept_labels[idx].item()),
                "box_xywh": kept_boxes[idx].detach().cpu(),
            }
        )
    return outputs


CLASS_COLORS = {
    0: "#1f77b4",
    1: "#2ca02c",
    2: "#d62728",
}


def _color_for_label(label: int) -> str:
    return CLASS_COLORS.get(int(label), "#ff7f0e")


def _plot_boxes(ax, image_np: np.ndarray, boxes: List[torch.Tensor], labels: List[int]) -> None:
    """Overlay colored boxes on a matplotlib axis without text."""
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
            edgecolor=_color_for_label(label),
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
    """Save qualitative detection predictions with clean/GT/pred side-by-side."""
    model.eval()
    example_dir = run_dir / "examples"
    example_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    for idx in range(min(num_examples, len(dataset))):
        image, target = dataset[idx]
        img_np = _tensor_to_np(image)

        with torch.no_grad():
            preds = model(image.unsqueeze(0).to(device))
        dets = decode_predictions(
            preds, score_thresh=score_thresh, max_detections=10, nms_iou_thresh=nms_iou_thresh
        )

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
        pred_boxes = []
        pred_labels = []
        for det in dets:
            pred_boxes.append(xywh_to_xyxy(det["box_xywh"].unsqueeze(0))[0])
            pred_labels.append(det["label"])
        if pred_boxes:
            _plot_boxes(axes[2], img_np, pred_boxes, pred_labels)
        axes[2].set_title("predictions", fontsize=10)

        fig.tight_layout()

        out_path = example_dir / f"{run_id}_det_{idx}.png"
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(out_path))

    return saved


def evaluate_detection_by_difficulty(
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    device: torch.device,
    num_classes: int,
    weights: Dict[str, float],
    batch_size: int,
    num_workers: int,
):
    """Compute per-difficulty detection quality on noisy datasets."""
    if not getattr(dataset, "difficulties", None):
        return None
    original_flag = getattr(dataset, "return_difficulty", False)
    dataset.return_difficulty = True
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=detection_collate,
    )
    stats = {d.value: {"map50_sum": 0.0, "map50_95_sum": 0.0, "obj": 0} for d in Difficulty}
    model.eval()
    with torch.no_grad():
        for images, targets, diffs in loader:
            images = images.to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            preds = model(images)
            _, metrics = detection_loss(preds, targets, num_classes, device, weights)
            per_image = metrics.get("per_image") or []
            if per_image and len(per_image) == len(diffs):
                per_iter = per_image
            else:
                per_iter = [
                    {"map50": metrics.get("map50", 0.0), "num_obj": metrics.get("num_obj", 0)}
                ] * len(diffs)
            for diff_label, img_metrics in zip(diffs, per_iter):
                key = diff_label if isinstance(diff_label, str) else getattr(diff_label, "value", str(diff_label))
                num_obj = int(img_metrics.get("num_obj", 0) or 0)
                map50 = float(img_metrics.get("map50", 0.0))
                ious = img_metrics.get("ious")
                if isinstance(ious, torch.Tensor):
                    thresholds = torch.arange(0.5, 1.0, 0.05, device=ious.device)
                    map5095 = float(((ious.unsqueeze(0) > thresholds.unsqueeze(1)).float().mean(dim=1)).mean().item())
                else:
                    map5095 = map50
                weight = max(num_obj, 1)
                stats.setdefault(key, {"map50_sum": 0.0, "map50_95_sum": 0.0, "obj": 0})
                stats[key]["map50_sum"] += map50 * weight
                stats[key]["map50_95_sum"] += map5095 * weight
                stats[key]["obj"] += weight
    dataset.return_difficulty = original_flag
    per_diff = {k: (v["map50_sum"] / max(v["obj"], 1)) for k, v in stats.items()}
    per_diff_95 = {k: (v["map50_95_sum"] / max(v["obj"], 1)) for k, v in stats.items()}
    macro = sum(per_diff.values()) / len(per_diff) if per_diff else None
    macro_95 = sum(per_diff_95.values()) / len(per_diff_95) if per_diff_95 else None
    return {
        "per_difficulty": per_diff,
        "per_difficulty_map5095": per_diff_95,
        "macro_accuracy": macro,
        "macro_map5095": macro_95,
    }


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer | None,
    device: torch.device,
    num_classes: int,
    weights: Dict[str, float],
    compute_det_acc: bool = False,
    score_thresh: float = 0.4,
    nms_iou_thresh: float = 0.45,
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
    det_total_gt = 0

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
        if compute_det_acc:
            dets_batch: List[List[Dict[str, float]]] = []
            for b in range(images.size(0)):
                dets_batch.append(
                    decode_predictions(
                        preds[b : b + 1],
                        score_thresh=score_thresh,
                        max_detections=10,
                        nms_iou_thresh=nms_iou_thresh,
                    )
                )
            matched, total_gt = detection_batch_accuracy(
                dets_batch, targets, match_iou_thresh=match_iou_thresh
            )
            det_matched += matched
            det_total_gt += total_gt

    avg_loss = total_loss / max(total_samples, 1)
    cls_acc = total_cls / max(total_obj, 1)
    mean_iou = total_iou / max(total_obj, 1)

    map50 = total_map50 / max(total_obj, 1)
    coord_loss = total_coord_loss / max(total_samples, 1)
    obj_loss_avg = total_obj_loss / max(total_samples, 1)
    cls_loss_avg = total_cls_loss / max(total_samples, 1)
    det_acc = det_matched / max(det_total_gt, 1) if compute_det_acc else None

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


def save_results(result: Dict) -> Path:
    dataset = result.get("dataset", "unknown")
    model = result.get("model", "unknown")
    variant = result.get("variant")
    curriculum = result.get("curriculum")
    variant_dir = variant if not curriculum else f"{variant}_{curriculum}"
    run_id = result.get("run_id")
    seed = result.get("config", {}).get("training", {}).get("seed")
    if not run_id:
        run_id = make_run_id(seed, suffix=variant_dir)
    base_dir = Path("results") / ("curriculum" if curriculum else "")
    out_dir = base_dir / dataset / model
    if variant_dir:
        out_dir = out_dir / str(variant_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_id}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return out_path


def build_dataloaders(
    config: Dict,
    device: torch.device,
    model: torch.nn.Module | None = None,
    loss_weights: Dict[str, float] | None = None,
    num_classes: int | None = None,
    variant: str | None = None,
) -> Tuple[DataLoader, DataLoader, torch.utils.data.Dataset, torch.utils.data.Dataset]:
    train_dataset, val_dataset = get_dataset(config, variant=variant)
    training_cfg = config.get("training", {})
    batch_size = auto_adjust_batch_size(training_cfg)
    if model is not None and loss_weights is not None and num_classes is not None:
        batch_size = _tune_batch_size_detection(
            model=model,
            dataset=train_dataset,
            training_cfg=training_cfg,
            device=device,
            loss_weights=loss_weights,
            num_classes=num_classes,
        )
    num_workers = training_cfg.get("num_workers", 2)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=detection_collate,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=detection_collate,
    )
    return train_loader, val_loader, train_dataset, val_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train tiny YOLO on synthetic shapes detection.")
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
        help="JSON string or path to curriculum scheduler kwargs",
    )
    return parser.parse_args()


def resolve_detection_variants(config: Dict) -> List[str]:
    """Return the list of variants to run, defaulting to clean+noisy."""
    env_override = os.environ.get("MAESTRO_VARIANT_OVERRIDE")
    if env_override:
        variants = [v.strip() for v in env_override.split(",") if v.strip()]
        if variants:
            return variants
    exp_variants = config.get("experiment", {}).get("variants")
    if exp_variants:
        return list(exp_variants)
    dataset_name = config.get("dataset", {}).get("name", "shapes_clean")
    base_variant = dataset_name.replace("shapes_", "")
    variants: List[str] = [base_variant]
    if "noisy" not in variants:
        variants.append("noisy")
    return variants


def train_variant(
    config: Dict, variant: str, curriculum: Optional[str] = None, curriculum_kwargs: Optional[Dict] = None
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training_cfg = config.get("training", {})
    set_seed(training_cfg.get("seed"))
    dataset_cfg = config.get("dataset", {})
    dataset_name_cfg = dataset_cfg.get("name", "shapes")
    model_name = config.get("model", {}).get("name", "tiny_yolo")
    seed = training_cfg.get("seed")
    variant_dir = variant if not curriculum else f"{variant}_{curriculum}"
    run_id = make_run_id(seed, suffix=variant_dir)

    model = get_model(config).to(device)
    lr = training_cfg.get("learning_rate", 1e-3)
    weight_decay = training_cfg.get("weight_decay", 0.0)
    optimizer_name = training_cfg.get("optimizer", "adam").lower()
    if optimizer_name == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    elif optimizer_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    loss_weights = {
        "coord": training_cfg.get("lambda_coord", 5.0),
        "obj": training_cfg.get("lambda_obj", 1.0),
        "noobj": training_cfg.get("lambda_noobj", 0.5),
        "cls": training_cfg.get("lambda_cls", 1.0),
    }

    num_epochs = training_cfg.get("num_epochs", 10)
    num_classes = dataset_cfg.get("num_classes", 3)
    score_thresh = training_cfg.get("vis_score_thresh", 0.4)
    nms_iou_thresh = training_cfg.get("vis_nms_iou_thresh", 0.45)
    match_iou_thresh = training_cfg.get("match_iou_thresh", 0.5)

    train_loader, val_loader, train_dataset, val_dataset = build_dataloaders(
        config,
        device,
        model=model,
        loss_weights=loss_weights,
        num_classes=num_classes,
        variant=variant,
    )
    dataset_name = getattr(train_dataset, "dataset_name", dataset_name_cfg)
    results_root = Path("results") / ("curriculum" if curriculum else "")
    run_dir = results_root / str(dataset_name) / str(model_name) / variant_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_map50 = 0.0
    scheduler = None
    curriculum_history: List[Dict] = []
    difficulty_names = ["easy", "medium", "hard"]
    if curriculum and variant != "clean":
        if getattr(train_dataset, "difficulties", None):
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
            name=curriculum,
            dataset_names=difficulty_names,
            difficulty_scores=difficulty_scores,
            total_segments=num_epochs,
            base_lr=lr,
            **(curriculum_kwargs or {}),
        )
        print(f"Using curriculum: {curriculum}")
    prev_segment_metrics: Optional[SegmentMetrics] = None
    last_difficulty_metrics = None
    base_batch_size = training_cfg.get("batch_size", 32)
    num_workers = training_cfg.get("num_workers", 2)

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
                batch_size=base_batch_size,
                weights=weights_dict,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=device.type == "cuda",
                seed=seed,
                collate_fn=detection_collate,
            )
        else:
            train_loader_epoch = train_loader

        train_stats = run_epoch(
            model,
            train_loader_epoch,
            optimizer,
            device=device,
            num_classes=num_classes,
            weights=loss_weights,
            compute_det_acc=False,
        )
        val_stats = run_epoch(
            model,
            val_loader,
            optimizer=None,
            device=device,
            num_classes=num_classes,
            weights=loss_weights,
            compute_det_acc=True,
            score_thresh=score_thresh,
            nms_iou_thresh=nms_iou_thresh,
            match_iou_thresh=match_iou_thresh,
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
                "val_map50": val_stats["map50"],
                "val_det_acc": val_stats.get("det_acc"),
            }
        )
        best_map50 = max(best_map50, val_stats["map50"])
        if scheduler is not None and getattr(train_dataset, "difficulties", None):
            difficulty_metrics_epoch = evaluate_detection_by_difficulty(
                model=model,
                dataset=train_dataset,
                device=device,
                num_classes=num_classes,
                weights=loss_weights,
                batch_size=base_batch_size,
                num_workers=num_workers,
            )
            last_difficulty_metrics = difficulty_metrics_epoch
            per_scores = difficulty_metrics_epoch.get("per_difficulty") if difficulty_metrics_epoch else {}
            prev_segment_metrics = SegmentMetrics(
                per_dataset_score=per_scores or {},
                macro_score=val_stats["map50"],
                segment_idx=epoch - 1,
            )
        print(
            f"train_loss={train_stats['loss']:.4f} "
            f"(coord={train_stats['coord_loss']:.4f}, obj={train_stats['obj_loss']:.4f}, cls={train_stats['cls_loss']:.4f}) "
            f"val_loss={val_stats['loss']:.4f} "
            f"(coord={val_stats['coord_loss']:.4f}, obj={val_stats['obj_loss']:.4f}, cls={val_stats['cls_loss']:.4f}) "
            f"val_cls_acc={val_stats['cls_acc']:.4f} "
            f"val_mean_iou={val_stats['mean_iou']:.4f} "
            f"val_map50={val_stats['map50']:.4f} "
            f"val_det_acc={(val_stats.get('det_acc') or 0.0):.4f}"
        )

    example_paths = save_detection_examples(
        model=model,
        dataset=val_dataset,
        device=device,
        run_dir=run_dir,
        run_id=run_id,
        score_thresh=score_thresh,
        nms_iou_thresh=nms_iou_thresh,
    )
    history_plot_path = save_history_plots(history, run_dir, run_id)
    if history_plot_path is not None:
        example_paths.append(history_plot_path)

    final_map50 = history[-1].get("val_map50") if history else None
    final_det_acc = history[-1].get("val_det_acc") if history else None
    best_det_acc = None
    if history:
        best_det_acc = max((h.get("val_det_acc") or 0.0) for h in history)
    difficulty_metrics = last_difficulty_metrics
    if difficulty_metrics is None and getattr(train_dataset, "difficulties", None):
        difficulty_metrics = evaluate_detection_by_difficulty(
            model=model,
            dataset=train_dataset,
            device=device,
            num_classes=num_classes,
            weights=loss_weights,
            batch_size=training_cfg.get("batch_size", 32),
            num_workers=training_cfg.get("num_workers", 2),
        )

    result = {
        "dataset": dataset_name,
        "model": model_name,
        "variant": variant,
        "curriculum": curriculum,
        "final_loss": history[-1]["val_loss"] if history else None,
        "final_cls_acc": history[-1]["val_cls_acc"] if history else None,
        "final_mean_iou": history[-1]["val_mean_iou"] if history else None,
        "final_map50": final_map50,
        "final_det_acc": final_det_acc,
        "history": history,
        "config": config,
        "epochs": num_epochs,
        "best_map50": best_map50,
        "metric_name": "map50",
        "final_metric": final_map50,
        "best_metric": best_map50,
        "best_det_acc": best_det_acc,
        "curriculum_history": curriculum_history if scheduler else None,
        "run_id": run_id,
        "example_paths": example_paths,
        "difficulty_accuracies": difficulty_metrics["per_difficulty"] if difficulty_metrics else None,
        "difficulty_macro_accuracy": difficulty_metrics["macro_accuracy"] if difficulty_metrics else None,
    }
    out_path = save_results(result)
    print(f"[{variant}] Saved detection results to {out_path}")
    return result


def main():
    args = parse_args()
    config = load_config(args.config)
    curriculum_kwargs = load_curriculum_kwargs(args.curriculum_config)
    variants = resolve_detection_variants(config)
    for variant in variants:
        if args.curriculum and variant == "clean":
            print(f"\n=== Skipping clean variant (curriculum set): {variant} ===")
            continue
        use_curriculum = args.curriculum is not None and variant != "clean"
        if use_curriculum:
            print(f"\n=== Training variant: {variant} with curriculum: {args.curriculum} ===")
            train_variant(config, variant, curriculum=args.curriculum, curriculum_kwargs=curriculum_kwargs)
        else:
            print(f"\n=== Training variant: {variant} ===")
            train_variant(config, variant)


if __name__ == "__main__":
    main()
