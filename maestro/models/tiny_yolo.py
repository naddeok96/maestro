"""Tiny YOLO-style detector for synthetic shapes experiments."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.ops import nms


class TinyYoloDetector(nn.Module):
    """Very small detector with a single anchor per grid cell."""

    def __init__(self, num_classes: int = 3, *, width_mult: float = 1.0, extra_block: bool = False):
        super().__init__()
        self.num_classes = num_classes
        width_mult = max(0.5, float(width_mult))

        base_channels = [16, 32, 64]
        channels = [max(8, int(round(c * width_mult))) for c in base_channels]

        layers = []
        in_ch = 3
        for out_ch in channels:
            layers.extend(
                [
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                ]
            )
            in_ch = out_ch

        if extra_block:
            # Add a non-downsampling block to perturb depth/width without changing grid size.
            layers.extend(
                [
                    nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1),
                    nn.BatchNorm2d(in_ch),
                    nn.ReLU(inplace=True),
                ]
            )

        self.backbone = nn.Sequential(*layers)
        self.head = nn.Conv2d(in_ch, 5 + num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        out = self.head(features)  # (B, 5+C, S, S)
        return out.permute(0, 2, 3, 1)  # (B, S, S, 5+C)


def tiny_yolo_postprocess(
    pred: torch.Tensor,
    conf_thresh: float = 0.5,
    iou_thresh: float = 0.5,
) -> list[dict]:
    """
    Post-process TinyYoloDetector outputs with decode + NMS.

    Args:
        pred: (B, S, S, 5+C) tensor from TinyYoloDetector.forward.
              [tx, ty, tw, th, obj_logit, class_logits...]

    Returns:
        List of length B, each element is a dict:
            {
                "boxes":  (N, 4) tensor of [x1, y1, x2, y2] in [0,1],
                "scores": (N,) tensor of scores,
                "labels": (N,) tensor of class indices,
            }
    """
    B, S, S2, D = pred.shape
    assert S == S2
    num_classes = D - 5
    if num_classes <= 0:
        raise ValueError(f"Invalid prediction shape {pred.shape}; expected at least 5 channels.")

    device = pred.device
    all_dets: list[dict] = []

    ys, xs = torch.meshgrid(
        torch.arange(S, device=device),
        torch.arange(S, device=device),
        indexing="ij",
    )
    xs = xs.float()
    ys = ys.float()
    stride = 1.0 / S

    for b in range(B):
        p = pred[b]  # (S, S, 5+C)
        xywh = p[..., 0:4]
        obj_logit = p[..., 4]
        cls_logit = p[..., 5:]

        obj = obj_logit.sigmoid()  # (S, S)
        cls_prob = cls_logit.softmax(-1)  # (S, S, C)

        cls_score, cls_idx = cls_prob.max(dim=-1)  # (S, S)
        scores = obj * cls_score  # (S, S)

        tx = xywh[..., 0]
        ty = xywh[..., 1]
        tw = xywh[..., 2]
        th = xywh[..., 3]

        cx = (tx.sigmoid() + xs) * stride
        cy = (ty.sigmoid() + ys) * stride
        # Training uses sigmoid for width/height directly in [0,1].
        w = tw.sigmoid()
        h = th.sigmoid()

        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0

        boxes_all = torch.stack([x1, y1, x2, y2], dim=-1).clamp(0.0, 1.0)

        all_boxes = []
        all_scores = []
        all_labels = []
        for c in range(num_classes):
            class_mask = (cls_idx == c) & (scores > conf_thresh)
            if not class_mask.any():
                continue
            boxes_c = boxes_all[class_mask]
            scores_c = scores[class_mask]
            keep = nms(boxes_c, scores_c, iou_thresh)
            if keep.numel() == 0:
                continue
            all_boxes.append(boxes_c[keep])
            all_scores.append(scores_c[keep])
            all_labels.append(torch.full((keep.numel(),), c, dtype=torch.long, device=device))

        if not all_boxes:
            all_dets.append(
                {
                    "boxes": torch.empty((0, 4), device=device),
                    "scores": torch.empty((0,), device=device),
                    "labels": torch.empty((0,), dtype=torch.long, device=device),
                }
            )
            continue

        boxes_cat = torch.cat(all_boxes, dim=0)
        scores_cat = torch.cat(all_scores, dim=0)
        labels_cat = torch.cat(all_labels, dim=0)

        all_dets.append(
            {
                "boxes": boxes_cat,
                "scores": scores_cat,
                "labels": labels_cat,
            }
        )

    return all_dets


__all__ = ["TinyYoloDetector", "tiny_yolo_postprocess"]
