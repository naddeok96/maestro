"""Training entrypoint for ATIS-mini NER with a BiLSTM tagger."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from maestro.datasets import get_dataset
from maestro.datasets.noise import Difficulty
from maestro.models import get_model
from maestro.training.curriculum_dataloader import create_curriculum_dataloader
from maestro.training.curriculum_schedulers import SegmentMetrics, get_scheduler


def make_run_id(seed: int | None, suffix: str | None = None) -> str:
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
    training_cfg["batch_size"] = base
    return base


def compute_ner_class_weights(
    dataset,
    num_tags: int,
    o_tag_id: int | None = None,
    o_tag_weight_multiplier: float = 0.3,
    power: float = 0.5,
) -> torch.Tensor:
    """Compute inverse-frequency weights with extra down-weighting for 'O'."""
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
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    valid_mask = targets != ignore_index
    if not valid_mask.any():
        return logits.new_tensor(0.0)
    log_probs = log_probs[valid_mask]
    probs = probs[valid_mask]
    targets = targets[valid_mask].long()
    one_hot = F.one_hot(targets, num_classes=log_probs.size(-1)).float()
    pt = (probs * one_hot).sum(dim=-1)
    focal_factor = (1 - pt).pow(gamma)
    ce = -(log_probs * one_hot)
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
    smoothing = float(max(0.0, smoothing))
    if smoothing <= 0:
        return emissions.new_tensor(0.0)
    num_tags = emissions.size(-1)
    smoothed = torch.full(
        (*labels.shape, num_tags),
        fill_value=smoothing / num_tags,
        device=emissions.device,
    )
    smoothed.scatter_(-1, labels.unsqueeze(-1), (1 - smoothing) + smoothing / num_tags)
    log_probs = F.log_softmax(emissions, dim=-1)
    token_loss = -(smoothed * log_probs).sum(dim=-1)
    token_loss = (token_loss * mask.float()).sum() / mask.float().sum().clamp(min=1.0)
    return token_loss


def _tune_batch_size_ner(
    model: torch.nn.Module,
    dataset,
    training_cfg: Dict,
    device: torch.device,
    loss_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    pad_id: int,
    label_pad_id: int,
) -> int:
    if os.environ.get("AUTO_MAX_BATCH", "1").lower() not in {"1", "true", "yes"}:
        return training_cfg.get("batch_size", 32)

    base = training_cfg.get("batch_size", 32)
    max_factor = int(os.environ.get("AUTO_MAX_BATCH_MAX_FACTOR", "8"))
    candidate = base
    best: int | None = None
    max_candidate = max(base * max_factor, base)
    tokens = labels = lengths = logits = loss = loader = None

    def collate(batch):
        return ner_collate(batch, pad_id, label_pad_id)

    while 1 <= candidate <= max_candidate:
        try:
            loader = DataLoader(
                dataset,
                batch_size=candidate,
                shuffle=False,
                num_workers=0,
                collate_fn=collate,
            )
            tokens, labels, lengths = next(iter(loader))
            tokens = tokens.to(device)
            labels = labels.to(device)
            lengths = lengths.to(device)
            model.train()
            model.zero_grad(set_to_none=True)
            logits = model(tokens, lengths)
            loss = loss_fn(logits, labels, lengths)
            loss.backward()
            del loader, tokens, labels, lengths, logits, loss
            if device.type == "cuda":
                torch.cuda.empty_cache()
            best = candidate
            candidate *= 2
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                # If even the starting point does not fit, shrink and retry.
                if best is None and candidate > 1:
                    candidate = max(candidate // 2, 1)
                    continue
                break
            raise
        finally:
            loader = None
            tokens = None
            labels = None
            lengths = None
            logits = None
            loss = None
    if best is None:
        best = max(1, min(candidate, base))
        print(f"[batch-size] Unable to fit batch size {base}, falling back to {best}")
    elif best != base:
        print(f"[batch-size] AUTO_MAX_BATCH enabled: {base} -> {best}")
    training_cfg["batch_size"] = best
    return best


def ner_collate(batch, pad_id: int, label_pad_id: int):
    if batch and len(batch[0]) == 3:
        tokens, labels, diffs = zip(*batch)
    else:
        tokens, labels = zip(*batch)
        diffs = None
    lengths = torch.tensor([len(seq) for seq in tokens], dtype=torch.long)
    max_len = int(lengths.max().item())
    token_batch = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    label_batch = torch.full((len(batch), max_len), label_pad_id, dtype=torch.long)
    for i, (tok, lab) in enumerate(zip(tokens, labels)):
        token_batch[i, : len(tok)] = tok
        label_batch[i, : len(lab)] = lab
    if diffs is None:
        return token_batch, label_batch, lengths
    return token_batch, label_batch, lengths, list(diffs)


def _extract_spans_from_ids(
    label_ids: torch.Tensor,
    id_to_label: Dict[int, str],
    label_pad_id: int,
    min_span_len: int = 1,
    max_span_len: int | None = None,
) -> set[tuple[int, int, str]]:
    """Convert a sequence of label ids into BIO spans (start, end, label)."""
    spans: set[tuple[int, int, str]] = set()
    curr_label = None
    start = None
    seq = [id_to_label.get(int(x), "O") for x in label_ids.tolist() if int(x) != label_pad_id]
    for idx, tag in enumerate(seq):
        if tag.startswith("B-"):
            if curr_label is not None:
                spans.add((start, idx - 1, curr_label))
            curr_label = tag[2:]
            start = idx
        elif tag.startswith("I-"):
            ent = tag[2:]
            if curr_label is None or ent != curr_label:
                if curr_label is not None:
                    spans.add((start, idx - 1, curr_label))
                curr_label = ent
                start = idx
        else:
            if curr_label is not None:
                spans.add((start, idx - 1, curr_label))
                curr_label = None
                start = None
    if curr_label is not None:
        spans.add((start, len(seq) - 1, curr_label))
    filtered: set[tuple[int, int, str]] = set()
    for s in spans:
        length = s[1] - s[0] + 1
        if length < min_span_len:
            continue
        if max_span_len is not None and length > max_span_len:
            continue
        if s[2] != "O":
            filtered.add(s)
    return filtered


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer | None,
    device: torch.device,
    loss_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    label_pad_id: int,
    id_to_label: Dict[int, str],
    o_tag_id: int | None = None,
    confidence_threshold: float = 0.0,
    min_span_len: int = 1,
    max_span_len: int | None = None,
) -> Dict[str, float]:
    train_mode = optimizer is not None
    model.train(train_mode)
    total_loss = 0.0
    total_samples = 0
    total_tokens = 0
    total_correct = 0
    tp = fp = fn = 0
    token_true_parts: List[torch.Tensor] = []
    token_pred_parts: List[torch.Tensor] = []

    for batch in tqdm(loader, desc="train" if train_mode else "val"):
        if len(batch) == 4:
            tokens, labels, lengths, _diffs = batch
        else:
            tokens, labels, lengths = batch
        tokens = tokens.to(device)
        labels = labels.to(device)
        lengths = lengths.to(device)

        logits = model(tokens, lengths)
        loss = loss_fn(logits, labels, lengths)

        if train_mode:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        mask = labels != label_pad_id
        if getattr(model, "use_crf", False) and getattr(model, "crf", None) is not None:
            preds = model.decode(logits, mask=mask)
        else:
            preds = logits.argmax(dim=-1)
        if confidence_threshold > 0:
            preds = apply_confidence_threshold(logits, preds, mask, o_tag_id, confidence_threshold)
        total_correct += ((preds == labels) & mask).sum().item()
        total_tokens += mask.sum().item()
        labels_masked = labels[mask]
        preds_masked = preds[mask]
        if labels_masked.numel() > 0:
            token_true_parts.append(labels_masked.detach().cpu())
            token_pred_parts.append(preds_masked.detach().cpu())

        # Span-level bookkeeping.
        for pred_seq, gold_seq, seq_len in zip(preds, labels, lengths):
            L = int(seq_len.item())
            pred_seq = pred_seq[:L]
            gold_seq = gold_seq[:L]
            pred_spans = _extract_spans_from_ids(
                pred_seq,
                id_to_label,
                label_pad_id,
                min_span_len=min_span_len,
                max_span_len=max_span_len,
            )
            gold_spans = _extract_spans_from_ids(
                gold_seq,
                id_to_label,
                label_pad_id,
                min_span_len=min_span_len,
                max_span_len=max_span_len,
            )
            tp += len(pred_spans & gold_spans)
            fp += len(pred_spans - gold_spans)
            fn += len(gold_spans - pred_spans)

        batch_size = tokens.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    avg_loss = total_loss / max(total_samples, 1)
    token_acc = total_correct / max(total_tokens, 1)
    macro_f1 = 0.0
    micro_f1 = 0.0
    if token_true_parts:
        y_true = torch.cat(token_true_parts).numpy()
        y_pred = torch.cat(token_pred_parts).numpy()
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "loss": avg_loss,
        "token_acc": token_acc,
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "span_precision": precision,
        "span_recall": recall,
        "span_f1": f1,
    }


def evaluate_ner_by_difficulty(
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    pad_id: int,
    label_pad_id: int,
    batch_size: int,
    num_workers: int,
    id_to_label: Dict[int, str],
    o_tag_id: int | None = None,
    confidence_threshold: float = 0.0,
    min_span_len: int = 1,
    max_span_len: int | None = None,
):
    """Compute token accuracy per difficulty on noisy ATIS variants."""
    if not getattr(dataset, "difficulties", None):
        return None
    original_flag = getattr(dataset, "return_difficulty", False)
    dataset.return_difficulty = True
    collate = lambda batch: ner_collate(batch, pad_id, label_pad_id)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate,
    )
    stats = {d.value: {"correct": 0, "total": 0, "tp": 0, "fp": 0, "fn": 0} for d in Difficulty}
    model.eval()
    use_crf = getattr(model, "use_crf", False) and getattr(model, "crf", None) is not None
    with torch.no_grad():
        for tokens, labels, lengths, diffs in loader:
            tokens = tokens.to(device)
            labels = labels.to(device)
            lengths = lengths.to(device)
            logits = model(tokens, lengths)
            mask = labels != label_pad_id
            if use_crf:
                preds = model.decode(logits, mask=mask)
            else:
                preds = logits.argmax(dim=-1)
            if confidence_threshold > 0:
                preds = apply_confidence_threshold(logits, preds, mask, o_tag_id, confidence_threshold)
            mask = labels != label_pad_id
            for idx, diff in enumerate(diffs):
                key = diff if isinstance(diff, str) else getattr(diff, "value", str(diff))
                seq_len = int(lengths[idx].item())
                seq_mask = mask[idx, :seq_len]
                correct = ((preds[idx, :seq_len] == labels[idx, :seq_len]) & seq_mask).sum().item()
                total = seq_mask.sum().item()
                stats.setdefault(key, {"correct": 0, "total": 0, "tp": 0, "fp": 0, "fn": 0})
                stats[key]["correct"] += correct
                stats[key]["total"] += total
                pred_spans = _extract_spans_from_ids(
                    preds[idx, :seq_len],
                    id_to_label,
                    label_pad_id,
                    min_span_len=min_span_len,
                    max_span_len=max_span_len,
                )
                gold_spans = _extract_spans_from_ids(
                    labels[idx, :seq_len],
                    id_to_label,
                    label_pad_id,
                    min_span_len=min_span_len,
                    max_span_len=max_span_len,
                )
                stats[key]["tp"] += len(pred_spans & gold_spans)
                stats[key]["fp"] += len(pred_spans - gold_spans)
                stats[key]["fn"] += len(gold_spans - pred_spans)
    dataset.return_difficulty = original_flag
    per_span_f1 = {}
    per_token_acc = {}
    macro_acc = None
    macro_f1 = None
    if stats:
        for k, v in stats.items():
            acc = v["correct"] / max(v["total"], 1)
            precision = v["tp"] / max(v["tp"] + v["fp"], 1)
            recall = v["tp"] / max(v["tp"] + v["fn"], 1)
            f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
            per_span_f1[k] = f1
            per_token_acc[k] = acc
        macro_acc = sum(per_token_acc.values()) / len(per_token_acc)
        macro_f1 = sum(per_span_f1.values()) / len(per_span_f1)
    return {
        "per_difficulty_span_f1": per_span_f1,
        "per_difficulty_token_acc": per_token_acc,
        "macro_accuracy": macro_acc,
        "macro_span_f1": macro_f1,
    }


def save_ner_examples(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    id_to_token: Dict[int, str],
    id_to_label: Dict[int, str],
    run_dir: Path,
    run_id: str,
    num_examples: int = 20,
    sample_randomly: bool = True,
    seed: int | None = None,
    o_tag_id: int | None = None,
    confidence_threshold: float = 0.0,
) -> List[str]:
    """Save a handful of val predictions as JSON for quick inspection."""
    model.eval()
    rng = random.Random(seed)
    examples = []
    with torch.no_grad():
        for tokens, labels, lengths in loader:
            tokens = tokens.to(device)
            labels = labels.to(device)
            lengths = lengths.to(device)
            logits = model(tokens, lengths)
            mask = (
                torch.arange(logits.size(1), device=logits.device).unsqueeze(0)
                < lengths.unsqueeze(1)
            )
            if getattr(model, "use_crf", False) and getattr(model, "crf", None) is not None:
                preds = model.decode(logits, mask=mask)
            else:
                preds = logits.argmax(dim=-1)
            if confidence_threshold > 0:
                preds = apply_confidence_threshold(logits, preds, mask, o_tag_id, confidence_threshold)
            batch_size = tokens.size(0)
            for b in range(batch_size):
                length = int(lengths[b].item())
                tok_ids = tokens[b, :length].tolist()
                true_ids = labels[b, :length].tolist()
                pred_ids = preds[b, :length].tolist()
                examples.append(
                    {
                        "tokens": [id_to_token.get(t, str(t)) for t in tok_ids],
                        "labels": [id_to_label.get(l, str(l)) for l in true_ids],
                        "preds": [id_to_label.get(p, str(p)) for p in pred_ids],
                    }
                )
    if sample_randomly:
        rng.shuffle(examples)
    selected = examples[:num_examples]
    run_dir.mkdir(parents=True, exist_ok=True)
    ex_path = run_dir / f"{run_id}_examples_ner.json"
    with ex_path.open("w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2)
    return [str(ex_path)]


def save_span_confusion(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    id_to_label: Dict[int, str],
    label_pad_id: int,
    run_dir: Path,
    run_id: str,
    o_tag_id: int | None = None,
    confidence_threshold: float = 0.0,
    min_span_len: int = 1,
    max_span_len: int | None = None,
) -> str:
    """Compute span-level confusion to highlight over/under-predicted labels."""
    model.eval()
    gold_counts: dict[str, int] = defaultdict(int)
    pred_counts: dict[str, int] = defaultdict(int)
    correct_counts: dict[str, int] = defaultdict(int)
    spurious_counts: dict[str, int] = defaultdict(int)
    missed_counts: dict[str, int] = defaultdict(int)
    label_confusions: dict[tuple[str, str], int] = defaultdict(int)

    with torch.no_grad():
        for tokens, labels, lengths in loader:
            tokens = tokens.to(device)
            labels = labels.to(device)
            lengths = lengths.to(device)
            logits = model(tokens, lengths)
            mask = labels != label_pad_id
            if getattr(model, "use_crf", False) and getattr(model, "crf", None) is not None:
                preds = model.decode(logits, mask=mask)
            else:
                preds = logits.argmax(dim=-1)
            if confidence_threshold > 0:
                preds = apply_confidence_threshold(logits, preds, mask, o_tag_id, confidence_threshold)
            for b in range(tokens.size(0)):
                seq_len = int(lengths[b].item())
                pred_seq = preds[b, :seq_len]
                gold_seq = labels[b, :seq_len]
                pred_spans = _extract_spans_from_ids(
                    pred_seq,
                    id_to_label,
                    label_pad_id,
                    min_span_len=min_span_len,
                    max_span_len=max_span_len,
                )
                gold_spans = _extract_spans_from_ids(
                    gold_seq,
                    id_to_label,
                    label_pad_id,
                    min_span_len=min_span_len,
                    max_span_len=max_span_len,
                )

                matched = pred_spans & gold_spans
                for _s, _e, label in gold_spans:
                    gold_counts[label] += 1
                for _s, _e, label in pred_spans:
                    pred_counts[label] += 1
                for _s, _e, label in matched:
                    correct_counts[label] += 1
                for _s, _e, label in pred_spans - matched:
                    spurious_counts[label] += 1
                for _s, _e, label in gold_spans - matched:
                    missed_counts[label] += 1

                gold_lookup = {(s[0], s[1]): s[2] for s in gold_spans}
                for span in pred_spans:
                    key = (span[0], span[1])
                    if key in gold_lookup and gold_lookup[key] != span[2]:
                        label_confusions[(gold_lookup[key], span[2])] += 1

    def _sorted_dict(d: dict) -> dict:
        return {k: v for k, v in sorted(d.items(), key=lambda kv: kv[1], reverse=True) if v > 0}

    confusions_sorted = [
        {"gold": g, "pred": p, "count": c}
        for (g, p), c in sorted(label_confusions.items(), key=lambda kv: kv[1], reverse=True)
        if c > 0
    ]
    diag = {
        "gold_counts": _sorted_dict(gold_counts),
        "pred_counts": _sorted_dict(pred_counts),
        "correct_counts": _sorted_dict(correct_counts),
        "spurious_counts": _sorted_dict(spurious_counts),
        "missed_counts": _sorted_dict(missed_counts),
        "label_confusions": confusions_sorted,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / f"{run_id}_span_confusion.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)
    return str(out_path)


def save_results(result: Dict) -> Path:
    dataset = result.get("dataset", "atis_mini")
    model = result.get("model", "bilstm_tagger")
    variant = result.get("variant")
    curriculum = result.get("curriculum")
    variant_dir = variant if not curriculum else f"{variant}_{curriculum}"
    run_id = result.get("run_id")
    seed = result.get("config", {}).get("training", {}).get("seed")
    if not run_id:
        suffix = f"{variant_dir}_ner" if variant_dir else "ner"
        run_id = make_run_id(seed, suffix=suffix)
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
    train_dataset,
    val_dataset,
    config: Dict,
    pad_id: int,
    label_pad_id: int,
    device: torch.device,
    model: torch.nn.Module | None = None,
    loss_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
):
    training_cfg = config.get("training", {})
    batch_size = auto_adjust_batch_size(training_cfg)
    if model is not None and loss_fn is not None:
        batch_size = _tune_batch_size_ner(
            model=model,
            dataset=train_dataset,
            training_cfg=training_cfg,
            device=device,
            loss_fn=loss_fn,
            pad_id=pad_id,
            label_pad_id=label_pad_id,
        )
    num_workers = training_cfg.get("num_workers", 0)

    collate = lambda batch: ner_collate(batch, pad_id, label_pad_id)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate,
    )
    return train_loader, val_loader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BiLSTM tagger on ATIS-mini")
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


def resolve_ner_variants(config: Dict) -> List[str]:
    """Return which variants to train; defaults to clean + noisy. Env override via MAESTRO_VARIANT_OVERRIDE."""
    env_override = os.environ.get("MAESTRO_VARIANT_OVERRIDE")
    if env_override:
        variants = [v.strip() for v in env_override.split(",") if v.strip()]
        if variants:
            return variants
    variants = config.get("experiment", {}).get("variants")
    if variants:
        return list(variants)
    return ["clean", "noisy"]


def train_variant(
    config: Dict, variant: str, curriculum: Optional[str] = None, curriculum_kwargs: Optional[Dict] = None
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training_cfg = config.get("training", {})
    set_seed(training_cfg.get("seed"))
    ner_conf_threshold = float(training_cfg.get("ner_confidence_threshold", 0.0))
    o_tag_weight_multiplier = float(training_cfg.get("o_tag_weight_multiplier", 0.3))
    label_smoothing = float(training_cfg.get("label_smoothing", 0.0))
    label_smoothing = max(0.0, min(label_smoothing, 0.99))
    use_focal_loss = bool(training_cfg.get("use_focal_loss", False))
    focal_gamma = float(training_cfg.get("focal_gamma", 2.0))
    min_entity_len = max(1, int(training_cfg.get("min_entity_length", 1)))
    max_entity_len_val = training_cfg.get("max_entity_length")
    max_entity_len = int(max_entity_len_val) if max_entity_len_val is not None else None
    dataset_name = config.get("dataset", {}).get("name", "atis_mini")
    model_name = config.get("model", {}).get("name", "bilstm_tagger")
    variant_dir = variant if not curriculum else f"{variant}_{curriculum}"
    suffix = f"{variant_dir}_ner" if variant_dir else "ner"
    run_id = make_run_id(training_cfg.get("seed"), suffix=suffix)
    results_root = Path("results") / ("curriculum" if curriculum else "")
    run_dir = results_root / dataset_name / model_name / variant_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    label_pad_id = config.get("dataset", {}).get("label_pad_id", -100)

    train_dataset, val_dataset = get_dataset(config, variant=variant)
    dataset_cfg = config.setdefault("dataset", {})
    dataset_cfg["vocab_size"] = getattr(train_dataset, "vocab_size", dataset_cfg.get("vocab_size"))
    dataset_cfg["num_tags"] = getattr(train_dataset, "num_tags", dataset_cfg.get("num_tags"))
    dataset_cfg["padding_idx"] = getattr(train_dataset, "pad_id", dataset_cfg.get("padding_idx", 0))
    pad_id = dataset_cfg["padding_idx"]

    o_tag_id = None
    label_to_id = getattr(train_dataset, "label_to_id", None)
    if isinstance(label_to_id, dict):
        o_tag_id = label_to_id.get("O")

    model = get_model(config).to(device)
    use_crf = getattr(model, "use_crf", False) and getattr(model, "crf", None) is not None

    num_tags = dataset_cfg["num_tags"]
    class_weights = compute_ner_class_weights(
        train_dataset,
        num_tags,
        o_tag_id,
        o_tag_weight_multiplier=o_tag_weight_multiplier,
    ).to(device)

    lr = training_cfg.get("learning_rate", 1e-3)
    weight_decay = training_cfg.get("weight_decay", 0.0)
    optimizer_name = training_cfg.get("optimizer", "adam").lower()
    if optimizer_name == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    elif optimizer_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    def loss_fn(emissions: torch.Tensor, labels: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        mask = labels != label_pad_id
        if use_crf:
            labels_for_crf = labels.masked_fill(~mask, 0)
            log_likelihood = model.crf(emissions, labels_for_crf, mask=mask, reduction="token_mean")
            crf_loss = -log_likelihood
            if label_smoothing > 0:
                smoothing_loss = crf_label_smoothing_loss(emissions, labels_for_crf, mask, label_smoothing)
                return (1 - label_smoothing) * crf_loss + label_smoothing * smoothing_loss
            return crf_loss
        if use_focal_loss:
            return token_focal_loss(
                emissions,
                labels,
                gamma=focal_gamma,
                weight=class_weights,
                ignore_index=label_pad_id,
            )
        B, T, C = emissions.shape
        return F.cross_entropy(
            emissions.view(B * T, C),
            labels.view(B * T),
            weight=class_weights,
            ignore_index=label_pad_id,
        )

    train_loader, val_loader = build_dataloaders(
        train_dataset,
        val_dataset,
        config=config,
        pad_id=pad_id,
        label_pad_id=label_pad_id,
        device=device,
        model=model,
        loss_fn=loss_fn,
    )

    num_epochs = training_cfg.get("num_epochs", 5)
    history = []
    best_span_f1 = 0.0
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
            base_lr=training_cfg.get("learning_rate", 1e-3),
            **(curriculum_kwargs or {}),
        )
        print(f"Using curriculum: {curriculum}")

    prev_segment_metrics: Optional[SegmentMetrics] = None
    last_difficulty_metrics = None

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
                batch_size=training_cfg.get("batch_size", 32),
                weights=weights_dict,
                shuffle=True,
                num_workers=training_cfg.get("num_workers", 0),
                pin_memory=device.type == "cuda",
                seed=training_cfg.get("seed"),
                collate_fn=lambda batch: ner_collate(batch, pad_id, label_pad_id),
            )
        else:
            train_loader_epoch = train_loader

        train_stats = run_epoch(
            model,
            train_loader_epoch,
            optimizer,
            device=device,
            loss_fn=loss_fn,
            label_pad_id=label_pad_id,
            id_to_label=train_dataset.label_to_id_inv,
            o_tag_id=o_tag_id,
            confidence_threshold=ner_conf_threshold,
            min_span_len=min_entity_len,
            max_span_len=max_entity_len,
        )
        val_stats = run_epoch(
            model,
            val_loader,
            optimizer=None,
            device=device,
            loss_fn=loss_fn,
            label_pad_id=label_pad_id,
            id_to_label=train_dataset.label_to_id_inv,
            o_tag_id=o_tag_id,
            confidence_threshold=ner_conf_threshold,
            min_span_len=min_entity_len,
            max_span_len=max_entity_len,
        )
        best_span_f1 = max(best_span_f1, val_stats["span_f1"])

        if scheduler is not None and getattr(train_dataset, "difficulties", None):
            difficulty_metrics_epoch = evaluate_ner_by_difficulty(
                model=model,
                dataset=train_dataset,
                device=device,
                pad_id=pad_id,
                label_pad_id=label_pad_id,
                batch_size=training_cfg.get("batch_size", 32),
                num_workers=training_cfg.get("num_workers", 0),
                id_to_label=train_dataset.label_to_id_inv,
                o_tag_id=o_tag_id,
                confidence_threshold=ner_conf_threshold,
                min_span_len=min_entity_len,
                max_span_len=max_entity_len,
            )
            last_difficulty_metrics = difficulty_metrics_epoch
            per_scores = difficulty_metrics_epoch.get("per_difficulty_span_f1") if difficulty_metrics_epoch else {}
            prev_segment_metrics = SegmentMetrics(
                per_dataset_score=per_scores or {},
                macro_score=val_stats["span_f1"],
                segment_idx=epoch - 1,
            )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_stats["loss"],
                "val_loss": val_stats["loss"],
                "val_token_acc": val_stats["token_acc"],
                "val_macro_f1": val_stats.get("macro_f1"),
                "val_micro_f1": val_stats.get("micro_f1"),
                "val_span_precision": val_stats["span_precision"],
                "val_span_recall": val_stats["span_recall"],
                "val_span_f1": val_stats["span_f1"],
            }
        )
        print(
            f"train_loss={train_stats['loss']:.4f} "
            f"val_loss={val_stats['loss']:.4f} "
            f"val_token_acc={val_stats['token_acc']:.4f} "
            f"val_span_f1={val_stats['span_f1']:.4f} "
            f"val_span_p={val_stats['span_precision']:.4f} "
            f"val_span_r={val_stats['span_recall']:.4f}"
        )

    id_to_token = {v: k for k, v in train_dataset.token_to_id.items()}
    id_to_label = train_dataset.label_to_id_inv
    example_paths = save_ner_examples(
        model=model,
        loader=val_loader,
        device=device,
        id_to_token=id_to_token,
        id_to_label=id_to_label,
        run_dir=run_dir,
        run_id=run_id,
        num_examples=training_cfg.get("num_eval_examples", 20),
        sample_randomly=True,
        seed=training_cfg.get("seed"),
        o_tag_id=o_tag_id,
        confidence_threshold=ner_conf_threshold,
    )
    history_plot_path = save_history_plots(history, run_dir, run_id)
    if history_plot_path is not None:
        example_paths.append(history_plot_path)
    confusion_path = save_span_confusion(
        model=model,
        loader=val_loader,
        device=device,
        id_to_label=id_to_label,
        label_pad_id=label_pad_id,
        run_dir=run_dir,
        run_id=run_id,
        o_tag_id=o_tag_id,
        confidence_threshold=ner_conf_threshold,
        min_span_len=min_entity_len,
        max_span_len=max_entity_len,
    )
    example_paths.append(confusion_path)

    difficulty_metrics = last_difficulty_metrics
    if difficulty_metrics is None and getattr(train_dataset, "difficulties", None):
        difficulty_metrics = evaluate_ner_by_difficulty(
            model=model,
            dataset=train_dataset,
            device=device,
            pad_id=pad_id,
            label_pad_id=label_pad_id,
            batch_size=training_cfg.get("batch_size", 32),
            num_workers=training_cfg.get("num_workers", 0),
            id_to_label=id_to_label,
            o_tag_id=o_tag_id,
            confidence_threshold=ner_conf_threshold,
            min_span_len=min_entity_len,
            max_span_len=max_entity_len,
        )

    result = {
        "dataset": dataset_name,
        "model": model_name,
        "variant": variant,
        "curriculum": curriculum,
        "final_val_loss": history[-1]["val_loss"] if history else None,
        "final_val_token_acc": history[-1]["val_token_acc"] if history else None,
        "final_val_macro_f1": history[-1].get("val_macro_f1") if history else None,
        "final_val_micro_f1": history[-1].get("val_micro_f1") if history else None,
        "final_span_precision": history[-1]["val_span_precision"] if history else None,
        "final_span_recall": history[-1]["val_span_recall"] if history else None,
        "final_span_f1": history[-1]["val_span_f1"] if history else None,
        "history": history,
        "curriculum_history": curriculum_history if scheduler else None,
        "config": config,
        "epochs": num_epochs,
        "metric_name": "span_f1",
        "final_metric": history[-1]["val_span_f1"] if history else None,
        "best_metric": best_span_f1,
        "run_id": run_id,
        "example_paths": example_paths,
        "difficulty_accuracies": difficulty_metrics["per_difficulty_span_f1"] if difficulty_metrics else None,
        "difficulty_token_acc": difficulty_metrics["per_difficulty_token_acc"] if difficulty_metrics else None,
        "difficulty_macro_accuracy": difficulty_metrics["macro_accuracy"] if difficulty_metrics else None,
        "difficulty_macro_span_f1": difficulty_metrics["macro_span_f1"] if difficulty_metrics else None,
    }
    out_path = save_results(result)
    print(f"[{variant}] Saved NER results to {out_path}")
    return result


def main():
    args = parse_args()
    config = load_config(args.config)
    curriculum_kwargs = load_curriculum_kwargs(args.curriculum_config)
    variants = resolve_ner_variants(config)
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
