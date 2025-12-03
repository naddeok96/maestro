"""Combine all curriculum histories under a results directory into one text file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def iter_curriculum_files(results_dir: Path) -> Iterable[Tuple[Path, Dict]]:
    """Yield (path, data) for JSON files that contain a curriculum history."""
    for path in results_dir.rglob("*.json"):
        try:
            data = load_json(path)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        history = data.get("curriculum_history")
        if not history:
            continue
        yield path, data


def extract_accuracy_metric(data: Dict) -> Tuple[str | None, float | None]:
    """Return a representative accuracy metric (label, value) if available."""
    accuracy_keys = [
        "best_val_accuracy",
        "final_val_accuracy",
        "best_det_acc",
        "final_det_acc",
        "final_cls_acc",
        "final_val_token_acc",
        "difficulty_macro_accuracy",
    ]
    for key in accuracy_keys:
        value = data.get(key)
        if isinstance(value, (int, float)):
            return key, value

    metric_name = data.get("metric_name")
    if metric_name and "acc" in metric_name.lower():
        for key in ("best_metric", "final_metric"):
            value = data.get(key)
            if isinstance(value, (int, float)):
                return f"{metric_name} ({key})", value

    return None, None


def extract_metric_history(data: Dict) -> Tuple[str | None, List[Dict]]:
    """Extract per-epoch values for the primary metric, if present."""
    history = data.get("history")
    if not isinstance(history, list):
        return None, []

    metric_name = (data.get("metric_name") or "").lower()
    metric_key_candidates: List[str] = []

    named_candidates = {
        "accuracy": ["val_acc", "val_accuracy", "val_det_acc", "val_cls_acc", "val_token_acc"],
        "map50": ["val_map50"],
        "span_f1": ["val_span_f1"],
        "macro_f1": ["val_macro_f1"],
        "micro_f1": ["val_micro_f1"],
    }
    metric_key_candidates.extend(named_candidates.get(metric_name, []))

    if "acc" in metric_name:
        metric_key_candidates.extend(["val_acc", "val_accuracy", "val_det_acc", "val_cls_acc", "val_token_acc"])
    if "f1" in metric_name:
        metric_key_candidates.extend(["val_span_f1", "val_macro_f1", "val_micro_f1"])
    if metric_name:
        metric_key_candidates.append(f"val_{metric_name}")

    # Fallback: grab any validation accuracy-like key seen in the first history entry.
    first_entry = next((h for h in history if isinstance(h, dict)), {})
    metric_key_candidates.extend(
        [
            key
            for key in first_entry
            if isinstance(key, str) and "val" in key and "acc" in key and key not in metric_key_candidates
        ]
    )

    seen = set()
    ordered_candidates = []
    for key in metric_key_candidates:
        if key in seen or not key:
            continue
        seen.add(key)
        ordered_candidates.append(key)

    metric_key = None
    for key in ordered_candidates:
        if any(isinstance(h.get(key), (int, float)) for h in history if isinstance(h, dict)):
            metric_key = key
            break

    if not metric_key:
        return None, []

    metric_history: List[Dict] = []
    for entry in history:
        if not isinstance(entry, dict):
            continue
        value = entry.get(metric_key)
        if not isinstance(value, (int, float)):
            continue
        metric_history.append({"epoch": entry.get("epoch"), metric_key: value})

    return metric_key, metric_history


def extract_mixture_history(data: Dict) -> List[Dict]:
    """Extract per-epoch curriculum mixtures from curriculum_history."""
    curriculum_history = data.get("curriculum_history")
    if not isinstance(curriculum_history, list):
        return []

    mixtures: List[Dict] = []
    for entry in curriculum_history:
        if not isinstance(entry, dict):
            continue
        weights = entry.get("weights")
        if not isinstance(weights, dict):
            continue
        mixtures.append({"epoch": entry.get("epoch"), "weights": weights})
    return mixtures


def format_history_block(path: Path, data: Dict, root: Path) -> str:
    """Return a readable block of text for a single curriculum history."""
    run_id = data.get("run_id") or path.stem
    dataset = data.get("dataset", "unknown")
    model = data.get("model", "unknown")
    curriculum = data.get("curriculum", "unknown")
    variant = data.get("variant", "unknown")
    metric_name = data.get("metric_name", "unknown")
    accuracy_label, accuracy_value = extract_accuracy_metric(data)
    metric_history_key, metric_history = extract_metric_history(data)
    mixture_history = extract_mixture_history(data)
    history_text = json.dumps(data.get("curriculum_history", []), ensure_ascii=True, indent=2)

    try:
        rel_path = path.relative_to(root)
    except ValueError:
        rel_path = path

    block_lines: List[str] = [
        "=" * 80,
        f"run_id: {run_id}",
        f"path: {rel_path}",
        f"dataset: {dataset}",
        f"model: {model}",
        f"variant: {variant}",
        f"curriculum: {curriculum}",
    ]
    if metric_name:
        block_lines.append(f"metric_name: {metric_name}")
    if accuracy_value is not None:
        block_lines.append(f"accuracy ({accuracy_label}): {accuracy_value}")
    elif metric_name and data.get("final_metric") is not None:
        block_lines.append(f"{metric_name}: {data.get('final_metric')}")

    if metric_history:
        block_lines.append(f"metric_history ({metric_history_key}):")
        block_lines.append(json.dumps(metric_history, ensure_ascii=True, indent=2))
    if mixture_history:
        block_lines.append("mixture_history (weights):")
        block_lines.append(json.dumps(mixture_history, ensure_ascii=True, indent=2))

    block_lines.extend(
        [
            "curriculum_history:",
            history_text,
        ]
    )
    return "\n".join(block_lines)


def combine_histories(results_dir: Path, output_path: Path) -> int:
    histories = list(iter_curriculum_files(results_dir))
    if not histories:
        return 0

    blocks = [
        format_history_block(path, data, results_dir)
        for path, data in sorted(histories, key=lambda item: str(item[0]))
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return len(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combine curriculum histories into a single text file."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Root directory containing curriculum experiment outputs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/all_curriculum_histories.txt"),
        help="Where to write the combined text file.",
    )
    args = parser.parse_args()

    count = combine_histories(args.results_dir, args.output)
    if count == 0:
        print(f"No curriculum histories found under {args.results_dir}.")
    else:
        print(f"Wrote {count} curriculum histories to {args.output}")


if __name__ == "__main__":
    main()
