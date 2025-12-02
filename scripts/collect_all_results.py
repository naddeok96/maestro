"""Aggregate all experiment results (classification, detection, NER) into one table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd


def _load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_all(results_dir: Path) -> pd.DataFrame:
    rows: List[Dict] = []
    for path in results_dir.rglob("*.json"):
        data = _load_json(path)
        # Skip non-result artifacts (e.g., saved example JSON lists).
        if not isinstance(data, dict):
            continue
        dataset = data.get("dataset", "")
        if dataset == "shapes_occluded":
            # Drop occluded variant from aggregate results.
            continue
        model = data.get("model", "")
        variant = data.get("variant") or ""

        metric_name = data.get("metric_name")
        if not metric_name:
            if data.get("final_map50") is not None:
                metric_name = "map50"
            elif data.get("final_val_token_acc") is not None:
                metric_name = "token_acc"
            else:
                metric_name = "accuracy"

        final_metric = data.get("final_metric")
        best_metric = data.get("best_metric")
        if final_metric is None:
            if metric_name == "map50":
                final_metric = data.get("final_map50")
            elif metric_name == "token_acc":
                final_metric = data.get("final_val_token_acc")
            else:
                final_metric = data.get("final_val_accuracy")
        if best_metric is None:
            if metric_name == "map50":
                best_metric = data.get("best_map50") or data.get("final_map50")
            elif metric_name == "token_acc":
                best_metric = data.get("best_val_token_acc") or data.get("final_val_token_acc")
            else:
                best_metric = data.get("best_val_accuracy")

        row = {
            "dataset": dataset,
            "model": model,
            "variant": variant,
            "task": "classification",
            "metric_name": metric_name,
            "final_metric": final_metric,
            "best_metric": best_metric,
            "final_val_accuracy": data.get("final_val_accuracy"),
            "best_val_accuracy": data.get("best_val_accuracy"),
            "acc_easy": None,
            "acc_medium": None,
            "acc_hard": None,
            "acc_macro": data.get("difficulty_macro_accuracy"),
            "final_loss": data.get("final_loss") or data.get("final_val_loss"),
            "final_cls_acc": data.get("final_cls_acc"),
            "final_mean_iou": data.get("final_mean_iou"),
            "final_map50": data.get("final_map50"),
            "final_val_token_acc": data.get("final_val_token_acc"),
            "final_span_precision": data.get("final_span_precision"),
            "final_span_recall": data.get("final_span_recall"),
            "final_span_f1": data.get("final_span_f1"),
            "examples": ";".join(data.get("example_paths", [])) if isinstance(data.get("example_paths"), list) else data.get("example_paths"),
            "path": str(path),
        }

        if data.get("difficulty_accuracies"):
            row["acc_easy"] = data["difficulty_accuracies"].get("easy")
            row["acc_medium"] = data["difficulty_accuracies"].get("medium")
            row["acc_hard"] = data["difficulty_accuracies"].get("hard")
        if metric_name == "span_f1" and data.get("difficulty_macro_span_f1") is not None:
            row["acc_macro"] = data["difficulty_macro_span_f1"]
        if row["acc_macro"] is None and all(row.get(k) is not None for k in ("acc_easy", "acc_medium", "acc_hard")):
            row["acc_macro"] = sum([row["acc_easy"], row["acc_medium"], row["acc_hard"]]) / 3

        is_clean = str(variant).lower() == "clean"
        if is_clean:
            row["acc_easy"] = None
            row["acc_medium"] = None
            row["acc_hard"] = None
            row["acc_macro"] = None
        else:
            has_all_none = all(row.get(k) is None for k in ("acc_easy", "acc_medium", "acc_hard"))
            if has_all_none:
                metric_value = None
                if metric_name == "token_acc":
                    metric_value = row.get("final_val_token_acc") or row.get("final_metric")
                elif metric_name == "map50":
                    metric_value = row.get("final_map50") or row.get("final_metric")
                else:
                    metric_value = row.get("final_val_accuracy") or row.get("final_metric")
                if metric_value is not None:
                    row["acc_easy"] = row["acc_medium"] = row["acc_hard"] = metric_value
                    row["acc_macro"] = metric_value
            if row["acc_macro"] is None and all(row.get(k) is not None for k in ("acc_easy", "acc_medium", "acc_hard")):
                row["acc_macro"] = sum([row["acc_easy"], row["acc_medium"], row["acc_hard"]]) / 3

        # Heuristic task tagging
        if str(dataset).startswith("shapes"):
            row["task"] = "detection"
        elif metric_name == "span_f1" or "final_span_f1" in data:
            row["task"] = "ner"
        elif "final_val_token_acc" in data:
            row["task"] = "ner"
        else:
            row["task"] = "classification"
        rows.append(row)

    return pd.DataFrame(rows)


def main():
    results_dir = Path("results")
    df = collect_all(results_dir)
    if df.empty:
        print("No result files found under results/")
        return

    shared_cols = [
        "dataset",
        "model",
        "variant",
        "task",
        "metric_name",
        "final_metric",
        "best_metric",
        "acc_easy",
        "acc_medium",
        "acc_hard",
        "acc_macro",
        "examples",
        "path",
    ]
    summary_path = results_dir / "all_summary.csv"
    df[shared_cols].to_csv(summary_path, index=False)

    task_columns = {
        "classification": shared_cols
        + [
            "final_val_accuracy",
            "best_val_accuracy",
            "final_loss",
        ],
        "detection": shared_cols
        + [
            "final_loss",
            "final_cls_acc",
            "final_mean_iou",
            "final_map50",
        ],
        "ner": shared_cols
        + [
            "final_val_token_acc",
            "final_span_precision",
            "final_span_recall",
            "final_span_f1",
            "final_loss",
        ],
    }

    saved_task_paths = []
    for task, columns in task_columns.items():
        task_df = df[df["task"] == task]
        if task_df.empty:
            continue
        task_dir = results_dir / task
        task_dir.mkdir(parents=True, exist_ok=True)
        task_path = task_dir / "full_summary.csv"
        task_df[columns].to_csv(task_path, index=False)
        saved_task_paths.append(task_path)

    print(df[shared_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved shared summary to {summary_path}")
    for path in saved_task_paths:
        print(f"Saved {path.parent.name} summary to {path}")


if __name__ == "__main__":
    main()
