"""Aggregate curriculum learning experiment results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd


def _load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_curriculum_results(results_dir: Path) -> pd.DataFrame:
    """Collect all curriculum experiment results."""
    rows: List[Dict] = []
    seen_paths: Set[str] = set()
    search_paths = [results_dir / "curriculum", results_dir]
    for search_root in search_paths:
        if not search_root.exists():
            continue
        for path in search_root.rglob("*.json"):
            resolved_path = str(path.resolve())
            if resolved_path in seen_paths:
                continue
            try:
                data = _load_json(path)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue
            curriculum = data.get("curriculum")
            variant = data.get("variant", "")
            # Also collect standard (no-curriculum) baselines for comparison.
            if curriculum is None:
                if variant == "clean":
                    continue
                curriculum = "standard"
            if variant == "clean":
                continue
            dataset = data.get("dataset", "")
            model = data.get("model", "")
            if not dataset or not model:
                continue
            task = "classification"
            metric_name = data.get("metric_name", "accuracy")
            if str(dataset).startswith("shapes"):
                task = "detection"
                if not metric_name or metric_name == "accuracy":
                    metric_name = "map50"
            elif metric_name == "span_f1" or "final_span_f1" in data:
                task = "ner"
                if not metric_name or metric_name == "accuracy":
                    metric_name = "span_f1"
            elif "final_val_token_acc" in data:
                task = "ner"
                if not metric_name or metric_name == "accuracy":
                    metric_name = "token_acc"

            final_metric = data.get("final_metric")
            best_metric = data.get("best_metric")
            if final_metric is None:
                if metric_name == "map50":
                    final_metric = data.get("final_map50")
                elif metric_name == "span_f1":
                    final_metric = data.get("final_span_f1")
                elif metric_name == "token_acc":
                    final_metric = data.get("final_val_token_acc")
                else:
                    final_metric = data.get("final_val_accuracy")
            if best_metric is None:
                if metric_name == "map50":
                    best_metric = data.get("best_map50", final_metric)
                elif metric_name == "span_f1":
                    best_metric = data.get("best_span_f1", final_metric)
                elif metric_name == "token_acc":
                    best_metric = data.get("best_val_token_acc", final_metric)
                else:
                    best_metric = data.get("best_val_accuracy", final_metric)

            acc_easy = None
            acc_medium = None
            acc_hard = None
            acc_macro = data.get("difficulty_macro_accuracy")
            if data.get("difficulty_accuracies"):
                acc_easy = data["difficulty_accuracies"].get("easy")
                acc_medium = data["difficulty_accuracies"].get("medium")
                acc_hard = data["difficulty_accuracies"].get("hard")
            if metric_name == "span_f1" and data.get("difficulty_macro_span_f1") is not None:
                acc_macro = data["difficulty_macro_span_f1"]
            if acc_macro is None and all(x is not None for x in [acc_easy, acc_medium, acc_hard]):
                acc_macro = (acc_easy + acc_medium + acc_hard) / 3

            num_epochs = data.get("epochs") or len(data.get("history", []))

            if final_metric is None and best_metric is None:
                continue
            if final_metric is None:
                final_metric = best_metric
            if best_metric is None:
                best_metric = final_metric

            seed = data.get("seed")
            if seed is None:
                seed = data.get("config", {}).get("training", {}).get("seed")

            row = {
                "dataset": dataset,
                "model": model,
                "variant": variant,
                "curriculum": curriculum,
                "curriculum_family": data.get("curriculum_family", curriculum),
                "task": task,
                "metric_name": metric_name,
                "final_metric": final_metric,
                "best_metric": best_metric,
                "acc_easy": acc_easy,
                "acc_medium": acc_medium,
                "acc_hard": acc_hard,
                "acc_macro": acc_macro,
                "num_epochs": num_epochs,
                "seed": seed,
                "eval_profile": data.get("eval_profile"),
                "maestro_action_mode": data.get("maestro_action_mode"),
                "maestro_action_seed": data.get("maestro_action_seed"),
                "policy_path": data.get("policy_path"),
                "policy_step": data.get("policy_step"),
                "policy_episodes_used": data.get("policy_episodes_used"),
                "policy_update_index": data.get("policy_update_index"),
                "path": str(path),
            }
            rows.append(row)
            seen_paths.add(resolved_path)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Collect curriculum experiment results.")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="If set, only write summary CSV without printing tables.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Root directory containing curriculum results.",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Optional path for the summary CSV.",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    df = collect_curriculum_results(results_dir)
    if df.empty:
        if not args.quiet:
            print("No curriculum experiment results found.")
            print("Expected results in:")
            print("  - results/curriculum/<dataset>/<model>/noisy_<curriculum>/")
            print("  - results/<dataset>/<model>/noisy_<curriculum>/")
        return

    summary_path = Path(args.output_csv) if args.output_csv else results_dir / "curriculum_summary.csv"
    df.to_csv(summary_path, index=False)

    if args.quiet:
        return

    print("\n" + "=" * 80)
    print("CURRICULUM LEARNING RESULTS SUMMARY")
    print("=" * 80)
    summary_cols = [
        "dataset",
        "model",
        "curriculum",
        "task",
        "metric_name",
        "final_metric",
        "best_metric",
        "acc_easy",
        "acc_medium",
        "acc_hard",
        "acc_macro",
    ]
    print(df[summary_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    for task in df["task"].unique():
        task_df = df[df["task"] == task]
        if task_df.empty:
            continue
        print(f"\n{'=' * 80}")
        print(f"{task.upper()} TASK SUMMARY")
        print("=" * 80)
        task_df_valid = task_df.dropna(subset=["acc_macro"])
        if task_df_valid.empty:
            continue

        pivot = task_df_valid.pivot_table(
            index=["dataset", "model"],
            columns="curriculum",
            values="acc_macro",
            aggfunc="mean",
        )
        if not pivot.empty:
            print("\nMacro Accuracy by Curriculum:")
            print(pivot.to_string(float_format=lambda x: f"{x:.4f}"))

        best_per_config = task_df_valid.loc[
            task_df_valid.groupby(["dataset", "model"])["acc_macro"].idxmax()
        ][["dataset", "model", "curriculum", "acc_macro"]]
        if not best_per_config.empty:
            print("\nBest Curriculum per Dataset/Model:")
            print(best_per_config.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\n{'=' * 80}")
    print(f"Full results saved to: {summary_path}")
    print(f"Total experiments: {len(df)}")
    print(f"Datasets: {sorted(df['dataset'].unique())}")
    print(f"Curriculums: {sorted(df['curriculum'].unique())}")
    print("=" * 80)


if __name__ == "__main__":
    main()
