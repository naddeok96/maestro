"""Aggregate result JSON files into a summary table."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_results(results_dir: Path) -> pd.DataFrame:
    rows = []
    for path in results_dir.rglob("*.json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        rows.append(
            {
                "dataset": data.get("dataset"),
                "model": data.get("model"),
                "variant": data.get("variant", "unknown"),
                "final_val_accuracy": data.get("final_val_accuracy"),
                "best_val_accuracy": data.get("best_val_accuracy"),
                "acc_easy": data.get("difficulty_accuracies", {}).get("easy") if data.get("difficulty_accuracies") else None,
                "acc_medium": data.get("difficulty_accuracies", {}).get("medium") if data.get("difficulty_accuracies") else None,
                "acc_hard": data.get("difficulty_accuracies", {}).get("hard") if data.get("difficulty_accuracies") else None,
                "acc_macro": data.get("difficulty_macro_accuracy"),
                "path": str(path),
            }
        )
    return pd.DataFrame(rows)


def main():
    results_dir = Path("results")
    df = load_results(results_dir)
    if df.empty:
        print("No result files found under results/")
        return
    summary_path = results_dir / "summary.csv"
    df.to_csv(summary_path, index=False)
    display_cols = [
        "dataset",
        "model",
        "variant",
        "final_val_accuracy",
        "best_val_accuracy",
        "acc_easy",
        "acc_medium",
        "acc_hard",
        "acc_macro",
        "path",
    ]
    print(df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()
