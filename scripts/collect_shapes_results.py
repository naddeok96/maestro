"""Aggregate synthetic shapes detection results."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_results(results_dir: Path) -> pd.DataFrame:
    rows = []
    for path in results_dir.rglob("*.json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        dataset = data.get("dataset", "")
        if not str(dataset).startswith("shapes"):
            continue
        rows.append(
            {
                "dataset": dataset,
                "model": data.get("model"),
                "final_loss": data.get("final_loss"),
                "final_cls_acc": data.get("final_cls_acc"),
                "final_mean_iou": data.get("final_mean_iou"),
                "final_map50": data.get("final_map50"),
                "path": str(path),
            }
        )
    return pd.DataFrame(rows)


def main():
    results_dir = Path("results")
    df = load_results(results_dir)
    if df.empty:
        print("No shapes detection result files found under results/")
        return
    summary_path = results_dir / "shapes_summary.csv"
    df.to_csv(summary_path, index=False)
    display_cols = [
        "dataset",
        "model",
        "final_loss",
        "final_cls_acc",
        "final_mean_iou",
        "final_map50",
        "path",
    ]
    print(df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved shapes summary to {summary_path}")


if __name__ == "__main__":
    main()
