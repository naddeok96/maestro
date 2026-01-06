"""Aggregate curriculum results, compute stats, and generate plots."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import matplotlib.pyplot as plt

from collect_curriculum_results import collect_curriculum_results


def _rankdata(values: List[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def wilcoxon_signed_rank(x: List[float], y: List[float]) -> Dict[str, float]:
    diffs = [a - b for a, b in zip(x, y)]
    diffs = [d for d in diffs if abs(d) > 0]
    n = len(diffs)
    if n == 0:
        return {"n": 0, "w_pos": 0.0, "w_neg": 0.0, "p_value": 1.0, "effect_r": 0.0}
    abs_diffs = [abs(d) for d in diffs]
    ranks = _rankdata(abs_diffs)
    w_pos = sum(r for r, d in zip(ranks, diffs) if d > 0)
    w_neg = sum(r for r, d in zip(ranks, diffs) if d < 0)
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0
    if var <= 0:
        z = 0.0
    else:
        direction = 1.0 if w_pos >= mean else -1.0
        z = (w_pos - mean - 0.5 * direction) / math.sqrt(var)
    p_value = 2.0 * (1.0 - _norm_cdf(abs(z)))
    denom = n * (n + 1) / 2.0
    effect_r = (w_pos - w_neg) / denom if denom > 0 else 0.0
    return {
        "n": n,
        "w_pos": w_pos,
        "w_neg": w_neg,
        "p_value": p_value,
        "effect_r": effect_r,
    }


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adjusted = [0.0] * m
    for rank, (idx, pval) in enumerate(indexed):
        adj = min((m - rank) * pval, 1.0)
        adjusted[idx] = adj
    return adjusted


def plot_bar(
    df: pd.DataFrame,
    metric_col: str,
    out_path: Path,
    title: str,
    highlight: str,
) -> None:
    grouped = df.groupby("curriculum")[metric_col].agg(["mean", "std"]).sort_values("mean", ascending=False)
    if grouped.empty:
        return
    labels = grouped.index.tolist()
    means = grouped["mean"].tolist()
    stds = grouped["std"].fillna(0.0).tolist()
    colors = ["#4C78A8" if c != highlight else "#F58518" for c in labels]

    plt.figure(figsize=(max(6, len(labels) * 0.7), 4))
    plt.bar(labels, means, yerr=stds, capsize=3, color=colors)
    plt.title(title)
    plt.ylabel(metric_col)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze curriculum results and plot summaries.")
    parser.add_argument("--results-dir", type=str, default="curriculum_results", help="Results root to scan")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for stats/plots")
    parser.add_argument("--maestro-name", type=str, default="maestro", help="Curriculum label for MAESTRO")
    parser.add_argument("--test-metric", type=str, default="acc_macro", help="Metric for Wilcoxon tests")
    parser.add_argument("--write-summary", action="store_true", help="Write per-run summary CSV")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir) if args.out_dir else results_dir
    df = collect_curriculum_results(results_dir)
    if df.empty:
        print("No results found.")
        return

    if args.write_summary:
        summary_path = out_dir / "curriculum_summary.csv"
        df.to_csv(summary_path, index=False)
        print(f"Wrote summary CSV to {summary_path}")

    stats_cols = ["dataset", "model", "curriculum", "task", "metric_name"]
    stats = df.groupby(stats_cols).agg(
        n=("final_metric", "count"),
        mean_final=("final_metric", "mean"),
        std_final=("final_metric", "std"),
        mean_macro=("acc_macro", "mean"),
        std_macro=("acc_macro", "std"),
    )
    stats_path = out_dir / "curriculum_summary_stats.csv"
    stats.reset_index().to_csv(stats_path, index=False)
    print(f"Wrote stats CSV to {stats_path}")

    test_metric = args.test_metric
    if test_metric not in df.columns:
        test_metric = "final_metric"

    results: List[Dict[str, object]] = []
    for (dataset, model, metric_name), group_df in df.groupby(["dataset", "model", "metric_name"]):
        maestro_df = group_df[group_df["curriculum"] == args.maestro_name]
        if maestro_df.empty:
            continue
        for curriculum in sorted(set(group_df["curriculum"]) - {args.maestro_name}):
            other_df = group_df[group_df["curriculum"] == curriculum]
            merged = maestro_df.merge(other_df, on=["seed"], suffixes=("_m", "_b"))
            if merged.empty:
                continue
            x = merged[f"{test_metric}_m"].astype(float).tolist()
            y = merged[f"{test_metric}_b"].astype(float).tolist()
            stats_res = wilcoxon_signed_rank(x, y)
            diffs = [a - b for a, b in zip(x, y)]
            wins = sum(1 for d in diffs if d > 0)
            results.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "metric_name": metric_name,
                    "baseline_curriculum": curriculum,
                    "n": stats_res["n"],
                    "w_pos": stats_res["w_pos"],
                    "w_neg": stats_res["w_neg"],
                    "p_value": stats_res["p_value"],
                    "effect_r": stats_res["effect_r"],
                    "mean_diff": sum(diffs) / len(diffs),
                    "median_diff": float(pd.Series(diffs).median()),
                    "win_rate": wins / len(diffs),
                }
            )

    if results:
        results_df = pd.DataFrame(results)
        for key, sub_df in results_df.groupby(["dataset", "model", "metric_name"]):
            pvals = sub_df["p_value"].tolist()
            adj = holm_bonferroni(pvals)
            results_df.loc[sub_df.index, "p_value_holm"] = adj
        wilcoxon_path = out_dir / "wilcoxon_vs_maestro.csv"
        results_df.to_csv(wilcoxon_path, index=False)
        print(f"Wrote Wilcoxon results to {wilcoxon_path}")

    plots_dir = out_dir / "plots"
    for (dataset, model, metric_name), group_df in df.groupby(["dataset", "model", "metric_name"]):
        if "final_metric" in group_df:
            plot_bar(
                group_df,
                "final_metric",
                plots_dir / f"{dataset}_{model}_{metric_name}_final_metric.png",
                f"{dataset} {model} ({metric_name}) - final",
                args.maestro_name,
            )
        if group_df["acc_macro"].notna().any():
            plot_bar(
                group_df.dropna(subset=["acc_macro"]),
                "acc_macro",
                plots_dir / f"{dataset}_{model}_{metric_name}_macro.png",
                f"{dataset} {model} ({metric_name}) - macro",
                args.maestro_name,
            )


if __name__ == "__main__":
    main()
