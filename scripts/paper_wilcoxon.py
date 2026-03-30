"""Run exact Wilcoxon signed-rank tests for the paper dataset-level summary."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import median


def _rankdata(values: list[float]) -> list[float]:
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


def exact_wilcoxon_signed_rank(
    x: list[float], y: list[float], alternative: str = "greater"
) -> dict[str, float]:
    diffs = [a - b for a, b in zip(x, y)]
    diffs = [d for d in diffs if abs(d) > 1e-15]
    n = len(diffs)
    if n == 0:
        return {
            "n": 0,
            "w_pos": 0.0,
            "w_neg": 0.0,
            "p_value": 1.0,
            "mean_diff": 0.0,
            "median_diff": 0.0,
            "wins": 0.0,
        }

    ranks = _rankdata([abs(d) for d in diffs])
    w_pos = sum(rank for rank, diff in zip(ranks, diffs) if diff > 0)
    w_neg = sum(rank for rank, diff in zip(ranks, diffs) if diff < 0)

    all_w_pos = []
    for mask in range(1 << n):
        total = 0.0
        for i, rank in enumerate(ranks):
            if mask & (1 << i):
                total += rank
        all_w_pos.append(total)

    if alternative == "greater":
        p_value = sum(1 for value in all_w_pos if value >= w_pos - 1e-12) / len(all_w_pos)
    elif alternative == "less":
        p_value = sum(1 for value in all_w_pos if value <= w_pos + 1e-12) / len(all_w_pos)
    else:
        total_rank = sum(ranks)
        w_min = min(w_pos, total_rank - w_pos)
        p_value = (
            sum(1 for value in all_w_pos if min(value, total_rank - value) <= w_min + 1e-12)
            / len(all_w_pos)
        )

    return {
        "n": float(n),
        "w_pos": w_pos,
        "w_neg": w_neg,
        "p_value": p_value,
        "mean_diff": sum(diffs) / len(diffs),
        "median_diff": median(diffs),
        "wins": float(sum(diff > 0 for diff in diffs)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute exact Wilcoxon signed-rank tests for paper/dataset_level_export.csv."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("paper/dataset_level_export.csv"),
        help="Dataset-level export CSV used by the paper.",
    )
    parser.add_argument(
        "--alternative",
        choices=["greater", "less", "two-sided"],
        default="greater",
        help="Alternative hypothesis for MAESTRO minus baseline.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.input.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    comparisons = [
        ("Deterministic MAESTRO", "det_macro", "baseline_macro"),
        ("Deterministic MAESTRO", "det_final", "baseline_final"),
        ("Stochastic MAESTRO", "stoch_macro", "baseline_macro"),
        ("Stochastic MAESTRO", "stoch_final", "baseline_final"),
    ]

    print(f"Input: {args.input}")
    print(f"Alternative: {args.alternative}")
    print()

    for system, metric_col, baseline_col in comparisons:
        x = [float(row[metric_col]) for row in rows]
        y = [float(row[baseline_col]) for row in rows]
        stats = exact_wilcoxon_signed_rank(x, y, alternative=args.alternative)
        metric_name = metric_col.removeprefix("det_").removeprefix("stoch_")
        wins = int(stats["wins"])
        n = int(stats["n"])
        print(
            f"{system} vs per-dataset best baseline on {metric_name}: "
            f"n={n}, W+={stats['w_pos']:.1f}, W-={stats['w_neg']:.1f}, "
            f"p={stats['p_value']:.6f}, wins={wins}/{n}, "
            f"mean_diff={stats['mean_diff']:.6f}, median_diff={stats['median_diff']:.6f}"
        )


if __name__ == "__main__":
    main()
