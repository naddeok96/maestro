#!/usr/bin/env python
"""
Compute one-step Markovity diagnostics (R^2 with/without short history) from logged transitions.jsonl.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


def load_transitions(path: Path) -> List[Dict]:
    records: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                records.append(rec)
            except Exception:
                continue
    return records


def build_features(records: List[Dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs: List[np.ndarray] = []
    ys: List[float] = []
    ep_steps: List[Tuple[int, int]] = []  # (episode, index)
    for rec in records:
        g_model = np.array(rec.get("g_model", []), dtype=np.float32)
        g_progress = np.array(rec.get("g_progress", []), dtype=np.float32)
        z_mean = np.array(rec.get("z_mean", []), dtype=np.float32)
        a_w = np.array(rec.get("action_w", []), dtype=np.float32)
        feat = np.concatenate(
            [
                g_model,
                g_progress,
                z_mean,
                np.array(
                    [
                        a_w.mean() if a_w.size else 0.0,
                        a_w.std() if a_w.size else 0.0,
                        float(np.sum(a_w * np.log(a_w + 1e-8))) * -1.0 if a_w.size else 0.0,
                        rec.get("action_eta", 0.0),
                        rec.get("action_u", 0.0),
                    ],
                    dtype=np.float32,
                ),
            ]
        )
        xs.append(feat)
        ys.append(rec.get("info", {}).get("macro_acc", rec.get("reward", 0.0)))
        ep_steps.append((rec.get("episode", -1), rec.get("step", -1)))
    # align history: previous feature within same episode
    x_hist = []
    ep_to_last: Dict[int, np.ndarray] = {}
    for feat, (ep, step) in zip(xs, ep_steps):
        prev = ep_to_last.get(ep, np.zeros_like(feat))
        x_hist.append(np.concatenate([feat, prev]))
        ep_to_last[ep] = feat
    return np.stack(xs), np.stack(x_hist), np.array(ys, dtype=np.float32)


def r2_for_features(x: np.ndarray, y: np.ndarray) -> float:
    if len(y) < 10:
        return float("nan")
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)
    model = Ridge(alpha=1.0)
    model.fit(x_train, y_train)
    preds = model.predict(x_test)
    return float(r2_score(y_test, preds))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Markovity diagnostics from logged transitions.")
    parser.add_argument(
        "--log-path",
        type=str,
        default="results/maestro_meta_training/transitions.jsonl",
        help="Path to transitions JSONL produced by train_maestro.",
    )
    args = parser.parse_args()
    log_path = Path(args.log_path)
    if not log_path.exists():
        raise FileNotFoundError(f"No transitions log found at {log_path}")
    records = load_transitions(log_path)
    if not records:
        raise RuntimeError("No records loaded from transitions log.")

    x, x_hist, y = build_features(records)
    r2_markov = r2_for_features(x, y)
    r2_history = r2_for_features(x_hist, y)
    delta = r2_history - r2_markov if np.isfinite(r2_history) and np.isfinite(r2_markov) else float("nan")

    print(f"Samples: {len(y)}")
    print(f"R2 (S_t, a_t -> target): {r2_markov:.4f}")
    print(f"R2 (S_t, a_t, S_{'{'}t-1{'}'}, a_{'{'}t-1{'}'} -> target): {r2_history:.4f}")
    print(f"Delta R2 (history benefit): {delta:.4f}")


if __name__ == "__main__":
    main()
