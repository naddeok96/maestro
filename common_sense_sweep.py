"""Run a grid of hand-crafted MAESTRO episodes to test whether mixtures matter.

Each scenario pins the per-step mix (easy/medium/hard weights), learning rate,
and budget usage. The goal is to sanity-check whether obvious curricula or
anti-curricula change validation macro accuracy at all.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

import torch
import yaml
import multiprocessing as mp

from maestro.datasets.atis import maybe_prepare_atis_mini
from maestro.rl import StudentEnv, StudentEnvConfig


# ---------- multiprocessing helper ----------


def _worker(payload):
    """Top-level worker for multiprocessing (must be picklable)."""
    scen_idx, scenario_obj, config_path, seed_val, budget_mult, device_str = payload
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return run_scenario(
        env_base_cfg={"task_type": "ner", "config_path": str(config_path)},
        scenario=scenario_obj,
        device=device,
        seed=seed_val,
        budget_multiplier=budget_mult,
    )


@dataclass
class ActionSpec:
    """Single fixed action within an episode."""

    w_by_group: Dict[str, float]
    eta: float
    u: float


@dataclass
class Scenario:
    """A full, fixed episode we want to probe."""

    name: str
    idea: str
    actions: List[ActionSpec] = field(default_factory=list)


def _prepare_data_if_needed(config_path: Path) -> None:
    """Prepare ATIS data once to avoid runtime failures."""
    cfg = yaml.safe_load(config_path.read_text())
    dataset_cfg = cfg.get("dataset", {}) if isinstance(cfg, dict) else {}
    if (dataset_cfg.get("name") or "").lower() != "atis_mini":
        return
    data_dir = Path(dataset_cfg.get("data_dir", "data/atis_mini"))
    train_file = dataset_cfg.get("train_file", "train.txt")
    val_file = dataset_cfg.get("val_file", "val.txt")
    maybe_prepare_atis_mini(data_dir, train_file=train_file, val_file=val_file)


def _weights_in_env_order(weight_map: Dict[str, float], group_names: Sequence[str]) -> List[float]:
    """Map easy/medium/hard weights onto the env's actual group order."""
    vals = [float(weight_map.get(g, 0.0)) for g in group_names]
    if sum(vals) <= 0.0:
        return [1.0 / max(1, len(group_names)) for _ in group_names]
    return vals


def _build_scenarios() -> List[Scenario]:
    """Construct a small set of intuitively different policies to probe sequence sensitivity."""
    return [
        Scenario(
            name="all_easy_frontload",
            idea="Spend almost everything on easy tokens to mimic a gentle curriculum.",
            actions=[
                ActionSpec({"easy": 1.0}, eta=0.03, u=0.8),
                ActionSpec({"easy": 1.0}, eta=0.02, u=0.6),
                ActionSpec({"easy": 1.0}, eta=0.015, u=0.4),
            ],
        ),
        Scenario(
            name="all_easy_cautious",
            idea="Light-touch easy-only to see if tiny steps still move macro.",
            actions=[
                ActionSpec({"easy": 1.0}, eta=0.01, u=0.25),
                ActionSpec({"easy": 1.0}, eta=0.01, u=0.2),
                ActionSpec({"easy": 1.0}, eta=0.008, u=0.15),
            ],
        ),
        Scenario(
            name="all_medium_frontload",
            idea="Only medium difficulty with a healthy budget; should land between easy/hard extremes.",
            actions=[
                ActionSpec({"medium": 1.0}, eta=0.03, u=0.75),
                ActionSpec({"medium": 1.0}, eta=0.02, u=0.55),
                ActionSpec({"medium": 1.0}, eta=0.015, u=0.35),
            ],
        ),
        Scenario(
            name="all_medium_cautious",
            idea="Medium only but with low usage to test sensitivity to small updates.",
            actions=[
                ActionSpec({"medium": 1.0}, eta=0.012, u=0.3),
                ActionSpec({"medium": 1.0}, eta=0.01, u=0.25),
                ActionSpec({"medium": 1.0}, eta=0.008, u=0.2),
            ],
        ),
        Scenario(
            name="all_hard_aggressive",
            idea="Hard-only with high lr/usage to check if the model collapses.",
            actions=[
                ActionSpec({"hard": 1.0}, eta=0.05, u=0.85),
                ActionSpec({"hard": 1.0}, eta=0.04, u=0.6),
                ActionSpec({"hard": 1.0}, eta=0.03, u=0.5),
            ],
        ),
        Scenario(
            name="all_hard_cautious",
            idea="Hard-only but careful usage to see if damage is mitigated.",
            actions=[
                ActionSpec({"hard": 1.0}, eta=0.015, u=0.35),
                ActionSpec({"hard": 1.0}, eta=0.012, u=0.3),
                ActionSpec({"hard": 1.0}, eta=0.01, u=0.25),
            ],
        ),
        Scenario(
            name="uniform_high_spend",
            idea="Even mix with heavy usage; should be a reasonable baseline.",
            actions=[
                ActionSpec({"easy": 1.0, "medium": 1.0, "hard": 1.0}, eta=0.03, u=0.8),
                ActionSpec({"easy": 1.0, "medium": 1.0, "hard": 1.0}, eta=0.025, u=0.6),
                ActionSpec({"easy": 1.0, "medium": 1.0, "hard": 1.0}, eta=0.02, u=0.5),
            ],
        ),
        Scenario(
            name="uniform_low_spend",
            idea="Even mix but low usage to see if any movement happens at all.",
            actions=[
                ActionSpec({"easy": 1.0, "medium": 1.0, "hard": 1.0}, eta=0.01, u=0.25),
                ActionSpec({"easy": 1.0, "medium": 1.0, "hard": 1.0}, eta=0.01, u=0.2),
                ActionSpec({"easy": 1.0, "medium": 1.0, "hard": 1.0}, eta=0.008, u=0.2),
            ],
        ),
        Scenario(
            name="curriculum_easy_to_hard",
            idea="Classic curriculum: start easy, finish hard while ramping lr down.",
            actions=[
                ActionSpec({"easy": 0.9, "medium": 0.1}, eta=0.03, u=0.5),
                ActionSpec({"medium": 0.6, "easy": 0.3, "hard": 0.1}, eta=0.025, u=0.35),
                ActionSpec({"hard": 0.7, "medium": 0.3}, eta=0.02, u=0.3),
            ],
        ),
        Scenario(
            name="anti_curriculum_hard_to_easy",
            idea="Do the opposite of curriculum to stress-test sensitivity to ordering.",
            actions=[
                ActionSpec({"hard": 0.8, "medium": 0.2}, eta=0.04, u=0.6),
                ActionSpec({"medium": 0.7, "hard": 0.2, "easy": 0.1}, eta=0.03, u=0.35),
                ActionSpec({"easy": 0.9, "medium": 0.1}, eta=0.02, u=0.25),
            ],
        ),
        Scenario(
            name="easy_then_hard_pivot",
            idea="Front-load easy gains then pivot hard to see if we lose them.",
            actions=[
                ActionSpec({"easy": 0.9}, eta=0.03, u=0.7),
                ActionSpec({"hard": 0.9}, eta=0.03, u=0.4),
                ActionSpec({"hard": 0.9}, eta=0.025, u=0.3),
            ],
        ),
        Scenario(
            name="hard_then_easy_pivot",
            idea="Self-sabotage first, then try to recover with easy data.",
            actions=[
                ActionSpec({"hard": 0.95}, eta=0.045, u=0.7),
                ActionSpec({"easy": 0.9}, eta=0.025, u=0.35),
                ActionSpec({"easy": 0.9}, eta=0.02, u=0.25),
            ],
        ),
        Scenario(
            name="medium_spike_mid",
            idea="Baseline on easy, spike medium in the middle, finish easy.",
            actions=[
                ActionSpec({"easy": 0.8, "medium": 0.2}, eta=0.025, u=0.45),
                ActionSpec({"medium": 0.9}, eta=0.03, u=0.5),
                ActionSpec({"easy": 0.8, "medium": 0.2}, eta=0.02, u=0.35),
            ],
        ),
        Scenario(
            name="hard_spike_mid",
            idea="Probe if a single hard spike erases progress.",
            actions=[
                ActionSpec({"easy": 0.8, "medium": 0.2}, eta=0.025, u=0.45),
                ActionSpec({"hard": 0.9}, eta=0.035, u=0.5),
                ActionSpec({"easy": 0.8, "medium": 0.2}, eta=0.02, u=0.35),
            ],
        ),
        Scenario(
            name="easy_spike_mid",
            idea="Drop an easy spike in the middle to see if we can quickly recover.",
            actions=[
                ActionSpec({"medium": 0.8, "hard": 0.2}, eta=0.03, u=0.45),
                ActionSpec({"easy": 0.95}, eta=0.02, u=0.5),
                ActionSpec({"medium": 0.8, "hard": 0.2}, eta=0.025, u=0.35),
            ],
        ),
        Scenario(
            name="budget_backloaded",
            idea="Save budget for the last step; check if late spending matters.",
            actions=[
                ActionSpec({"medium": 0.8, "easy": 0.2}, eta=0.02, u=0.2),
                ActionSpec({"medium": 0.8, "easy": 0.2}, eta=0.02, u=0.25),
                ActionSpec({"medium": 0.8, "easy": 0.2}, eta=0.02, u=0.7),
            ],
        ),
        Scenario(
            name="budget_frontloaded",
            idea="Burn budget immediately to match the current policy behavior.",
            actions=[
                ActionSpec({"medium": 0.5, "easy": 0.25, "hard": 0.25}, eta=0.03, u=0.8),
                ActionSpec({"medium": 0.5, "easy": 0.25, "hard": 0.25}, eta=0.025, u=0.15),
                ActionSpec({"medium": 0.5, "easy": 0.25, "hard": 0.25}, eta=0.02, u=0.1),
            ],
        ),
        Scenario(
            name="uniform_low_lr",
            idea="Even mix but tiny lr to test sensitivity to learning rate alone.",
            actions=[
                ActionSpec({"easy": 1.0, "medium": 1.0, "hard": 1.0}, eta=0.005, u=0.6),
                ActionSpec({"easy": 1.0, "medium": 1.0, "hard": 1.0}, eta=0.005, u=0.5),
                ActionSpec({"easy": 1.0, "medium": 1.0, "hard": 1.0}, eta=0.005, u=0.4),
            ],
        ),
        Scenario(
            name="uniform_high_lr",
            idea="Even mix but near-max lr to see if it destabilizes everything.",
            actions=[
                ActionSpec({"easy": 1.0, "medium": 1.0, "hard": 1.0}, eta=0.12, u=0.5),
                ActionSpec({"easy": 1.0, "medium": 1.0, "hard": 1.0}, eta=0.1, u=0.45),
                ActionSpec({"easy": 1.0, "medium": 1.0, "hard": 1.0}, eta=0.08, u=0.35),
            ],
        ),
        Scenario(
            name="lr_decay_medium_only",
            idea="Medium-only but anneal lr each step to mimic a mini schedule.",
            actions=[
                ActionSpec({"medium": 1.0}, eta=0.04, u=0.55),
                ActionSpec({"medium": 1.0}, eta=0.025, u=0.45),
                ActionSpec({"medium": 1.0}, eta=0.015, u=0.35),
            ],
        ),
        Scenario(
            name="lr_ramp_uniform",
            idea="Uniform mix while ramping lr up to see if late aggression helps.",
            actions=[
                ActionSpec({"easy": 1.0, "medium": 1.0, "hard": 1.0}, eta=0.01, u=0.4),
                ActionSpec({"easy": 1.0, "medium": 1.0, "hard": 1.0}, eta=0.025, u=0.4),
                ActionSpec({"easy": 1.0, "medium": 1.0, "hard": 1.0}, eta=0.04, u=0.4),
            ],
        ),
    ]


def run_scenario(env_base_cfg: Dict, scenario: Scenario, device: torch.device, seed: int, budget_multiplier: float) -> Dict:
    """Run one fixed-episode scenario and collect metrics."""
    horizon = len(scenario.actions)
    env_cfg = StudentEnvConfig(
        task_type=env_base_cfg["task_type"],
        config_path=env_base_cfg["config_path"],
        budget_multiplier=budget_multiplier,
        horizon=horizon,
        budget_jitter_frac=0.0,
        device=device,
        seed=seed,
    )
    env = StudentEnv(env_cfg)
    g_model, g_progress, z_list = env.reset()
    initial_macro = getattr(env, "current_macro", math.nan)
    steps = []
    total_reward = 0.0
    total_cost = 0.0

    for idx, action in enumerate(scenario.actions):
        w_vec = _weights_in_env_order(action.w_by_group, env.group_names)
        w_t = torch.tensor(w_vec, dtype=torch.float32, device=device)
        eta_t = torch.tensor(action.eta, dtype=torch.float32, device=device)
        u_t = torch.tensor(action.u, dtype=torch.float32, device=device)
        g_model, g_progress, z_list, reward, cost, done, info = env.step(w_t, eta_t, u_t)
        step_macro = (info or {}).get("macro_acc", getattr(env, "current_macro", math.nan))
        steps.append(
            {
                "step": idx,
                "reward": float(reward),
                "cost": float(cost),
                "macro_acc": float(step_macro),
                "remaining_budget": float((info or {}).get("remaining_budget", getattr(env, "remaining_budget", 0.0))),
                "mix": {k: float(v) for k, v in (info or {}).get("mix", {}).items()},
                "lr": float((info or {}).get("lr", action.eta)),
                "usage": float((info or {}).get("usage", action.u)),
            }
        )
        total_reward += float(reward)
        total_cost += float(cost)
        if done:
            break

    final_macro = getattr(env, "current_macro", math.nan)
    return {
        "scenario": scenario.name,
        "idea": scenario.idea,
        "device": str(device),
        "initial_macro": float(initial_macro),
        "final_macro": float(final_macro),
        "delta_macro": float(final_macro - initial_macro),
        "total_reward": float(total_reward),
        "total_cost": float(total_cost),
        "steps": steps,
        "group_names": list(env.group_names),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fixed-action MAESTRO episodes to probe mixture sensitivity.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/atis_mini_bilstm.yaml"),
        help="YAML config for the student model.",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device.")
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help='Comma-separated GPU ids to parallelize scenarios (e.g., "0,1,2"). If absent, uses --device.',
    )
    parser.add_argument("--seed", type=int, default=13, help="Base seed for the environment.")
    parser.add_argument(
        "--budget-multiplier",
        type=float,
        default=0.1,
        help="Scale the episode budget. Use 1.0 to match training; smaller for quick probes.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save JSON results.")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Substring filter to run a single scenario (useful for quick spot-checks).",
    )
    args = parser.parse_args()

    _prepare_data_if_needed(args.config)
    base_cfg = {"task_type": "ner", "config_path": str(args.config)}
    scenarios = [s for s in _build_scenarios() if args.only is None or args.only in s.name]
    if not scenarios:
        raise SystemExit(f"No scenarios matched filter {args.only!r}")

    # Build device roster for parallel execution.
    gpu_list: List[str] = []
    if args.gpus:
        gpu_list = [f"cuda:{g.strip()}" for g in args.gpus.split(",") if g.strip()]
    elif args.device.startswith("cuda") and torch.cuda.is_available():
        gpu_list = [args.device]
    devices = gpu_list if gpu_list else [args.device]

    tasks = []
    for idx, scenario in enumerate(scenarios):
        device_str = devices[idx % len(devices)]
        tasks.append(
            (
                idx,
                scenario,
                args.config,
                args.seed + idx * 17,
                args.budget_multiplier,
                device_str,
            )
        )

    results: List[Dict] = []
    start = time.time()
    if len(devices) > 1 or len(tasks) > 1:
        print(f"Running {len(tasks)} scenarios across devices: {', '.join(devices)}")
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(devices)) as pool:
            for res in pool.imap_unordered(_worker, tasks):
                results.append(res)
                print(
                    f"[done] {res['scenario']} on {res['device']} -> final macro={res['final_macro']:.4f} "
                    f"(delta {res['delta_macro']:+.4f}), cost={res['total_cost']:.0f}"
                )
    else:
        device = torch.device(devices[0])
        print(f"Running sequentially on {device}")
        for t in tasks:
            res = _worker(t)
            results.append(res)
            print(
                f"[done] {res['scenario']} -> final macro={res['final_macro']:.4f} "
                f"(delta {res['delta_macro']:+.4f}), cost={res['total_cost']:.0f}"
            )

    # Keep deterministic ordering by scenario name.
    results.sort(key=lambda r: r["scenario"])

    elapsed = time.time() - start
    print(f"Completed {len(results)} scenarios in {elapsed:.1f}s")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"results": results, "elapsed_sec": elapsed}, indent=2))
        print(f"Wrote results to {args.output}")


if __name__ == "__main__":
    main()
