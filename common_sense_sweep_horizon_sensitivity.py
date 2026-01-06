"""Sweep fixed-action scenarios across multiple horizons to test sensitivity.

We reuse the "common sense" curricula (easy-only, hard-only, curriculum, etc.)
and scale them to longer horizons by repeating patterns. This lets us see if
the teacher policy benefits from having more decision points (e.g., 3, 9, 81, 729 steps).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

import multiprocessing as mp
import torch
import yaml

from maestro.datasets.atis import maybe_prepare_atis_mini
from maestro.rl import StudentEnv, StudentEnvConfig


# ---------- scenario definitions ----------


@dataclass
class ActionSpec:
    w_by_group: Dict[str, float]
    eta: float
    u: float


@dataclass
class Scenario:
    name: str
    idea: str
    actions: List[ActionSpec] = field(default_factory=list)


def _prepare_data_if_needed(config_path: Path) -> None:
    cfg = yaml.safe_load(config_path.read_text())
    dataset_cfg = cfg.get("dataset", {}) if isinstance(cfg, dict) else {}
    if (dataset_cfg.get("name") or "").lower() != "atis_mini":
        return
    data_dir = Path(dataset_cfg.get("data_dir", "data/atis_mini"))
    train_file = dataset_cfg.get("train_file", "train.txt")
    val_file = dataset_cfg.get("val_file", "val.txt")
    maybe_prepare_atis_mini(data_dir, train_file=train_file, val_file=val_file)


def _weights_in_env_order(weight_map: Dict[str, float], group_names: Sequence[str]) -> List[float]:
    vals = [float(weight_map.get(g, 0.0)) for g in group_names]
    if sum(vals) <= 0.0:
        return [1.0 / max(1, len(group_names)) for _ in group_names]
    return vals


def _base_scenarios() -> List[Scenario]:
    return [
        Scenario(
            name="all_easy",
            idea="All budget on easy examples.",
            actions=[ActionSpec({"easy": 1.0}, eta=0.03, u=0.6)],
        ),
        Scenario(
            name="all_medium",
            idea="All budget on medium difficulty.",
            actions=[ActionSpec({"medium": 1.0}, eta=0.03, u=0.6)],
        ),
        Scenario(
            name="all_hard",
            idea="All budget on hard examples.",
            actions=[ActionSpec({"hard": 1.0}, eta=0.03, u=0.6)],
        ),
        Scenario(
            name="uniform",
            idea="Even mix across groups.",
            actions=[ActionSpec({"easy": 1.0, "medium": 1.0, "hard": 1.0}, eta=0.03, u=0.6)],
        ),
        Scenario(
            name="curriculum_easy_to_hard",
            idea="Curriculum: easy -> medium -> hard.",
            actions=[
                ActionSpec({"easy": 0.9, "medium": 0.1}, eta=0.03, u=0.5),
                ActionSpec({"medium": 0.7, "easy": 0.2, "hard": 0.1}, eta=0.025, u=0.5),
                ActionSpec({"hard": 0.8, "medium": 0.2}, eta=0.02, u=0.5),
            ],
        ),
        Scenario(
            name="anti_curriculum_hard_to_easy",
            idea="Anti-curriculum: hard -> medium -> easy.",
            actions=[
                ActionSpec({"hard": 0.9, "medium": 0.1}, eta=0.04, u=0.5),
                ActionSpec({"medium": 0.7, "hard": 0.2, "easy": 0.1}, eta=0.03, u=0.5),
                ActionSpec({"easy": 0.9, "medium": 0.1}, eta=0.02, u=0.5),
            ],
        ),
        Scenario(
            name="budget_frontload",
            idea="Spend heavily early, taper later.",
            actions=[
                ActionSpec({"medium": 0.5, "easy": 0.25, "hard": 0.25}, eta=0.03, u=0.8),
                ActionSpec({"medium": 0.5, "easy": 0.25, "hard": 0.25}, eta=0.025, u=0.15),
                ActionSpec({"medium": 0.5, "easy": 0.25, "hard": 0.25}, eta=0.02, u=0.1),
            ],
        ),
        Scenario(
            name="budget_backload",
            idea="Save budget for later steps.",
            actions=[
                ActionSpec({"medium": 0.8, "easy": 0.2}, eta=0.02, u=0.2),
                ActionSpec({"medium": 0.8, "easy": 0.2}, eta=0.02, u=0.25),
                ActionSpec({"medium": 0.8, "easy": 0.2}, eta=0.02, u=0.7),
            ],
        ),
        Scenario(
            name="hard_spike_mid",
            idea="Inject a hard spike in the middle.",
            actions=[
                ActionSpec({"easy": 0.8, "medium": 0.2}, eta=0.025, u=0.45),
                ActionSpec({"hard": 0.9}, eta=0.035, u=0.5),
                ActionSpec({"easy": 0.8, "medium": 0.2}, eta=0.02, u=0.35),
            ],
        ),
    ]


def _scale_scenario(scenario: Scenario, horizon: int) -> Scenario:
    """Stretch a base scenario to a target horizon by repeating its pattern."""
    base_actions = scenario.actions
    if not base_actions:
        return Scenario(name=scenario.name, idea=scenario.idea, actions=[])
    actions = []
    for i in range(horizon):
        src = base_actions[i % len(base_actions)]
        actions.append(ActionSpec(dict(src.w_by_group), eta=src.eta, u=src.u))
    return Scenario(
        name=f"{scenario.name}_H{horizon}",
        idea=f"{scenario.idea} (horizon {horizon})",
        actions=actions,
    )


# ---------- runner ----------


def run_scenario(env_base_cfg: Dict, scenario: Scenario, device: torch.device, seed: int, budget_multiplier: float) -> Dict:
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
        "initial_macro": float(initial_macro),
        "final_macro": float(final_macro),
        "delta_macro": float(final_macro - initial_macro),
        "total_reward": float(total_reward),
        "total_cost": float(total_cost),
        "steps": steps,
        "group_names": list(env.group_names),
        "horizon": horizon,
    }


def _worker(payload):
    scen, config_path, seed_val, budget_mult, device_str = payload
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return run_scenario(
        env_base_cfg={"task_type": "ner", "config_path": str(config_path)},
        scenario=scen,
        device=device,
        seed=seed_val,
        budget_multiplier=budget_mult,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Horizon sensitivity sweep with fixed-action scenarios.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/atis_mini_bilstm.yaml"),
        help="Student config path.",
    )
    parser.add_argument("--gpus", type=str, default=None, help='Comma-separated GPU ids (e.g., "0,1,2").')
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device.")
    parser.add_argument("--seed", type=int, default=17, help="Base seed.")
    parser.add_argument("--budget-multiplier", type=float, default=0.1, help="Budget scale for faster probes.")
    parser.add_argument(
        "--horizons",
        type=str,
        default="3,9,81,729",
        help="Comma-separated horizons to test (e.g., 3,9,81,729).",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    _prepare_data_if_needed(args.config)

    base_scenarios = _base_scenarios()
    horizons = [int(h.strip()) for h in args.horizons.split(",") if h.strip()]
    scenarios: List[Scenario] = []
    for sc in base_scenarios:
        for H in horizons:
            scenarios.append(_scale_scenario(sc, H))

    devices = []
    if args.gpus:
        devices = [f"cuda:{g.strip()}" for g in args.gpus.split(",") if g.strip()]
    elif args.device.startswith("cuda") and torch.cuda.is_available():
        devices = [args.device]
    else:
        devices = [args.device]

    tasks = []
    for idx, scen in enumerate(scenarios):
        device_str = devices[idx % len(devices)]
        tasks.append((scen, args.config, args.seed + idx * 31, args.budget_multiplier, device_str))

    results: List[Dict] = []
    start = time.time()
    if len(tasks) > 1 and len(devices) > 1:
        print(f"Running {len(tasks)} scenarios across devices: {', '.join(devices)}")
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(devices)) as pool:
            for res in pool.imap_unordered(_worker, tasks):
                results.append(res)
                print(
                    f"[done] {res['scenario']} -> final macro={res['final_macro']:.4f} "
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

    results.sort(key=lambda r: (r["horizon"], r["scenario"]))
    elapsed = time.time() - start
    print(f"Completed {len(results)} runs in {elapsed:.1f}s")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"results": results, "elapsed_sec": elapsed}, indent=2))
        print(f"Wrote results to {args.output}")


if __name__ == "__main__":
    main()
