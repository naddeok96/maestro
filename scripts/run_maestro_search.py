#!/usr/bin/env python3
"""Search MAESTRO checkpoints and evaluation profiles for strong candidates."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import torch


DEFAULT_RUN_DIRS = [
    "results/maestro_meta_training/20251222_105739",
    "stable_ner_only_results/maestro_meta_training/20251211_122453",
]


@dataclass(frozen=True)
class TaskEval:
    config_path: str
    seed: int
    task_type: str


DEFAULT_TASKS: Sequence[TaskEval] = (
    TaskEval("configs/experiments/cifar10_small_cnn.yaml", 123, "classification"),
    TaskEval("configs/experiments/fashion_mnist_small_cnn.yaml", 43, "classification"),
    TaskEval("configs/experiments/kmnist_small_cnn.yaml", 44, "classification"),
    TaskEval("configs/experiments/mnist_small_cnn.yaml", 42, "classification"),
    TaskEval("configs/experiments/shapes_noisy_tiny_yolo.yaml", 7, "detection"),
    TaskEval("configs/experiments/atis_mini_bilstm.yaml", 1, "ner"),
)


@dataclass(frozen=True)
class EvalProfile:
    name: str
    horizon: int | None
    classification_groups: str
    ner_metric: str
    budget_mode: str
    budget_jitter_frac: float
    skip_group_check: bool


PROFILE_PRESETS: Dict[str, EvalProfile] = {
    "benchmark": EvalProfile(
        name="benchmark",
        horizon=None,
        classification_groups="difficulty",
        ner_metric="span_f1",
        budget_mode="per_segment",
        budget_jitter_frac=0.0,
        skip_group_check=False,
    ),
    "train_match": EvalProfile(
        name="train_match",
        horizon=3,
        classification_groups="noise_configs",
        ner_metric="token_acc",
        budget_mode="remaining",
        budget_jitter_frac=0.1,
        skip_group_check=True,
    ),
}


@dataclass
class Candidate:
    run_dir: str
    run_alias: str
    policy_path: str
    reasons: List[str] = field(default_factory=list)
    episodes_used: int | None = None
    step: int | None = None
    update_index: int | None = None
    applicable_configs: List[str] = field(default_factory=list)
    score_hint: Dict[str, float] = field(default_factory=dict)

    @property
    def tag(self) -> str:
        reason_suffix = "_".join(self.reasons) if self.reasons else "candidate"
        return _safe_tag(f"{self.run_alias}_{reason_suffix}")


@dataclass
class SearchJob:
    label: str
    profile: str
    mode: str
    policy_path: str
    config_path: str
    seed: int
    task_type: str
    action_seed: int | None
    command: List[str]
    log_path: str


def _safe_tag(value: str) -> str:
    out = []
    for ch in value:
        if ch.isalnum():
            out.append(ch.lower())
        else:
            out.append("_")
    compact = "".join(out)
    while "__" in compact:
        compact = compact.replace("__", "_")
    return compact.strip("_")


def _read_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _run_alias(run_dir: Path, manifest: Dict) -> str:
    specs = manifest.get("specs", [])
    task_types = sorted({str(spec.get("task_type", "unknown")) for spec in specs})
    stamp = run_dir.name.split("_")[0]
    if task_types == ["ner"]:
        prefix = "neronly"
    elif task_types == ["detection"]:
        prefix = "detonly"
    elif task_types == ["classification"]:
        prefix = "classonly"
    elif task_types == ["classification", "detection", "ner"]:
        prefix = "multitask"
    else:
        prefix = "mixed"
    return _safe_tag(f"{prefix}_{stamp}")


def _load_step_checkpoints(run_dir: Path) -> List[Dict]:
    ckpts: List[Dict] = []
    for path in sorted(run_dir.glob("maestro_policy_step*.pt")):
        raw = torch.load(path, map_location="cpu")
        if not isinstance(raw, dict):
            continue
        ckpts.append(
            {
                "path": str(path),
                "step": int(raw.get("step", 0)),
                "episodes_used": int(raw.get("episodes_used", 0)),
                "update_index": int(raw.get("update_index", 0)),
            }
        )
    ckpts.sort(key=lambda x: (x["episodes_used"], x["step"]))
    return ckpts


def _register_candidate(
    store: Dict[str, Candidate],
    *,
    run_dir: Path,
    run_alias: str,
    path: Path,
    reason: str,
    applicable_configs: Sequence[str],
    episodes_used: int | None = None,
    step: int | None = None,
    update_index: int | None = None,
    score_hint: Dict[str, float] | None = None,
) -> None:
    key = str(path.resolve())
    if key not in store:
        store[key] = Candidate(
            run_dir=str(run_dir),
            run_alias=run_alias,
            policy_path=str(path),
            reasons=[reason],
            episodes_used=episodes_used,
            step=step,
            update_index=update_index,
            applicable_configs=list(applicable_configs),
            score_hint=score_hint or {},
        )
        return
    cand = store[key]
    if reason not in cand.reasons:
        cand.reasons.append(reason)
    for cfg in applicable_configs:
        if cfg not in cand.applicable_configs:
            cand.applicable_configs.append(cfg)
    if score_hint:
        cand.score_hint.update(score_hint)


def _select_candidates(run_dir: Path, reasons: Sequence[str]) -> List[Candidate]:
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.exists():
        return []
    manifest = _read_json(manifest_path)
    run_alias = _run_alias(run_dir, manifest)
    applicable_configs = [str(spec.get("config_path")) for spec in manifest.get("specs", []) if spec.get("config_path")]
    task_types = {str(spec.get("task_type")) for spec in manifest.get("specs", [])}

    rows = _read_jsonl(run_dir / "eval_metrics.jsonl")
    ckpts = _load_step_checkpoints(run_dir)
    store: Dict[str, Candidate] = {}

    final_path = run_dir / "maestro_policy_final.pt"
    if "final" in reasons and final_path.exists():
        num_eps = manifest.get("args", {}).get("num_episodes")
        _register_candidate(
            store,
            run_dir=run_dir,
            run_alias=run_alias,
            path=final_path,
            reason="final",
            applicable_configs=applicable_configs,
            episodes_used=int(num_eps) if isinstance(num_eps, int) else None,
        )

    if ckpts and "latest" in reasons:
        latest = ckpts[-1]
        _register_candidate(
            store,
            run_dir=run_dir,
            run_alias=run_alias,
            path=Path(latest["path"]),
            reason="latest",
            applicable_configs=applicable_configs,
            episodes_used=latest["episodes_used"],
            step=latest["step"],
            update_index=latest["update_index"],
        )

    if not rows or not ckpts:
        return sorted(store.values(), key=lambda c: c.tag)

    score_fns: Dict[str, Callable[[Dict], float]] = {
        "overall": lambda r: sum(r["avg_macro_by_task"].values()) / max(1, len(r["avg_macro_by_task"])),
        "classification": lambda r: float(r["avg_macro_by_task"].get("classification", float("-inf"))),
        "detection": lambda r: float(r["avg_macro_by_task"].get("detection", float("-inf"))),
        "ner": lambda r: float(r["avg_macro_by_task"].get("ner", float("-inf"))),
    }

    for reason in reasons:
        if reason in {"final", "latest"}:
            continue
        if reason in {"classification", "detection", "ner"} and reason not in task_types:
            continue
        score_fn = score_fns.get(reason)
        if score_fn is None:
            continue
        best_row = max(rows, key=score_fn)
        target_episode = int(best_row["episode"])
        nearest = min(ckpts, key=lambda c: abs(int(c["episodes_used"]) - target_episode))
        _register_candidate(
            store,
            run_dir=run_dir,
            run_alias=run_alias,
            path=Path(nearest["path"]),
            reason=reason,
            applicable_configs=applicable_configs,
            episodes_used=nearest["episodes_used"],
            step=nearest["step"],
            update_index=nearest["update_index"],
            score_hint={f"train_peak_{reason}": round(score_fn(best_row), 6)},
        )

    return sorted(store.values(), key=lambda c: c.tag)


def _build_jobs(
    candidates: Sequence[Candidate],
    profiles: Sequence[EvalProfile],
    modes: Sequence[str],
    action_seeds: Sequence[int],
    results_root: Path,
    log_dir: Path,
) -> List[SearchJob]:
    jobs: List[SearchJob] = []
    task_lookup = {task.config_path: task for task in DEFAULT_TASKS}
    python_bin = Path(".venv/bin/python")

    for cand in candidates:
        applicable_tasks = [task_lookup[cfg] for cfg in cand.applicable_configs if cfg in task_lookup]
        for profile in profiles:
            for mode in modes:
                seeds_for_mode = [None] if mode == "mean" else [int(seed) for seed in action_seeds]
                for action_seed in seeds_for_mode:
                    for task in applicable_tasks:
                        label_parts = ["maestro", cand.tag, profile.name, mode]
                        if action_seed is not None:
                            label_parts.append(f"a{action_seed}")
                        label = _safe_tag("__".join(label_parts))
                        log_name = f"{label}__{Path(task.config_path).stem}__seed{task.seed}.log"
                        cmd = [
                            str(python_bin),
                            "-m",
                            "maestro.training.evaluate_curriculum",
                            "--config",
                            task.config_path,
                            "--curriculum",
                            "maestro",
                            "--seed",
                            str(task.seed),
                            "--results-root",
                            str(results_root),
                            "--policy-path",
                            cand.policy_path,
                            "--curriculum-label",
                            label,
                            "--eval-profile",
                            profile.name,
                            "--maestro-action-mode",
                            mode,
                            "--classification-groups",
                            profile.classification_groups,
                            "--ner-metric",
                            profile.ner_metric,
                            "--budget-mode",
                            profile.budget_mode,
                            "--budget-jitter-frac",
                            str(profile.budget_jitter_frac),
                        ]
                        if profile.horizon is not None:
                            cmd.extend(["--horizon", str(profile.horizon)])
                        if profile.skip_group_check:
                            cmd.append("--skip-group-check")
                        if action_seed is not None:
                            cmd.extend(["--maestro-action-seed", str(action_seed)])
                        jobs.append(
                            SearchJob(
                                label=label,
                                profile=profile.name,
                                mode=mode,
                                policy_path=cand.policy_path,
                                config_path=task.config_path,
                                seed=task.seed,
                                task_type=task.task_type,
                                action_seed=action_seed,
                                command=cmd,
                                log_path=str(log_dir / log_name),
                            )
                        )
    return jobs


def _ensure_env() -> None:
    if not Path(".venv").exists():
        subprocess.run([sys.executable, "-m", "venv", ".venv"], check=True)
    deps_marker = Path(".venv/.deps_installed")
    python_bin = Path(".venv/bin/python")
    if deps_marker.exists():
        return
    subprocess.run([str(python_bin), "-m", "pip", "install", "-U", "pip"], check=True)
    subprocess.run([str(python_bin), "-m", "pip", "install", "-r", "requirements.txt"], check=True)
    deps_marker.touch()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a MAESTRO checkpoint/profile search.")
    parser.add_argument(
        "--gpu-ids",
        type=str,
        default="0 1 2 4 5 6 7",
        help='Space-separated GPU IDs, e.g. "0 1 2 4 5 6 7".',
    )
    parser.add_argument(
        "--run-dirs",
        nargs="*",
        default=list(DEFAULT_RUN_DIRS),
        help="Run directories to search for MAESTRO checkpoints.",
    )
    parser.add_argument(
        "--profiles",
        nargs="*",
        default=["benchmark", "train_match"],
        choices=sorted(PROFILE_PRESETS),
        help="Evaluation profiles to run.",
    )
    parser.add_argument(
        "--modes",
        nargs="*",
        default=["mean", "stochastic"],
        choices=["mean", "stochastic"],
        help="MAESTRO action modes to run.",
    )
    parser.add_argument(
        "--stochastic-action-seeds",
        nargs="*",
        type=int,
        default=[0],
        help="Action seeds to use for stochastic MAESTRO evaluations.",
    )
    parser.add_argument(
        "--candidate-reasons",
        nargs="*",
        default=["final", "latest", "overall", "classification", "detection", "ner"],
        choices=["final", "latest", "overall", "classification", "detection", "ner"],
        help="Which candidate checkpoints to include from each run.",
    )
    parser.add_argument(
        "--results-root",
        type=str,
        default="maestro_search_results",
        help="Results root for the search batch.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the planned jobs without running them.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    root_dir = Path.cwd()
    gpu_ids = [gpu for gpu in args.gpu_ids.split() if gpu.strip()]
    if not gpu_ids:
        raise SystemExit("No GPU IDs provided.")

    _ensure_env()

    results_root = Path(args.results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    run_stamp = time.strftime("%Y%m%d_%H%M%S")
    log_dir = root_dir / ".tmux_logs" / f"maestro_search_{run_stamp}"
    log_dir.mkdir(parents=True, exist_ok=True)

    candidates: List[Candidate] = []
    for run_dir_str in args.run_dirs:
        run_dir = Path(run_dir_str)
        candidates.extend(_select_candidates(run_dir, args.candidate_reasons))

    if not candidates:
        raise SystemExit("No MAESTRO candidates found.")

    profiles = [PROFILE_PRESETS[name] for name in args.profiles]
    jobs = _build_jobs(
        candidates=candidates,
        profiles=profiles,
        modes=args.modes,
        action_seeds=args.stochastic_action_seeds,
        results_root=results_root,
        log_dir=log_dir,
    )

    search_manifest = {
        "timestamp": run_stamp,
        "cwd": str(root_dir),
        "gpu_ids": gpu_ids,
        "results_root": str(results_root),
        "log_dir": str(log_dir),
        "profiles": [asdict(profile) for profile in profiles],
        "candidates": [asdict(candidate) | {"tag": candidate.tag} for candidate in candidates],
        "jobs": [asdict(job) for job in jobs],
    }
    with (log_dir / "search_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(search_manifest, f, indent=2)

    print(f"Search log dir: {log_dir}")
    print(f"Results root: {results_root}")
    print(f"Candidates: {len(candidates)}")
    for candidate in candidates:
        print(f"  - {candidate.tag}: {candidate.policy_path} ({', '.join(candidate.reasons)})")
    print(f"Jobs: {len(jobs)}")

    if args.dry_run:
        return

    available_gpus = list(gpu_ids)
    pending_jobs = list(jobs)
    running: List[Dict] = []
    overall_status = 0

    while pending_jobs or running:
        while available_gpus and pending_jobs:
            gpu = available_gpus.pop(0)
            job = pending_jobs.pop(0)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            env["MAESTRO_RESULTS_ROOT"] = str(results_root)
            log_path = Path(job.log_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_handle = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(
                job.command,
                cwd=str(root_dir),
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            print(
                f"[launch] gpu={gpu} task={job.task_type} seed={job.seed} "
                f"label={job.label} config={job.config_path}"
            )
            running.append({"gpu": gpu, "job": job, "proc": proc, "log_handle": log_handle})

        if not running:
            break

        time.sleep(10)
        next_running: List[Dict] = []
        for item in running:
            proc = item["proc"]
            ret = proc.poll()
            if ret is None:
                next_running.append(item)
                continue
            item["log_handle"].close()
            gpu = item["gpu"]
            job = item["job"]
            available_gpus.append(gpu)
            if ret == 0:
                print(f"[done] gpu={gpu} label={job.label} config={job.config_path}")
            else:
                print(f"[fail] gpu={gpu} label={job.label} config={job.config_path} exit={ret}")
                print(f"[fail] inspect log: {job.log_path}")
                overall_status = 1
        running = next_running

    python_bin = Path(".venv/bin/python")
    summary_cmd = [
        str(python_bin),
        "scripts/collect_curriculum_results.py",
        "--results-dir",
        str(results_root),
        "--output-csv",
        str(results_root / "curriculum_summary.csv"),
        "--quiet",
    ]
    analyze_cmd = [
        str(python_bin),
        "scripts/analyze_curriculum_results.py",
        "--results-dir",
        str(results_root),
        "--out-dir",
        str(results_root),
        "--write-summary",
    ]

    if subprocess.run(summary_cmd, cwd=str(root_dir)).returncode != 0:
        overall_status = 1
    if subprocess.run(analyze_cmd, cwd=str(root_dir)).returncode != 0:
        overall_status = 1

    if overall_status == 0:
        print("MAESTRO search completed successfully.")
    else:
        print("MAESTRO search finished with errors.")
    raise SystemExit(overall_status)


if __name__ == "__main__":
    main()
