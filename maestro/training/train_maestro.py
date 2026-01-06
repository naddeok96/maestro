from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import traceback
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Sequence
from dataclasses import asdict

import yaml
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from maestro.datasets.atis import maybe_prepare_atis_mini
from maestro.rl import MaestroPolicy, MaestroPolicyConfig, StudentEnv, StudentEnvConfig
from maestro.rl.specs import EpisodeSpec, Trajectory, Transition


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MAESTRO meta-training (real student PPO + CMDP)")
    parser.add_argument("--gpu-ids", type=str, default="", help='Space-separated list, e.g. "0 1 2"; empty for CPU')
    parser.add_argument(
        "--workers-per-gpu",
        type=int,
        default=1,
        help="Parallel episode workers to launch per GPU (also used as total workers on CPU)",
    )
    parser.add_argument("--class-configs", nargs="*", default=[], help="Classification YAML configs")
    parser.add_argument("--det-configs", nargs="*", default=[], help="Detection YAML configs")
    parser.add_argument("--ner-configs", nargs="*", default=[], help="NER YAML configs")
    parser.add_argument("--num-episodes", type=int, default=10000, help="Total episodes to collect")
    parser.add_argument("--horizon", type=int, default=3, help="Decisions per episode")
    parser.add_argument(
        "--budget-multiplier",
        type=float,
        default=1.0,
        help="Scale B0: multiplier * num_epochs * |train| for each config",
    )
    parser.add_argument("--ppo-epochs", type=int, default=8, help="Number of PPO epochs per update")
    parser.add_argument("--ppo-batch-size", type=int, default=1024, help="Transitions per PPO minibatch")
    parser.add_argument(
        "--update-interval-episodes",
        type=int,
        default=100,
        help="Force a PPO update/checkpoint after this many episodes even if the batch is smaller.",
    )
    parser.add_argument("--replay-capacity", type=int, default=200000, help="Replay buffer capacity")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--lr", type=float, default=3e-4, help="Optimizer learning rate")
    parser.add_argument("--entropy-coef", type=float, default=0.05, help="Entropy regularization weight (higher to encourage exploration)")
    parser.add_argument("--value-coef", type=float, default=0.5, help="Value loss weight")
    parser.add_argument("--max-grad-norm", type=float, default=0.5, help="Gradient clipping norm")
    parser.add_argument("--ppo-clip", type=float, default=0.2, help="PPO clipping epsilon")
    parser.add_argument("--lambda-lr", type=float, default=1e-4, help="Dual ascent step size for CMDP")
    parser.add_argument("--log-dir", type=str, default="results/maestro_meta_training", help="Logging directory")
    parser.add_argument("--run-name", type=str, default=None, help="Optional run name for manifest subdir")
    parser.add_argument("--eval-interval", type=int, default=50, help="Episodes between eval summaries")
    parser.add_argument("--seed", type=int, default=13, help="Random seed")
    parser.add_argument(
        "--budget-jitter-frac",
        type=float,
        default=0.1,
        help="Uniform fractional jitter on B0 per episode (keeps mean comparable to baselines)",
    )
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=os.environ.get("MAESTRO_WANDB_PROJECT", "maestro-meta"),
        help="W&B project name",
    )
    parser.add_argument(
        "--wandb-entity",
        type=str,
        default=os.environ.get("MAESTRO_WANDB_ENTITY"),
        help="Optional W&B entity",
    )
    parser.add_argument(
        "--wandb-group",
        type=str,
        default=None,
        help="Optional W&B group to cluster runs",
    )
    parser.add_argument(
        "--wandb-mode",
        type=str,
        default=os.environ.get("WANDB_MODE", "online"),
        help="W&B mode (online, offline, disabled)",
    )
    parser.add_argument(
        "--wandb-episodes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Log each episode as its own W&B run (project defaults to maestro_episodes). Disable with --no-wandb-episodes.",
    )
    parser.add_argument(
        "--wandb-episodes-project",
        type=str,
        default="maestro_episodes",
        help="Project for per-episode W&B runs (used when --wandb-episodes is set).",
    )
    parser.add_argument(
        "--tmux-episodes",
        type=int,
        default=int(os.environ.get("MAESTRO_TMUX_EPISODES", "0")),
        help="Spawn tmux tail session for the first N episodes (-1 for all, 0 to disable)",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Path to a checkpoint produced by this script to warm-start/resume training.",
    )
    args = parser.parse_args()
    if args.workers_per_gpu < 1:
        parser.error("--workers-per-gpu must be >= 1")
    return args


def build_episode_pool(args: argparse.Namespace) -> List[EpisodeSpec]:
    specs: List[EpisodeSpec] = []
    for cfg in args.class_configs:
        specs.append(EpisodeSpec("classification", cfg))
    for cfg in args.det_configs:
        specs.append(EpisodeSpec("detection", cfg))
    for cfg in args.ner_configs:
        specs.append(EpisodeSpec("ner", cfg))
    return specs


def prepare_datasets_once(specs: List[EpisodeSpec]) -> None:
    """Prepare datasets that need one-time setup (e.g., ATIS) before workers spawn."""
    seen: set[Path] = set()
    for spec in specs:
        cfg_path = Path(spec.config_path).resolve()
        if cfg_path in seen or not cfg_path.exists():
            continue
        seen.add(cfg_path)
        try:
            cfg = yaml.safe_load(cfg_path.read_text())
        except Exception as exc:  # pragma: no cover - best-effort prep
            print(f"[warn] Unable to read config {cfg_path}: {exc}", flush=True)
            continue
        dataset_cfg = cfg.get("dataset", {}) if isinstance(cfg, dict) else {}
        if (dataset_cfg.get("name") or "").lower() != "atis_mini":
            continue
        data_dir = Path(dataset_cfg.get("data_dir", "data/atis_mini"))
        train_file = dataset_cfg.get("train_file", "train.txt")
        val_file = dataset_cfg.get("val_file", "val.txt")
        try:
            maybe_prepare_atis_mini(data_dir, train_file=train_file, val_file=val_file)
        except Exception as exc:
            print(f"[error] Failed to prepare ATIS data for {cfg_path}: {exc}", flush=True)
            raise


def enqueue_episodes(
    queue: mp.Queue,
    specs: List[EpisodeSpec],
    num_episodes: int,
    num_workers: int,
    seed: int,
    start_index: int = 1,
) -> None:
    rng = random.Random(seed)
    for idx in range(start_index, start_index + num_episodes):
        queue.put((idx, rng.choice(specs)))
    for _ in range(num_workers):
        queue.put(None)


def run_episode(
    env: StudentEnv,
    policy: MaestroPolicy,
    spec: EpisodeSpec,
    policy_version: int,
    episode_index: int | None,
    *,
    args: argparse.Namespace | None,
    worker_id: int,
    run_group: str,
    device: torch.device,
) -> Trajectory:
    g_model, g_progress, z_list = env.reset()
    transitions: List[Transition] = []
    ep_reward = 0.0
    ep_cost = 0.0
    done = False
    step_idx = 0
    episode_start = time.time()
    step_start = episode_start
    episode_wandb = None
    episode_run_closed = False

    if args is not None and getattr(args, "wandb_episodes", False):
        run_name = f"ep_{episode_index:05d}_{spec.task_type}" if episode_index is not None else f"ep_{spec.task_type}"
        try:
            import wandb

            episode_wandb = wandb.init(
                project=getattr(args, "wandb_episodes_project", "maestro_episodes"),
                entity=getattr(args, "wandb_entity", None),
                group=run_group,
                job_type=spec.task_type,
                name=run_name,
                mode=args.wandb_mode,
                reinit=True,
                config={
                    "episode_index": episode_index,
                    "task_type": spec.task_type,
                    "config_path": spec.config_path,
                    "policy_version": policy_version,
                    "worker_id": worker_id,
                    "device": str(device),
                    "horizon": args.horizon,
                    "budget_multiplier": args.budget_multiplier,
                    "budget_jitter_frac": args.budget_jitter_frac,
                    "seed": args.seed + worker_id,
                },
            )
        except Exception as exc:  # pragma: no cover
            print(f"[warn] Failed to init per-episode wandb run: {exc}", flush=True)
            episode_wandb = None

    try:
        while not done:
            if not transitions:
                print(f"[debug] episode {spec.task_type} N={len(z_list)}", flush=True)
            with torch.no_grad():
                action = policy.act(g_model, g_progress, z_list)
            g_model_next, g_progress_next, z_next, reward, cost, done, info = env.step(action.w, action.eta, action.u)
            with torch.no_grad():
                next_val = 0.0 if done else float(policy.value(g_model_next, g_progress_next, z_next).item())

            transitions.append(
                Transition(
                    g_model=g_model.detach().cpu(),
                    g_progress=g_progress.detach().cpu(),
                    z_list=[z.detach().cpu() for z in z_list],
                    action_w=action.w.detach().cpu(),
                    action_eta=action.eta.detach().cpu(),
                    action_u=action.u.detach().cpu(),
                    log_prob=float(action.log_prob.item()),
                    value=float(action.value.item()),
                    value_next=next_val,
                    reward=float(reward),
                    cost=float(cost),
                    done=bool(done),
                    info=info,
                )
            )
            ep_reward += float(reward)
            ep_cost += float(cost)
            step_idx += 1
            seg_dt = time.time() - step_start
            step_start = time.time()

            if episode_wandb is not None:
                mix = info.get("mix") if info else None
                per_group = info.get("per_group_scores") if info else None
                log_data: Dict[str, object] = {
                    "episode/index": episode_index,
                    "episode/task_type": spec.task_type,
                    "episode/config_path": spec.config_path,
                    "episode/policy_version": policy_version,
                    "step": step_idx,
                    "reward": float(reward),
                    "cost": float(cost),
                    "done": bool(done),
                    "macro_acc": (info or {}).get("macro_acc"),
                    "total_loss": (info or {}).get("total_loss"),
                    "mix_entropy": (info or {}).get("mix_entropy"),
                    "barrier_penalty": (info or {}).get("barrier_penalty"),
                    "lr": float(action.eta.item()),
                    "usage": float(action.u.item()),
                    "remaining_budget": (info or {}).get("remaining_budget"),
                    "budget0": getattr(env, "budget0", None),
                    "spent": (info or {}).get("spent"),
                    "num_groups": (info or {}).get("num_groups"),
                    "seg_duration_sec": seg_dt,
                    "elapsed_sec": time.time() - episode_start,
                }
                if mix and isinstance(mix, dict):
                    for k, v in mix.items():
                        log_data[f"mix/{k}"] = v
                if per_group and isinstance(per_group, dict):
                    for k, v in per_group.items():
                        log_data[f"per_group/{k}"] = v
                try:
                    episode_wandb.log(log_data, step=step_idx)
                except Exception as exc:  # pragma: no cover
                    print(f"[warn] wandb episode log failed: {exc}", flush=True)

            g_model, g_progress, z_list = g_model_next, g_progress_next, z_next

        if episode_wandb is not None:
            try:
                episode_wandb.log(
                    {
                        "episode/reward": ep_reward,
                        "episode/cost": ep_cost,
                        "episode/duration_sec": time.time() - episode_start,
                        "episode/budget0": float(getattr(env, "budget0", ep_cost)),
                        "episode/violation": ep_cost - float(getattr(env, "budget0", ep_cost)),
                        "episode/steps": step_idx,
                    },
                    step=step_idx,
                )
            except Exception as exc:  # pragma: no cover
                print(f"[warn] wandb episode summary log failed: {exc}", flush=True)
            try:
                episode_wandb.finish()
                episode_run_closed = True
            except Exception:
                pass
    except Exception as exc:
        if episode_wandb is not None:
            try:
                episode_wandb.log(
                    {
                        "error/type": type(exc).__name__,
                        "error/message": str(exc),
                        "error/traceback": traceback.format_exc(),
                    },
                    step=step_idx,
                )
                episode_wandb.finish(status="failed")
                episode_run_closed = True
            except Exception:
                pass
        raise
    finally:
        if episode_wandb is not None and not episode_run_closed:
            try:
                episode_wandb.finish()
            except Exception:
                pass

    return Trajectory(
        spec=spec,
        transitions=transitions,
        episode_reward=ep_reward,
        episode_cost=ep_cost,
        budget0=float(getattr(env, "budget0", ep_cost)),
        policy_version=policy_version,
        episode_index=episode_index,
    )


def worker_loop(
    worker_id: int,
    gpu_ids: List[int],
    episode_queue: mp.Queue,
    result_queue: mp.Queue,
    param_store: dict,
    args: argparse.Namespace,
    policy_config: MaestroPolicyConfig,
    run_group: str,
) -> None:
    torch.manual_seed(args.seed + worker_id)
    device = torch.device("cpu")
    logical_id = None
    requested_id = None
    if gpu_ids and torch.cuda.is_available():
        logical_id = worker_id % len(gpu_ids)
        requested_id = gpu_ids[logical_id]
        if 0 <= requested_id < torch.cuda.device_count():
            device = torch.device(f"cuda:{requested_id}")
        else:
            print(
                f"[worker {worker_id}] requested gpu {requested_id} not visible; falling back to cpu",
                flush=True,
            )
            requested_id = None
    log_gpu = f"{device}"
    if requested_id is not None:
        log_gpu = f"{log_gpu} (requested {requested_id})"
    print(f"[worker {worker_id}] using device {log_gpu}", flush=True)
    policy = MaestroPolicy(policy_config).to(device)
    local_version = -1
    while True:
        item = episode_queue.get()
        if item is None:
            break
        episode_index, spec = item
        version = param_store.get("version", 0)
        state_dict = param_store.get("state_dict")
        if state_dict is not None and version != local_version:
            policy.load_state_dict(state_dict)
            local_version = version
        env_cfg = StudentEnvConfig(
            task_type=spec.task_type,
            config_path=spec.config_path,
            budget_multiplier=args.budget_multiplier,
            horizon=args.horizon,
            budget_jitter_frac=args.budget_jitter_frac,
            device=device,
            seed=args.seed + worker_id + 100000 * (episode_index if episode_index is not None else 0),
        )
        env = StudentEnv(env_cfg)
        traj = run_episode(
            env,
            policy,
            spec,
            local_version if local_version >= 0 else 0,
            episode_index=episode_index,
            args=args,
            worker_id=worker_id,
            run_group=run_group,
            device=device,
        )
        result_queue.put(traj)


def compute_gae(
    trajectories: List[Trajectory],
    gamma: float,
    gae_lambda: float,
    lambda_cmdp: float,
) -> List[Transition]:
    all_transitions: List[Transition] = []
    for traj in trajectories:
        gae = 0.0
        for idx in reversed(range(len(traj.transitions))):
            t = traj.transitions[idx]
            mask = 0.0 if t.done else 1.0
            bootstrap = float(t.value_next if t.value_next is not None else 0.0)
            reward = t.reward - lambda_cmdp * t.cost
            delta = reward + gamma * bootstrap * mask - t.value
            gae = delta + gamma * gae_lambda * mask * gae
            t.advantage = gae
            t.return_ = gae + t.value
        all_transitions.extend(traj.transitions)
    return all_transitions


def barrier_penalty(transitions: Sequence[Transition], eta_min: float, eta_max: float, coef: float = 1e-3) -> torch.Tensor:
    if not transitions:
        return torch.zeros((), dtype=torch.float32)
    penalty = 0.0
    for t in transitions:
        eta = float(t.action_eta.item())
        u = float(t.action_u.item())
        penalty += -math.log(max(1e-6, eta - eta_min))
        penalty += -math.log(max(1e-6, eta_max - eta))
        penalty += -math.log(max(1e-6, u))
        penalty += -math.log(max(1e-6, 1.0 - u))
    penalty /= float(len(transitions))
    return torch.tensor(coef * penalty, dtype=torch.float32)


def ppo_update(
    policy: MaestroPolicy,
    optimizer: torch.optim.Optimizer,
    transitions: List[Transition],
    args: argparse.Namespace,
) -> Dict[str, float]:
    if not transitions:
        return {}
    device = next(policy.parameters()).device
    random.shuffle(transitions)
    advantages = torch.tensor([t.advantage for t in transitions], device=device, dtype=torch.float32)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    returns = torch.tensor([t.return_ for t in transitions], device=device, dtype=torch.float32)
    old_log_probs = torch.tensor([t.log_prob for t in transitions], device=device, dtype=torch.float32)

    total_actor = total_value = total_entropy = total_barrier = total_loss = 0.0
    total_mix_ent = total_usage_ent = total_mean_u = 0.0
    batches = 0
    for _ in range(args.ppo_epochs):
        for start in range(0, len(transitions), args.ppo_batch_size):
            mini_batch = transitions[start : start + args.ppo_batch_size]
            if not mini_batch:
                continue
            mb_idx = list(range(start, min(start + args.ppo_batch_size, len(transitions))))
            mb_adv = advantages[mb_idx]
            mb_returns = returns[mb_idx]
            mb_old_log_probs = old_log_probs[mb_idx]

            new_log_probs: List[torch.Tensor] = []
            values: List[torch.Tensor] = []
            mix_ents: List[torch.Tensor] = []
            usage_ents: List[torch.Tensor] = []

            for t in mini_batch:
                logp, val, mix_ent, usage_ent = policy.evaluate_actions(
                    t.g_model.to(device),
                    t.g_progress.to(device),
                    [z.to(device) for z in t.z_list],
                    t.action_w.to(device),
                    t.action_eta.to(device),
                    t.action_u.to(device),
                )
                new_log_probs.append(logp)
                values.append(val)
                mix_ents.append(mix_ent)
                usage_ents.append(usage_ent)

            log_probs_new = torch.stack(new_log_probs)
            values_new = torch.stack(values)
            ratios = (log_probs_new - mb_old_log_probs).exp()
            surr1 = ratios * mb_adv
            surr2 = torch.clamp(ratios, 1.0 - args.ppo_clip, 1.0 + args.ppo_clip) * mb_adv
            actor_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(values_new, mb_returns)
            entropy_term = (
                policy.config.mix_entropy_coef * torch.stack(mix_ents).mean()
                + policy.config.usage_entropy_coef * torch.stack(usage_ents).mean()
            )
            barrier = barrier_penalty(
                mini_batch,
                eta_min=policy.config.eta_min,
                eta_max=policy.config.eta_max,
                coef=policy.config.barrier_coef,
            )
            loss = actor_loss + args.value_coef * value_loss - args.entropy_coef * entropy_term + barrier.to(device)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
            optimizer.step()
            batches += 1
            total_actor += float(actor_loss.item())
            total_value += float(value_loss.item())
            total_entropy += float(entropy_term.item())
            total_barrier += float(barrier.item())
            total_loss += float(loss.item())
            total_mix_ent += float(torch.stack(mix_ents).mean().item())
            total_usage_ent += float(torch.stack(usage_ents).mean().item())
            total_mean_u += float(torch.stack([t.action_u for t in mini_batch]).mean().item())

    if batches == 0:
        return {}
    return {
        "actor_loss": total_actor / batches,
        "value_loss": total_value / batches,
        "entropy_term": total_entropy / batches,
        "barrier": total_barrier / batches,
        "total_loss": total_loss / batches,
        "mix_entropy": total_mix_ent / batches,
        "usage_entropy": total_usage_ent / batches,
        "mean_u": total_mean_u / batches,
        "batches": float(batches),
    }


def update_lambda(lambda_cmdp: float, trajectories: List[Trajectory], eta_lambda: float) -> float:
    if not trajectories:
        return lambda_cmdp
    for traj in trajectories:
        budget = traj.budget0 if traj.budget0 is not None else traj.episode_cost
        violation = traj.episode_cost - budget
        lambda_cmdp = max(0.0, lambda_cmdp + eta_lambda * violation)
    return lambda_cmdp


def save_checkpoint(
    policy: MaestroPolicy,
    optimizer: torch.optim.Optimizer | None,
    lambda_cmdp: float,
    log_dir: Path,
    step: int,
    episodes_used: int | None = None,
    update_index: int | None = None,
    version: int | None = None,
) -> None:
    ckpt = {
        "policy_state": {k: v.cpu() for k, v in policy.state_dict().items()},
        "lambda_cmdp": lambda_cmdp,
        "step": step,
    }
    if optimizer is not None:
        ckpt["optimizer_state"] = optimizer.state_dict()
    if episodes_used is not None:
        ckpt["episodes_used"] = episodes_used
    if update_index is not None:
        ckpt["update_index"] = update_index
    if version is not None:
        ckpt["version"] = version
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"maestro_policy_step{step}.pt"
    torch.save(ckpt, path)


def load_checkpoint(
    path: Path, policy: MaestroPolicy, optimizer: torch.optim.Optimizer | None
) -> Dict[str, int | float]:
    """Load a checkpoint onto policy/optimizer and return resume metadata."""
    ckpt = torch.load(path, map_location="cpu")
    policy_state = ckpt.get("policy_state")
    if policy_state:
        policy.load_state_dict(policy_state)
    if optimizer is not None and "optimizer_state" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        except Exception as exc:  # pragma: no cover - best-effort resume
            print(f"[warn] Failed to load optimizer state from {path}: {exc}", flush=True)
    return {
        "lambda_cmdp": float(ckpt.get("lambda_cmdp", 0.0)),
        "step": int(ckpt.get("step", 0)),
        "episodes_used": int(ckpt.get("episodes_used", 0)),
        "update_index": int(ckpt.get("update_index", 0)),
        "version": int(ckpt.get("version", 0)),
    }


def main() -> None:
    args = parse_args()
    run_stamp = args.run_name or time.strftime("%Y%m%d_%H%M%S")
    base_log_dir = Path(args.log_dir)
    log_dir = base_log_dir / run_stamp
    mp.set_start_method("spawn", force=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    episode_summary_dir = log_dir / "episode_summaries"
    episode_summary_dir.mkdir(parents=True, exist_ok=True)
    config_snapshot_dir = log_dir / "config_snapshots"
    config_snapshot_dir.mkdir(parents=True, exist_ok=True)
    print(f"[main] logging to {log_dir}")
    policy_config = MaestroPolicyConfig()
    git_rev = None
    try:
        git_rev = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(Path(__file__).resolve().parent.parent))
            .decode()
            .strip()
        )
    except Exception:
        git_rev = None

    def spawn_tmux_for_episode(ep_path: Path, ep_num: int) -> None:
        """Start a tmux session that tails the episode summary."""
        if args.tmux_episodes == 0:
            return
        if args.tmux_episodes > 0 and ep_num > args.tmux_episodes:
            return
        session_name = f"maestro_ep_{ep_num}"
        cmd = f"tail -n +1 -f '{ep_path}'"
        try:
            subprocess.run(
                ["tmux", "kill-session", "-t", session_name],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                ["tmux", "new-session", "-d", "-s", session_name, "bash", "-lc", cmd],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"[tmux] session {session_name} tailing {ep_path}", flush=True)
        except FileNotFoundError:
            print("[tmux] tmux not found; skipping tmux session creation.", flush=True)
        except subprocess.CalledProcessError as exc:
            print(f"[tmux] failed to launch session {session_name}: {exc}", flush=True)

    gpu_ids = [int(x) for x in args.gpu_ids.split()] if args.gpu_ids.strip() else []
    if gpu_ids and torch.cuda.is_available():
        if torch.cuda.device_count() < len(gpu_ids):
            raise ValueError(
                f"Requested {len(gpu_ids)} GPUs but only {torch.cuda.device_count()} visible after CUDA_VISIBLE_DEVICES."
            )
    if not gpu_ids or not torch.cuda.is_available():
        print("[main] No valid GPUs requested/available, falling back to CPU.", flush=True)
    workers_per_gpu = max(1, args.workers_per_gpu)
    num_workers = workers_per_gpu * (len(gpu_ids) if gpu_ids else 1)
    specs = build_episode_pool(args)
    if not specs:
        raise ValueError("No configs found for MAESTRO meta-training.")
    prepare_datasets_once(specs)
    print(
        f"[main] launching {num_workers} worker(s) "
        f"(workers_per_gpu={workers_per_gpu}); requested GPUs: {gpu_ids if gpu_ids else 'cpu-only'}"
    )
    # Snapshot configs for reproducibility
    for cfg_path in set([s.config_path for s in specs]):
        try:
            shutil.copy(cfg_path, config_snapshot_dir / Path(cfg_path).name)
        except Exception:
            pass
    manifest_path = log_dir / "run_manifest.json"
    manifest: Dict[str, object] = {
        "args": vars(args),
        "resolved_log_dir": str(log_dir),
        "timestamp": run_stamp,
        "gpu_ids": gpu_ids,
        "specs": [vars(s) for s in specs],
        "git_rev": git_rev,
        "resume_from": args.resume_from,
    }
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    wandb_run = None
    wandb_config = {
        "hyperparams": {
            k: getattr(args, k)
            for k in [
                "num_episodes",
                "horizon",
                "budget_multiplier",
                "ppo_epochs",
                "ppo_batch_size",
                "replay_capacity",
                "gamma",
                "gae_lambda",
                "lr",
                "entropy_coef",
                "value_coef",
                "max_grad_norm",
                "ppo_clip",
                "lambda_lr",
                "budget_jitter_frac",
                "seed",
                "eval_interval",
                "update_interval_episodes",
            ]
        },
        "policy": asdict(policy_config),
        "system": {
            "gpu_ids": gpu_ids,
            "git_rev": git_rev,
            "run_stamp": run_stamp,
            "timestamp": time.time(),
        },
        "num_class_configs": len(args.class_configs),
        "num_det_configs": len(args.det_configs),
        "num_ner_configs": len(args.ner_configs),
        "env_specs": [vars(s) for s in specs],
    }

    if args.wandb:
        try:
            import wandb

            wandb_run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                group=args.wandb_group or args.run_name or run_stamp,
                name=args.run_name or run_stamp,
                mode=args.wandb_mode,
                config=wandb_config,
            )
        except Exception as exc:  # pragma: no cover
            print(f"[warn] Failed to initialize wandb: {exc}", flush=True)
            wandb_run = None

    def log_wandb(data: Dict[str, object], step: int | None = None) -> None:
        if wandb_run is None:
            return
        try:
            import wandb

            wandb.log(data, step=step)
        except Exception as exc:  # pragma: no cover
            print(f"[warn] wandb log failed: {exc}", flush=True)

    manager = mp.Manager()
    episode_queue: mp.Queue = manager.Queue()
    result_queue: mp.Queue = manager.Queue()
    param_store = manager.dict()

    policy = MaestroPolicy(policy_config)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    lambda_cmdp = 0.0
    resume_meta = {"lambda_cmdp": 0.0, "step": 0, "episodes_used": 0, "update_index": 0, "version": 0}
    if args.resume_from:
        ckpt_path = Path(args.resume_from).expanduser()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")
        resume_meta = load_checkpoint(ckpt_path, policy, optimizer)
        lambda_cmdp = resume_meta.get("lambda_cmdp", 0.0) or 0.0
        print(
            f"[resume] loaded checkpoint {ckpt_path} "
            f"(step={resume_meta.get('step')}, episodes={resume_meta.get('episodes_used')}, "
            f"version={resume_meta.get('version')})",
            flush=True,
        )

    param_store["state_dict"] = {k: v.cpu() for k, v in policy.state_dict().items()}
    param_store["version"] = resume_meta.get("version", 0)

    remaining_episodes = max(0, args.num_episodes - int(resume_meta.get("episodes_used", 0)))
    start_episode_index = int(resume_meta.get("episodes_used", 0)) + 1
    if remaining_episodes == 0:
        print("[main] resume checkpoint already reached requested num_episodes; nothing to do.", flush=True)
        return

    enqueue_episodes(
        episode_queue,
        specs,
        remaining_episodes,
        num_workers=num_workers,
        seed=args.seed,
        start_index=start_episode_index,
    )

    workers: List[mp.Process] = []
    for wid in range(num_workers):
        mapped = wid % len(gpu_ids) if gpu_ids else None
        requested_gpu = gpu_ids[mapped] if gpu_ids else None
        if requested_gpu is not None:
            print(f"[main] worker {wid} -> device cuda:{requested_gpu}")
        else:
            print(f"[main] worker {wid} -> cpu")
        p = mp.Process(
            target=worker_loop,
            args=(wid, gpu_ids, episode_queue, result_queue, param_store, args, policy_config, run_stamp),
        )
        p.start()
        workers.append(p)

    episodes_used = int(resume_meta.get("episodes_used", 0))
    total_steps = int(resume_meta.get("step", 0))
    last_update = time.time()
    last_update_episode = episodes_used
    window_rewards: List[float] = []
    window_costs: List[float] = []
    last_info = {}
    update_count = int(resume_meta.get("update_index", 0))
    transition_log = log_dir / "transitions.jsonl"
    eval_log = log_dir / "eval_metrics.jsonl"
    rollout: List[Transition] = []
    target_version = param_store.get("version", 0)
    max_budget_violation = 0.0
    sample_prob = float(os.environ.get("MAESTRO_TRANSITION_SAMPLE_PROB", "0.05"))
    sample_prob = max(0.0, min(1.0, sample_prob))
    last_episode_time = time.time()

    recent_infos: List[Dict] = []
    while episodes_used < args.num_episodes:
        traj: Trajectory = result_queue.get()
        if traj.policy_version is not None and traj.policy_version != target_version:
            print(
                f"[warn] trajectory from policy v{traj.policy_version} (current v{target_version}); will include but may be slightly off-policy.",
                flush=True,
            )
            # Skip stale data but count the episode to avoid hanging if workers have progressed.
            episodes_used += 1
            continue
        now = time.time()
        episode_dt = now - last_episode_time
        last_episode_time = now
        episodes_used += 1
        total_steps += len(traj.transitions)
        window_rewards.append(traj.episode_reward)
        window_costs.append(traj.episode_cost)
        lambda_cmdp = update_lambda(lambda_cmdp, [traj], args.lambda_lr)
        budget0 = traj.budget0 or traj.episode_cost
        violation = traj.episode_cost - budget0
        ep_num = traj.episode_index or episodes_used
        if violation > 0:
            max_budget_violation = max(max_budget_violation, violation)
            print(
                f"[budget] episode {ep_num} exceeded budget by {violation:.1f} examples (B0={budget0}, cost={traj.episode_cost})",
                flush=True,
            )
        if traj.transitions:
            last_info = traj.transitions[-1].info or {}
            recent_infos.append({"task_type": traj.spec.task_type, **last_info, "budget_violation": violation})
        else:
            last_info = {}
        # Per-episode summary + optional tmux tail + wandb logging
        episode_summary = {
            "episode": {
                "index": episodes_used,
                "task_type": traj.spec.task_type,
                "config_path": traj.spec.config_path,
                "policy_version": traj.policy_version,
                "num_steps": len(traj.transitions),
                "episode_reward": traj.episode_reward,
                "episode_cost": traj.episode_cost,
                "duration_sec": episode_dt,
            },
            "budget": {
                "budget0": budget0,
                "spent": traj.episode_cost,
                "violation": violation,
                "remaining": last_info.get("remaining_budget"),
                "jitter_frac": args.budget_jitter_frac,
            },
            "metrics": {
                "macro_acc": last_info.get("macro_acc"),
                "total_loss": last_info.get("total_loss"),
                "mix_entropy": last_info.get("mix_entropy"),
                "barrier_penalty": last_info.get("barrier_penalty"),
                "per_group_scores": last_info.get("per_group_scores"),
            },
            "action": {
                "lr": last_info.get("lr"),
                "usage": last_info.get("usage"),
                "mix": last_info.get("mix"),
            },
            "model": {
                "num_params": last_info.get("model_num_params"),
                "flops_est": last_info.get("model_flops_est"),
            },
            "data": {
                "num_groups": last_info.get("num_groups"),
                "group_names": last_info.get("group_names"),
            },
        }
        ep_path = episode_summary_dir / f"ep_{ep_num:05d}.json"
        with ep_path.open("w", encoding="utf-8") as f:
            json.dump(episode_summary, f, indent=2)
        spawn_tmux_for_episode(ep_path, ep_num)
        log_wandb(
            {
                "episode/index": ep_num,
                "episode/task_type": traj.spec.task_type,
                "episode/config_path": traj.spec.config_path,
                "episode/policy_version": traj.policy_version,
                "episode/reward": traj.episode_reward,
                "episode/cost": traj.episode_cost,
                "episode/duration_sec": episode_dt,
                "budget/budget0": budget0,
                "budget/spent": traj.episode_cost,
                "budget/violation": violation,
                "budget/remaining": last_info.get("remaining_budget"),
                "budget/lambda_cmdp": lambda_cmdp,
                "metrics/macro_acc": last_info.get("macro_acc"),
                "metrics/total_loss": last_info.get("total_loss"),
                "metrics/mix_entropy": last_info.get("mix_entropy"),
                "metrics/barrier_penalty": last_info.get("barrier_penalty"),
                "action/lr": last_info.get("lr"),
                "action/usage": last_info.get("usage"),
                "data/num_groups": last_info.get("num_groups"),
                "data/group_names": last_info.get("group_names"),
                "model/num_params": last_info.get("model_num_params"),
                "model/flops_est": last_info.get("model_flops_est"),
                "budget/max_violation_so_far": max_budget_violation,
                "episode/avg_reward_window": sum(window_rewards) / max(1, len(window_rewards)),
                "episode/avg_cost_window": sum(window_costs) / max(1, len(window_costs)),
                **{
                    f"metrics/per_group/{k}": v
                    for k, v in (last_info.get("per_group_scores") or {}).items()
                },
            },
            step=episodes_used,
        )
        # Log transitions for diagnostics / Markov probes
        with transition_log.open("a", encoding="utf-8") as f:
            for idx, t in enumerate(traj.transitions):
                rec = {
                    "episode": ep_num,
                    "task_type": traj.spec.task_type,
                    "config_path": traj.spec.config_path,
                    "step": idx,
                    "reward": t.reward,
                    "cost": t.cost,
                    "done": t.done,
                    "action_w": t.action_w.tolist(),
                    "action_eta": t.action_eta.item(),
                    "action_u": t.action_u.item(),
                    "info": t.info,
                    "g_model": t.g_model.tolist(),
                    "g_progress": t.g_progress.tolist(),
                    "z_mean": torch.stack(t.z_list).mean(dim=0).tolist() if t.z_list else [],
                }
                json.dump(rec, f)
                f.write("\n")

        compute_gae([traj], args.gamma, args.gae_lambda, lambda_cmdp)
        if sample_prob > 0 and traj.transitions and random.random() < sample_prob:
            t = random.choice(traj.transitions)
            z_mean_val = None
            z_std_val = None
            if t.z_list:
                z_stack = torch.stack(t.z_list)
                z_mean_t = z_stack.mean(dim=0)
                z_mean_val = float(z_mean_t.mean().item())
                z_std_val = float(z_mean_t.std().item())
            log_wandb(
                {
                    "sample/episode": ep_num,
                    "sample/reward": t.reward,
                    "sample/cost": t.cost,
                    "sample/action_w": t.action_w.tolist(),
                    "sample/action_eta": float(t.action_eta.item()),
                    "sample/action_u": float(t.action_u.item()),
                    "sample/log_prob": float(t.log_prob),
                    "sample/value": float(t.value),
                    "sample/advantage": float(t.advantage if t.advantage is not None else 0.0),
                    "sample/return": float(t.return_ if t.return_ is not None else 0.0),
                    "sample/done": bool(t.done),
                    "sample/info_macro_acc": (t.info or {}).get("macro_acc"),
                    "sample/info_remaining_budget": (t.info or {}).get("remaining_budget"),
                    "sample/info_spent": (t.info or {}).get("spent"),
                    "sample/info_total_loss": (t.info or {}).get("total_loss"),
                    "sample/info_lr": (t.info or {}).get("lr"),
                    "sample/info_usage": (t.info or {}).get("usage"),
                    "sample/info_mix_entropy": (t.info or {}).get("mix_entropy"),
                    "sample/info_barrier_penalty": (t.info or {}).get("barrier_penalty"),
                    "sample/g_model_norm": float(t.g_model.norm().item()),
                    "sample/g_model_mean": float(t.g_model.mean().item()),
                    "sample/g_progress_mean": float(t.g_progress.mean().item()),
                    "sample/z_mean_mean": z_mean_val,
                    "sample/z_mean_std": z_std_val,
                },
                step=episodes_used,
            )
        rollout.extend(traj.transitions)

        should_update = False
        if len(rollout) >= args.ppo_batch_size:
            should_update = True
        elif (episodes_used - last_update_episode) >= args.update_interval_episodes and len(rollout) > 0:
            should_update = True
        elif episodes_used == args.num_episodes and len(rollout) > 0:
            should_update = True
        if should_update:
            diag_batch = rollout[: min(256, len(rollout))]
            ppo_stats = ppo_update(policy, optimizer, rollout, args)
            target_version += 1
            param_store["state_dict"] = {k: v.cpu() for k, v in policy.state_dict().items()}
            param_store["version"] = target_version
            save_checkpoint(
                policy,
                optimizer,
                lambda_cmdp,
                log_dir,
                total_steps,
                episodes_used=episodes_used,
                update_index=update_count,
                version=target_version,
            )
            avg_reward = sum(window_rewards) / max(1, len(window_rewards))
            avg_cost = sum(window_costs) / max(1, len(window_costs))
            update_count += 1
            info_str = ""
            if last_info:
                macro = last_info.get("macro_acc")
                remaining = last_info.get("remaining_budget")
                if macro is not None:
                    info_str += f" macro={macro:.3f}"
                if remaining is not None:
                    info_str += f" remaining={remaining}"
                info_str += f" budget_violation={violation:.1f}"
            dt_update = time.time() - last_update
            print(
                f"[update] episodes={episodes_used}/{args.num_episodes} "
                f"steps={total_steps} "
                f"avg_reward={avg_reward:.4f} avg_cost={avg_cost:.1f} "
                f"lambda_cmdp={lambda_cmdp:.4f} "
                f"dt={dt_update:.1f}s"
                f"{info_str}"
            )
            log_wandb(
                {
                    "update/index": update_count,
                    "update/episodes_used": episodes_used,
                    "update/total_steps": total_steps,
                    "update/avg_reward": avg_reward,
                    "update/avg_cost": avg_cost,
                    "update/lambda_cmdp": lambda_cmdp,
                    "budget/max_violation_so_far": max_budget_violation,
                    "update/dt": dt_update,
                    **{f"ppo/{k}": v for k, v in (ppo_stats or {}).items()},
                },
                step=episodes_used,
            )
            if update_count % 100 == 0 and diag_batch:
                device = next(policy.parameters()).device
                w_ents: List[float] = []
                u_means: List[float] = []
                with torch.no_grad():
                    for t in diag_batch:
                        logp, _, mix_ent, _ = policy.evaluate_actions(
                            t.g_model.to(device),
                            t.g_progress.to(device),
                            [z.to(device) for z in t.z_list],
                            t.action_w.to(device),
                            t.action_eta.to(device),
                            t.action_u.to(device),
                        )
                        _ = logp  # unused; evaluate_actions returns logp for completeness
                        w_ents.append(float(mix_ent.item()))
                        u_means.append(float(t.action_u.mean().item()))
                if w_ents and u_means:
                    mean_w_ent = sum(w_ents) / len(w_ents)
                    mean_u = sum(u_means) / len(u_means)
                    print(f"[diag] update={update_count} mix_entropy={mean_w_ent:.4f} mean_u={mean_u:.4f}")
                    log_wandb(
                        {
                            "diag/mix_entropy": mean_w_ent,
                            "diag/mean_u": mean_u,
                        },
                        step=episodes_used,
                    )
            last_update_episode = episodes_used
            last_update = time.time()
            window_rewards.clear()
            window_costs.clear()
            rollout.clear()

        if episodes_used % max(1, args.eval_interval) == 0 and recent_infos:
            # lightweight eval summary from collected infos
            by_task: Dict[str, List[float]] = {}
            by_group: Dict[str, List[float]] = {}
            budgets: List[float] = []
            spent: List[float] = []
            for rec in recent_infos:
                tt = rec.get("task_type", "unknown")
                macro = rec.get("macro_acc")
                if macro is not None:
                    by_task.setdefault(tt, []).append(float(macro))
                per_group = rec.get("per_group_scores") or {}
                for g, v in per_group.items():
                    by_group.setdefault(g, []).append(float(v))
                if rec.get("remaining_budget") is not None and rec.get("budget0") is not None:
                    budgets.append(float(rec.get("budget0")))
                    spent.append(float(rec.get("budget0") - rec.get("remaining_budget")))
            summary = {
                "episode": episodes_used,
                "lambda_cmdp": lambda_cmdp,
                "avg_macro_by_task": {k: sum(v) / max(1, len(v)) for k, v in by_task.items()},
                "avg_macro_by_group": {k: sum(v) / max(1, len(v)) for k, v in by_group.items()},
                "avg_budget_used_frac": (sum(spent) / sum(budgets)) if budgets and sum(budgets) > 0 else None,
                "timestamp": time.time(),
            }
            with eval_log.open("a", encoding="utf-8") as f:
                json.dump(summary, f)
                f.write("\n")
            log_wandb(
                {
                    "eval/episode": summary["episode"],
                    "eval/lambda_cmdp": summary["lambda_cmdp"],
                    "eval/avg_budget_used_frac": summary["avg_budget_used_frac"],
                    **{f"eval/avg_macro/{k}": v for k, v in summary["avg_macro_by_task"].items()},
                    **{f"eval/avg_macro_group/{k}": v for k, v in summary["avg_macro_by_group"].items()},
                },
                step=episodes_used,
            )
            recent_infos.clear()

    for p in workers:
        p.join(timeout=5)

    final_ckpt = log_dir / "maestro_policy_final.pt"
    torch.save({k: v.cpu() for k, v in policy.state_dict().items()}, final_ckpt)
    if wandb_run is not None:
        try:
            wandb_run.finish()
        except Exception:
            pass
    print(
        f"MAESTRO meta-training complete. Checkpoints saved to: {log_dir}. "
        f"Max budget violation observed: {max_budget_violation:.1f}"
    )


if __name__ == "__main__":
    main()
