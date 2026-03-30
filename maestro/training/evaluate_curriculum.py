"""Evaluate curriculum schedules (including MAESTRO) on a single config/seed."""

from __future__ import annotations

import argparse
import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from maestro.rl import StudentEnv, StudentEnvConfig
from maestro.rl.maestro_policy import MaestroPolicy, MaestroPolicyConfig
from maestro.training.curriculum_schedulers import SegmentMetrics, get_scheduler
from maestro.training.train_supervised import (
    load_config,
    evaluate as eval_classification,
    evaluate_by_difficulty as eval_classif_by_diff,
)
from maestro.training.train_shapes_detection import (
    run_epoch as run_detection_epoch,
    evaluate_detection_by_difficulty as eval_detection_by_diff,
)
from maestro.training.train_ner import run_epoch as run_ner_epoch, evaluate_ner_by_difficulty


def _task_type_from_config(config: Dict) -> str:
    dataset_name = (config.get("dataset", {}).get("name") or "").lower()
    model_name = (config.get("model", {}).get("name") or "").lower()
    if dataset_name.startswith("shapes"):
        return "detection"
    if dataset_name.startswith("atis") or "tagger" in model_name or config.get("dataset", {}).get("num_tags"):
        return "ner"
    return "classification"


def _difficulty_scores_for_groups(group_names: List[str]) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for idx, name in enumerate(group_names):
        key = name.lower()
        if "easy" in key:
            scores[name] = 0.1
        elif "medium" in key or "med" in key:
            scores[name] = 0.5
        elif "hard" in key:
            scores[name] = 0.9
        else:
            scores[name] = float(idx + 1)
    return scores


def _make_run_id(seed: int | None, suffix: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if seed is None:
        return f"{stamp}_{suffix}"
    return f"{stamp}_seed{seed}_{suffix}"


def _resolve_results_root(results_root: Optional[str]) -> Path:
    if results_root:
        return Path(results_root)
    env_root = os.environ.get("MAESTRO_RESULTS_ROOT")
    return Path(env_root) if env_root else Path("results")


def _build_output_path(result: Dict, results_root: Path) -> Path:
    dataset = str(result.get("dataset", "unknown"))
    model = str(result.get("model", "unknown"))
    variant = str(result.get("variant", ""))
    curriculum = result.get("curriculum")
    suffix = variant if not curriculum or curriculum == "standard" else f"{variant}_{curriculum}"
    base_dir = results_root
    if curriculum and curriculum != "standard":
        base_dir = results_root / "curriculum"
    out_dir = base_dir / dataset / model / suffix
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = result.get("run_id")
    if not run_id:
        run_id = _make_run_id(result.get("seed"), suffix)
        result["run_id"] = run_id
    return out_dir / f"{run_id}.json"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load_policy_checkpoint(path: str, device: torch.device) -> tuple[Dict[str, torch.Tensor], Dict[str, int | float | str]]:
    raw = torch.load(path, map_location=device)
    meta: Dict[str, int | float | str] = {"policy_path": path}
    if isinstance(raw, dict) and "policy_state" in raw:
        state_dict = raw["policy_state"]
        if "step" in raw:
            meta["policy_step"] = int(raw["step"])
        if "episodes_used" in raw:
            meta["policy_episodes_used"] = int(raw["episodes_used"])
        if "update_index" in raw:
            meta["policy_update_index"] = int(raw["update_index"])
        if "version" in raw:
            meta["policy_version"] = int(raw["version"])
        return state_dict, meta
    if not isinstance(raw, dict):
        raise ValueError(f"Unsupported checkpoint payload in {path}")
    return raw, meta


def _evaluate_overall(
    env: StudentEnv,
    task_type: str,
    config: Dict,
) -> Dict[str, float]:
    device = env.device
    if task_type == "classification":
        acc = eval_classification(env.model, env._val_loader, device)
        return {"val_acc": float(acc)}
    if task_type == "detection":
        training_cfg = config.get("training", {})
        weights = {
            "coord": training_cfg.get("lambda_coord", 5.0),
            "obj": training_cfg.get("lambda_obj", 1.0),
            "noobj": training_cfg.get("lambda_noobj", 0.5),
            "cls": training_cfg.get("lambda_cls", 1.0),
        }
        stats = run_detection_epoch(
            model=env.model,
            loader=env._val_loader,
            optimizer=None,
            device=device,
            num_classes=config.get("dataset", {}).get("num_classes", 3),
            weights=weights,
            compute_det_acc=True,
        )
        return {"val_map50": float(stats.get("map50", 0.0)), "val_map5095": float(stats.get("map5095", 0.0))}
    # ner
    training_cfg = config.get("training", {})
    label_pad_id = config.get("dataset", {}).get("label_pad_id", -100)
    id_to_label = getattr(env.train_dataset, "label_to_id_inv", {})
    o_tag_id = training_cfg.get("o_tag_id")

    def loss_fn(logits: torch.Tensor, labels: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        B, T, C = logits.shape
        return nn.functional.cross_entropy(
            logits.view(B * T, C),
            labels.view(B * T),
            ignore_index=label_pad_id,
            reduction="mean",
        )

    stats = run_ner_epoch(
        model=env.model,
        loader=env._val_loader,
        optimizer=None,
        device=device,
        loss_fn=loss_fn,
        label_pad_id=label_pad_id,
        id_to_label=id_to_label,
        o_tag_id=o_tag_id,
        confidence_threshold=training_cfg.get("ner_confidence_threshold", 0.0),
        min_span_len=training_cfg.get("min_entity_length", 1),
        max_span_len=training_cfg.get("max_entity_length"),
    )
    return {
        "val_loss": float(stats.get("loss", 0.0)),
        "val_token_acc": float(stats.get("token_acc", 0.0)),
        "val_macro_f1": float(stats.get("macro_f1", 0.0)),
        "val_micro_f1": float(stats.get("micro_f1", 0.0)),
        "val_span_precision": float(stats.get("span_precision", 0.0)),
        "val_span_recall": float(stats.get("span_recall", 0.0)),
        "val_span_f1": float(stats.get("span_f1", 0.0)),
    }


def run_curriculum(config_path: str, curriculum: str, seed: int, args: argparse.Namespace) -> Path:
    config = load_config(config_path)
    config.setdefault("training", {})["seed"] = seed

    task_type = _task_type_from_config(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _set_seed(seed)

    num_epochs = int(config.get("training", {}).get("num_epochs", 1))
    horizon = args.horizon if args.horizon is not None else num_epochs

    env_cfg = StudentEnvConfig(
        task_type=task_type,
        config_path=config_path,
        device=device,
        horizon=horizon,
        budget_multiplier=args.budget_multiplier,
        seed=seed,
        budget_jitter_frac=args.budget_jitter_frac,
        classification_groups=args.classification_groups,
        ner_metric=args.ner_metric,
        budget_mode=args.budget_mode,
        shuffle_groups=args.shuffle_groups,
    )
    env = StudentEnv(env_cfg)

    g_model, g_progress, z_list = env.reset()
    if not args.skip_group_check:
        group_set = {name.lower() for name in env.group_names}
        if group_set != {"easy", "medium", "hard"}:
            raise ValueError(f"Expected 3 difficulty groups (easy/medium/hard); got {env.group_names}")

    policy = None
    policy_meta: Dict[str, int | float | str] = {}
    if curriculum == "maestro":
        if not args.policy_path:
            raise ValueError("--policy-path is required when curriculum=maestro")
        policy = MaestroPolicy(MaestroPolicyConfig()).to(device)
        state_dict, policy_meta = _load_policy_checkpoint(args.policy_path, device)
        policy.load_state_dict(state_dict)
        policy.eval()

    scheduler = None
    curriculum_name = curriculum
    standard_weights = None
    if curriculum_name == "standard":
        sizes = env._dataset_sizes_by_group()
        total = sum(sizes.values()) or 1
        standard_weights = [sizes.get(name, 0) / total for name in env.group_names]
        if sum(standard_weights) <= 0:
            standard_weights = [1.0 / max(1, len(env.group_names)) for _ in env.group_names]
    elif curriculum_name != "maestro":
        scheduler = get_scheduler(
            name=curriculum_name,
            dataset_names=env.group_names,
            difficulty_scores=_difficulty_scores_for_groups(env.group_names),
            total_segments=horizon,
            base_lr=config.get("training", {}).get("learning_rate", 1e-3),
            usage=args.usage,
        )

    history: List[Dict] = []
    curriculum_history: List[Dict] = []
    prev_segment_metrics: SegmentMetrics | None = None
    best_metric = float("-inf")
    final_overall: Dict[str, float] = {}

    for seg_idx in range(horizon):
        if curriculum == "maestro":
            if args.maestro_action_seed is not None and args.maestro_action_mode == "stochastic":
                action_seed = int(args.maestro_action_seed) + seg_idx
                torch.manual_seed(action_seed)
                torch.cuda.manual_seed_all(action_seed)
            if args.maestro_action_mode == "mean":
                action = policy.act_mean(g_model, g_progress, z_list)
            else:
                action = policy.act(g_model, g_progress, z_list)
            w_t = action.w
            eta_t = action.eta
            u_t = action.u
            weights_dict = {name: float(w) for name, w in zip(env.group_names, w_t.detach().cpu().tolist())}
            curriculum_history.append(
                {"epoch": seg_idx + 1, "weights": weights_dict, "lr": float(eta_t), "usage": float(u_t)}
            )
        elif curriculum == "standard":
            weights = standard_weights or []
            new_lr = config.get("training", {}).get("learning_rate", 1e-3)
            usage = args.usage
            weights_dict = {name: float(w) for name, w in zip(env.group_names, weights)}
            curriculum_history.append(
                {"epoch": seg_idx + 1, "weights": weights_dict, "lr": float(new_lr), "usage": float(usage)}
            )
            w_t = torch.tensor(weights, device=device, dtype=torch.float32)
            eta_t = torch.tensor(new_lr, device=device, dtype=torch.float32)
            u_t = torch.tensor(usage, device=device, dtype=torch.float32)
        else:
            weights, new_lr, usage = scheduler.step(prev_segment_metrics)
            weights_dict = {name: float(w) for name, w in zip(env.group_names, weights)}
            curriculum_history.append(
                {"epoch": seg_idx + 1, "weights": weights_dict, "lr": float(new_lr), "usage": float(usage)}
            )
            w_t = torch.tensor(weights, device=device, dtype=torch.float32)
            eta_t = torch.tensor(new_lr, device=device, dtype=torch.float32)
            u_t = torch.tensor(usage, device=device, dtype=torch.float32)

        g_model, g_progress, z_list, _reward, _cost, done, info = env.step(w_t, eta_t, u_t)
        overall_stats = _evaluate_overall(env, task_type, config)
        final_overall = overall_stats

        if task_type == "classification":
            metric_val = overall_stats.get("val_acc", 0.0)
            history.append(
                {
                    "epoch": seg_idx + 1,
                    "train_loss": info.get("total_loss") if info else None,
                    "val_acc": metric_val,
                }
            )
        elif task_type == "detection":
            metric_val = overall_stats.get("val_map50", 0.0)
            history.append(
                {
                    "epoch": seg_idx + 1,
                    "train_loss": info.get("total_loss") if info else None,
                    "val_map50": metric_val,
                    "val_map5095": overall_stats.get("val_map5095", 0.0),
                }
            )
        else:
            metric_val = overall_stats.get("val_span_f1", 0.0)
            history.append({"epoch": seg_idx + 1, **overall_stats})

        best_metric = max(best_metric, float(metric_val))

        if scheduler is not None:
            per_group = (info or {}).get("per_group_scores") or {}
            prev_segment_metrics = SegmentMetrics(
                per_dataset_score=per_group,
                macro_score=float(metric_val),
                segment_idx=seg_idx,
            )

        if done:
            break

    training_cfg = config.get("training", {})
    batch_size = training_cfg.get("batch_size", 32)
    num_workers = training_cfg.get("num_workers", 0)
    diff_metrics = None
    if task_type == "classification":
        diff_metrics = eval_classif_by_diff(
            model=env.model,
            dataset=env.train_dataset,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
        )
    elif task_type == "detection":
        weights = {
            "coord": training_cfg.get("lambda_coord", 5.0),
            "obj": training_cfg.get("lambda_obj", 1.0),
            "noobj": training_cfg.get("lambda_noobj", 0.5),
            "cls": training_cfg.get("lambda_cls", 1.0),
        }
        diff_metrics = eval_detection_by_diff(
            model=env.model,
            dataset=env.train_dataset,
            device=device,
            num_classes=config.get("dataset", {}).get("num_classes", 3),
            weights=weights,
            batch_size=batch_size,
            num_workers=num_workers,
        )
    elif task_type == "ner":
        diff_metrics = evaluate_ner_by_difficulty(
            model=env.model,
            dataset=env.train_dataset,
            device=device,
            pad_id=env.dataset_cfg.get("padding_idx", 0),
            label_pad_id=env.dataset_cfg.get("label_pad_id", -100),
            batch_size=batch_size,
            num_workers=num_workers,
            id_to_label=getattr(env.train_dataset, "label_to_id_inv", {}),
            o_tag_id=training_cfg.get("o_tag_id"),
            confidence_threshold=training_cfg.get("ner_confidence_threshold", 0.0),
            min_span_len=training_cfg.get("min_entity_length", 1),
            max_span_len=training_cfg.get("max_entity_length"),
        )

    per_group_scores = (info or {}).get("per_group_scores") or {}
    acc_macro = env.current_macro
    if diff_metrics is not None:
        if task_type == "ner":
            per_group_scores = diff_metrics.get("per_difficulty_span_f1", {})
            acc_macro = diff_metrics.get("macro_span_f1", acc_macro)
        else:
            per_group_scores = diff_metrics.get("per_difficulty", {})
            acc_macro = diff_metrics.get("macro_accuracy", acc_macro)
    acc_easy = per_group_scores.get("easy")
    acc_medium = per_group_scores.get("medium")
    acc_hard = per_group_scores.get("hard")

    result_curriculum = args.curriculum_label or curriculum_name
    result: Dict[str, object] = {
        "dataset": config.get("dataset", {}).get("name"),
        "model": config.get("model", {}).get("name"),
        "variant": "noisy",
        "curriculum": result_curriculum,
        "curriculum_family": curriculum_name,
        "config": config,
        "epochs": horizon,
        "history": history,
        "curriculum_history": curriculum_history if curriculum_name != "standard" else None,
        "seed": seed,
        "difficulty_accuracies": per_group_scores,
        "difficulty_macro_accuracy": acc_macro,
        "acc_easy": acc_easy,
        "acc_medium": acc_medium,
        "acc_hard": acc_hard,
        "eval_profile": args.eval_profile,
    }
    if curriculum_name == "maestro":
        result["maestro_action_mode"] = args.maestro_action_mode
        result["maestro_action_seed"] = args.maestro_action_seed
        result.update(policy_meta)

    if task_type == "classification":
        final_acc = float(final_overall.get("val_acc", 0.0))
        result.update(
            {
                "task": "classification",
                "metric_name": "accuracy",
                "final_val_accuracy": final_acc,
                "best_val_accuracy": best_metric,
                "final_metric": final_acc,
                "best_metric": best_metric,
            }
        )
    elif task_type == "detection":
        final_map50 = float(final_overall.get("val_map50", 0.0))
        result.update(
            {
                "task": "detection",
                "metric_name": "map50",
                "final_map50": final_map50,
                "best_map50": best_metric,
                "final_metric": final_map50,
                "best_metric": best_metric,
            }
        )
    else:
        macro_span_f1 = acc_macro
        if diff_metrics is not None:
            per_span_f1 = diff_metrics.get("per_difficulty_span_f1", {})
            per_token_acc = diff_metrics.get("per_difficulty_token_acc", {})
            result["difficulty_accuracies"] = per_span_f1
            result["difficulty_token_acc"] = per_token_acc
            result["difficulty_macro_accuracy"] = diff_metrics.get("macro_accuracy")
            result["difficulty_macro_span_f1"] = diff_metrics.get("macro_span_f1")
            result["acc_easy"] = per_span_f1.get("easy")
            result["acc_medium"] = per_span_f1.get("medium")
            result["acc_hard"] = per_span_f1.get("hard")
            macro_span_f1 = diff_metrics.get("macro_span_f1") or acc_macro
        result.update(
            {
                "task": "ner",
                "metric_name": "span_f1",
                "final_val_loss": final_overall.get("val_loss"),
                "final_val_token_acc": final_overall.get("val_token_acc"),
                "final_val_macro_f1": final_overall.get("val_macro_f1"),
                "final_val_micro_f1": final_overall.get("val_micro_f1"),
                "final_span_precision": final_overall.get("val_span_precision"),
                "final_span_recall": final_overall.get("val_span_recall"),
                "final_span_f1": final_overall.get("val_span_f1"),
                "final_metric": final_overall.get("val_span_f1"),
                "best_metric": best_metric,
                "difficulty_macro_span_f1": macro_span_f1,
            }
        )

    suffix = "noisy" if result_curriculum == "standard" else f"noisy_{result_curriculum}"
    result["run_id"] = _make_run_id(seed, suffix)
    out_path = _build_output_path(result, _resolve_results_root(args.results_root))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate curriculum schedules with MAESTRO StudentEnv.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--curriculum", type=str, required=True, help="Curriculum name or 'maestro'")
    parser.add_argument("--seed", type=int, required=True, help="Random seed")
    parser.add_argument("--policy-path", type=str, default=None, help="Path to MAESTRO policy .pt")
    parser.add_argument(
        "--curriculum-label",
        type=str,
        default=None,
        help="Optional label to write into the result JSON instead of the raw curriculum name.",
    )
    parser.add_argument(
        "--eval-profile",
        type=str,
        default=None,
        help="Optional free-form profile tag to store in the result JSON.",
    )
    parser.add_argument("--results-root", type=str, default=None, help="Root directory for results output")
    parser.add_argument("--horizon", type=int, default=None, help="Segments per run (default: num_epochs)")
    parser.add_argument("--budget-multiplier", type=float, default=1.0, help="Scale episode budget")
    parser.add_argument("--budget-jitter-frac", type=float, default=0.0, help="Budget jitter fraction")
    parser.add_argument(
        "--classification-groups",
        type=str,
        default="difficulty",
        help="Grouping for classification ('difficulty' or 'noise_configs')",
    )
    parser.add_argument(
        "--ner-metric",
        type=str,
        default="span_f1",
        help="NER metric for per-group scores ('span_f1' or 'token_acc')",
    )
    parser.add_argument(
        "--budget-mode",
        type=str,
        default="per_segment",
        help="Budget consumption mode ('per_segment' or 'remaining')",
    )
    parser.add_argument("--usage", type=float, default=1.0, help="Usage value for non-MAESTRO schedulers")
    parser.add_argument(
        "--maestro-action-mode",
        type=str,
        default="stochastic",
        choices=["stochastic", "mean"],
        help="How to choose actions for MAESTRO during evaluation.",
    )
    parser.add_argument(
        "--maestro-action-seed",
        type=int,
        default=None,
        help="Optional separate seed for MAESTRO action sampling. Useful for repeated stochastic evaluation on a fixed task seed.",
    )
    parser.add_argument("--shuffle-groups", action="store_true", help="Shuffle group order per reset")
    parser.add_argument(
        "--skip-group-check",
        action="store_true",
        help="Skip validation that groups are exactly easy/medium/hard.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.curriculum = args.curriculum.lower()
    out_path = run_curriculum(args.config, args.curriculum, args.seed, args)
    print(f"Saved results to: {out_path}")


if __name__ == "__main__":
    main()
