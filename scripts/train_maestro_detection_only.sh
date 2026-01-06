#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/train_maestro_detection_only.sh                 # default GPUs 0 1 2 4 5 6 7, 1 worker/GPU
#   ./scripts/train_maestro_detection_only.sh "0 1 2" 2       # custom GPUs and workers/GPU
# Trains MAESTRO meta-policy on detection only (shapes noisy tiny YOLO).

GPU_IDS_STR="${1:-"0 1 2 4 5 6 7"}"  # default skips GPU 3
GPU_IDS=($GPU_IDS_STR)
WORKERS_PER_GPU="${2:-1}"
if [[ $# -ge 3 ]]; then
  EXTRA_ARGS=("${@:3}")  # pass-through args to python for advanced tuning (e.g., --num-episodes 200)
else
  EXTRA_ARGS=()
fi

if [[ ! "$WORKERS_PER_GPU" =~ ^[0-9]+$ ]] || [[ "$WORKERS_PER_GPU" -lt 1 ]]; then
  echo "workers-per-gpu must be a positive integer (got: $WORKERS_PER_GPU)" >&2
  exit 1
fi

shopt -s nullglob
DET_CONFIGS=(configs/experiments/shapes_noisy_tiny_yolo.yaml)
shopt -u nullglob

if [[ ${#DET_CONFIGS[@]} -eq 0 ]]; then
  echo "No detection configs found (expected configs/experiments/shapes_noisy_tiny_yolo.yaml)" >&2
  exit 1
fi

SKIP_ENV_SETUP="${MAESTRO_SKIP_ENV_SETUP:-0}"
if [[ "$SKIP_ENV_SETUP" != "1" ]]; then
  if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    echo "Using existing virtualenv: ${VIRTUAL_ENV}"
  else
    if [[ ! -d .venv ]]; then
      python3 -m venv .venv
    fi
    source .venv/bin/activate
  fi

  if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    echo "Failed to activate a virtualenv (set MAESTRO_SKIP_ENV_SETUP=1 to bypass)." >&2
    exit 1
  fi

  if [[ "${VIRTUAL_ENV}" == "$(pwd)/.venv" ]]; then
    if [[ ! -f .venv/.deps_installed ]]; then
      python -m pip install -U pip
      python -m pip install -r requirements.txt
      touch .venv/.deps_installed
    fi
  else
    echo "Skipping pip install because a non-repo virtualenv is active."
  fi
else
  echo "Skipping env bootstrap (MAESTRO_SKIP_ENV_SETUP=1); assuming dependencies are available."
fi

WANDB_ARGS=()
if [[ "${MAESTRO_WANDB:-1}" != "0" ]]; then
  WANDB_PROJECT="${MAESTRO_WANDB_PROJECT:-maestro_detection_only}"
  WANDB_ARGS+=(--wandb)
  WANDB_ARGS+=(--wandb-project "${WANDB_PROJECT}")
  [[ -n "${MAESTRO_WANDB_ENTITY:-}" ]] && WANDB_ARGS+=(--wandb-entity "${MAESTRO_WANDB_ENTITY}")
  [[ -n "${MAESTRO_WANDB_GROUP:-}" ]] && WANDB_ARGS+=(--wandb-group "${MAESTRO_WANDB_GROUP}")
  [[ -n "${WANDB_MODE:-}" ]] && WANDB_ARGS+=(--wandb-mode "${WANDB_MODE}")
fi
TMUX_EPISODES="${MAESTRO_TMUX_EPISODES:-0}"
BUDGET_JITTER_FRAC="${BUDGET_JITTER_FRAC:-0.10}"
FAST_DEV="${MAESTRO_FAST_DEV:-0}"  # set to 1 for a quick turn-around run
NUM_EPISODES="${MAESTRO_NUM_EPISODES:-2000}"
HORIZON="${MAESTRO_HORIZON:-3}"
PPO_EPOCHS="${MAESTRO_PPO_EPOCHS:-8}"
PPO_BATCH_SIZE="${MAESTRO_PPO_BATCH_SIZE:-2048}"
EVAL_INTERVAL="${MAESTRO_EVAL_INTERVAL:-50}"

if [[ "$FAST_DEV" == "1" ]]; then
  NUM_EPISODES="${MAESTRO_NUM_EPISODES:-200}"
  PPO_EPOCHS="${MAESTRO_PPO_EPOCHS:-2}"
  EVAL_INTERVAL="${MAESTRO_EVAL_INTERVAL:-25}"
fi

TRAIN_ARGS=(
  --horizon "${HORIZON}"
  --num-episodes "${NUM_EPISODES}"
  --ppo-epochs "${PPO_EPOCHS}"
  --ppo-batch-size "${PPO_BATCH_SIZE}"
  --eval-interval "${EVAL_INTERVAL}"
)

echo "=== Starting MAESTRO meta-training (detection only) ==="
echo "GPUs: ${GPU_IDS[*]}"
echo "Detection configs: ${#DET_CONFIGS[@]}"
echo "Workers per GPU: ${WORKERS_PER_GPU}"
echo "Budget jitter frac: ${BUDGET_JITTER_FRAC}"
echo "W&B project: ${MAESTRO_WANDB_PROJECT:-maestro_detection_only}"
echo "Num episodes: ${NUM_EPISODES}"
echo "PPO epochs: ${PPO_EPOCHS}"
echo "PPO batch size: ${PPO_BATCH_SIZE}"
echo "Eval interval: ${EVAL_INTERVAL}"
[[ "${FAST_DEV}" == "1" ]] && echo "Fast dev mode enabled (shorter run)."
[[ ${#EXTRA_ARGS[@]} -gt 0 ]] && echo "Extra args: ${EXTRA_ARGS[*]}"
echo ""

python -m maestro.training.train_maestro \
  --gpu-ids "${GPU_IDS_STR}" \
  --workers-per-gpu "${WORKERS_PER_GPU}" \
  --det-configs "${DET_CONFIGS[@]}" \
  --budget-jitter-frac "${BUDGET_JITTER_FRAC}" \
  --tmux-episodes "${TMUX_EPISODES}" \
  "${TRAIN_ARGS[@]}" \
  "${WANDB_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"

echo ""
echo "✓ MAESTRO detection-only meta-training finished."
echo "  See stdout for the run-specific log directory (contains run_manifest.json)."
