#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/train_maestro_ner_only.sh                 # default GPUs 0 1 2 4 5 6 7, 1 worker/GPU
#   ./scripts/train_maestro_ner_only.sh "0 1 2" 2       # custom GPUs and workers/GPU
# Trains MAESTRO meta-policy on NER tasks only (ATIS configs).

GPU_IDS_STR="${1:-"0 1 2 4 5 6 7"}"  # default skips GPU 3
GPU_IDS=($GPU_IDS_STR)
WORKERS_PER_GPU="${2:-1}"

if [[ ! "$WORKERS_PER_GPU" =~ ^[0-9]+$ ]] || [[ "$WORKERS_PER_GPU" -lt 1 ]]; then
  echo "workers-per-gpu must be a positive integer (got: $WORKERS_PER_GPU)" >&2
  exit 1
fi

shopt -s nullglob
NER_CONFIGS=(configs/experiments/atis_*.yaml)
shopt -u nullglob

if [[ ${#NER_CONFIGS[@]} -eq 0 ]]; then
  echo "No NER configs found (expected configs/experiments/atis_*.yaml)" >&2
  exit 1
fi

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
if [[ ! -f .venv/.deps_installed ]]; then
  python -m pip install -U pip
  python -m pip install -r requirements.txt
  touch .venv/.deps_installed
fi

WANDB_ARGS=()
if [[ "${MAESTRO_WANDB:-1}" != "0" ]]; then
  WANDB_PROJECT="${MAESTRO_WANDB_PROJECT:-maestro_ner_only}"
  WANDB_ARGS+=(--wandb)
  WANDB_ARGS+=(--wandb-project "${WANDB_PROJECT}")
  [[ -n "${MAESTRO_WANDB_ENTITY:-}" ]] && WANDB_ARGS+=(--wandb-entity "${MAESTRO_WANDB_ENTITY}")
  [[ -n "${MAESTRO_WANDB_GROUP:-}" ]] && WANDB_ARGS+=(--wandb-group "${MAESTRO_WANDB_GROUP}")
  [[ -n "${WANDB_MODE:-}" ]] && WANDB_ARGS+=(--wandb-mode "${WANDB_MODE}")
fi
TMUX_EPISODES="${MAESTRO_TMUX_EPISODES:-0}"
BUDGET_JITTER_FRAC="${BUDGET_JITTER_FRAC:-0.10}"

echo "=== Starting MAESTRO meta-training (NER only) ==="
echo "GPUs: ${GPU_IDS[*]}"
echo "NER configs: ${#NER_CONFIGS[@]}"
echo "Workers per GPU: ${WORKERS_PER_GPU}"
echo "Budget jitter frac: ${BUDGET_JITTER_FRAC}"
echo "W&B project: ${MAESTRO_WANDB_PROJECT:-maestro_ner_only}"
echo ""

python -m maestro.training.train_maestro \
  --gpu-ids "${GPU_IDS_STR}" \
  --workers-per-gpu "${WORKERS_PER_GPU}" \
  --ner-configs "${NER_CONFIGS[@]}" \
  --budget-jitter-frac "${BUDGET_JITTER_FRAC}" \
  --tmux-episodes "${TMUX_EPISODES}" \
  "${WANDB_ARGS[@]}"

echo ""
echo "✓ MAESTRO NER-only meta-training finished."
echo "  See stdout for the run-specific log directory (contains run_manifest.json)."
