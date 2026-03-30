#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/run_selected_checkpoint_eval_sweeps.sh "0 1 2 4 5 6 7"
#
# Launches the checkpoint-sensitive eval-only sweeps for the paper's selected
# deterministic operating point:
#   - invariance
#   - budget sensitivity
#
# Sessions remain open after completion.

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 \"<gpu_ids>\"" >&2
  exit 1
fi

GPU_IDS_STR="$1"
GPU_IDS=($GPU_IDS_STR)
if [[ ${#GPU_IDS[@]} -eq 0 ]]; then
  echo "No GPU IDs provided" >&2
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

ROOT_DIR="$(pwd)"
LOG_DIR="${ROOT_DIR}/.tmux_logs"
mkdir -p "${LOG_DIR}"

BENCH_CLASS_CONFIGS="${BENCH_CLASS_CONFIGS:-configs/experiments/cifar10_small_cnn.yaml configs/experiments/fashion_mnist_small_cnn.yaml configs/experiments/kmnist_small_cnn.yaml configs/experiments/mnist_small_cnn.yaml}"
BENCH_DET_CONFIGS="${BENCH_DET_CONFIGS:-configs/experiments/shapes_noisy_tiny_yolo.yaml}"
BENCH_NER_CONFIGS="${BENCH_NER_CONFIGS:-configs/experiments/atis_mini_bilstm.yaml}"

INVARIANCE_SEED_START="${INVARIANCE_SEED_START:-0}"
INVARIANCE_NUM_SEEDS="${INVARIANCE_NUM_SEEDS:-3}"
BUDGET_SEED_START="${BUDGET_SEED_START:-0}"
BUDGET_NUM_SEEDS="${BUDGET_NUM_SEEDS:-3}"
BUDGET_MULTIPLIERS="${BUDGET_MULTIPLIERS:-0.75 1.0 1.25}"

POLICY_PATH="${MAESTRO_POLICY_PATH:-}"
ACTION_MODE="${MAESTRO_ACTION_MODE:-mean}"
INV_RESULTS_ROOT="${INV_RESULTS_ROOT:-additional_results/invariance_detmean_step24231}"
BUD_RESULTS_ROOT="${BUD_RESULTS_ROOT:-additional_results/budget_detmean_step24231}"

if [[ -z "${POLICY_PATH}" ]]; then
  echo "Set MAESTRO_POLICY_PATH to the checkpoint you want to evaluate." >&2
  exit 1
fi
if [[ ! -f "${POLICY_PATH}" ]]; then
  echo "MAESTRO policy not found at ${POLICY_PATH}" >&2
  exit 1
fi

launch_session() {
  local name="$1"
  local cmd="$2"

  if tmux has-session -t "${name}" 2>/dev/null; then
    tmux kill-session -t "${name}"
  fi

  local log_file="${LOG_DIR}/${name}.log"
  local wrapped="set -euo pipefail; ${cmd} 2>&1 | tee \"${log_file}\"; status=\${PIPESTATUS[0]}; echo \"${name} finished with status \${status}. Session left open.\"; exec bash"
  echo "Launching ${name}"
  tmux new-session -d -s "${name}" -c "${ROOT_DIR}" "${wrapped}"
}

launch_session \
  "addexp_detmean_invariance" \
  "source .venv/bin/activate && CLASS_CONFIGS='${BENCH_CLASS_CONFIGS}' DET_CONFIGS='${BENCH_DET_CONFIGS}' NER_CONFIGS='${BENCH_NER_CONFIGS}' MAESTRO_RESULTS_ROOT='${INV_RESULTS_ROOT}' MAESTRO_POLICY_PATH='${POLICY_PATH}' MAESTRO_ACTION_MODE='${ACTION_MODE}' SESSION_PREFIX='invdetmean_' ./scripts/run_invariance_eval.sh '${GPU_IDS_STR}' '${INVARIANCE_SEED_START}' '${INVARIANCE_NUM_SEEDS}'"

launch_session \
  "addexp_detmean_budget" \
  "source .venv/bin/activate && CLASS_CONFIGS='${BENCH_CLASS_CONFIGS}' DET_CONFIGS='${BENCH_DET_CONFIGS}' NER_CONFIGS='${BENCH_NER_CONFIGS}' BUDGET_MULTIPLIERS='${BUDGET_MULTIPLIERS}' MAESTRO_RESULTS_ROOT='${BUD_RESULTS_ROOT}' MAESTRO_POLICY_PATH='${POLICY_PATH}' MAESTRO_ACTION_MODE='${ACTION_MODE}' SESSION_PREFIX='buddetmean_' ./scripts/run_budget_sensitivity.sh '${GPU_IDS_STR}' '${BUDGET_SEED_START}' '${BUDGET_NUM_SEEDS}'"

echo "Selected-checkpoint eval sweeps launched."
echo "Sessions:"
echo "  addexp_detmean_invariance"
echo "  addexp_detmean_budget"
