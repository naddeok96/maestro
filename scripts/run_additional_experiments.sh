#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/run_additional_experiments.sh "0 1 2 4 5 6 7"
#
# Launches the low-compute additional experiment set in tmux sessions that
# remain open after the command exits.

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
COMMON_SENSE_BUDGET_MULT="${COMMON_SENSE_BUDGET_MULT:-0.1}"
HORIZON_BUDGET_MULT="${HORIZON_BUDGET_MULT:-0.1}"
HORIZONS="${HORIZONS:-3,9,81}"

GPU_CSV="$(echo "${GPU_IDS_STR}" | tr ' ' ',')"
POLICY_PATH="${MAESTRO_POLICY_PATH:-}"
MULTITASK_MARKOV_LOG="${MULTITASK_MARKOV_LOG:-}"
NERONLY_MARKOV_LOG="${NERONLY_MARKOV_LOG:-}"

if [[ -z "${POLICY_PATH}" ]]; then
  echo "Set MAESTRO_POLICY_PATH to a trained MAESTRO policy checkpoint." >&2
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
  "addexp_invariance" \
  "source .venv/bin/activate && CLASS_CONFIGS='${BENCH_CLASS_CONFIGS}' DET_CONFIGS='${BENCH_DET_CONFIGS}' NER_CONFIGS='${BENCH_NER_CONFIGS}' MAESTRO_RESULTS_ROOT='additional_results/invariance' MAESTRO_POLICY_PATH='${POLICY_PATH}' ./scripts/run_invariance_eval.sh '${GPU_IDS_STR}' '${INVARIANCE_SEED_START}' '${INVARIANCE_NUM_SEEDS}'"

launch_session \
  "addexp_budget" \
  "source .venv/bin/activate && CLASS_CONFIGS='${BENCH_CLASS_CONFIGS}' DET_CONFIGS='${BENCH_DET_CONFIGS}' NER_CONFIGS='${BENCH_NER_CONFIGS}' BUDGET_MULTIPLIERS='${BUDGET_MULTIPLIERS}' MAESTRO_RESULTS_ROOT='additional_results/budget' MAESTRO_POLICY_PATH='${POLICY_PATH}' ./scripts/run_budget_sensitivity.sh '${GPU_IDS_STR}' '${BUDGET_SEED_START}' '${BUDGET_NUM_SEEDS}'"

launch_session \
  "addexp_common_sense" \
  "source .venv/bin/activate && python common_sense_sweep.py --config configs/experiments/atis_mini_bilstm.yaml --gpus '${GPU_CSV}' --budget-multiplier '${COMMON_SENSE_BUDGET_MULT}' --output additional_results/common_sense/atis_mini_common_sense.json"

launch_session \
  "addexp_horizon" \
  "source .venv/bin/activate && python common_sense_sweep_horizon_sensitivity.py --config configs/experiments/atis_mini_bilstm.yaml --gpus '${GPU_CSV}' --budget-multiplier '${HORIZON_BUDGET_MULT}' --horizons '${HORIZONS}' --output additional_results/horizon/atis_mini_horizon_sensitivity.json"

if [[ -n "${MULTITASK_MARKOV_LOG}" && -n "${NERONLY_MARKOV_LOG}" ]]; then
  launch_session \
    "addexp_markov" \
    "source .venv/bin/activate && mkdir -p additional_results/markov && printf 'Multitask\\n' > additional_results/markov/markov_diagnostics.txt && python scripts/markov_diagnostics.py --log-path '${MULTITASK_MARKOV_LOG}' | tee -a additional_results/markov/markov_diagnostics.txt && printf '\\nNER-only\\n' | tee -a additional_results/markov/markov_diagnostics.txt && python scripts/markov_diagnostics.py --log-path '${NERONLY_MARKOV_LOG}' | tee -a additional_results/markov/markov_diagnostics.txt"
else
  echo "Skipping addexp_markov because MULTITASK_MARKOV_LOG and NERONLY_MARKOV_LOG are not both set."
fi

echo "All additional experiment sessions launched."
echo "Sessions:"
echo "  addexp_invariance"
echo "  addexp_budget"
echo "  addexp_common_sense"
echo "  addexp_horizon"
if [[ -n "${MULTITASK_MARKOV_LOG}" && -n "${NERONLY_MARKOV_LOG}" ]]; then
  echo "  addexp_markov"
fi
