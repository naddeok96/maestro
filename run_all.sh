#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./run_all.sh "0 1 2 3"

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

ROOT_DIR="$(pwd)"
DONE_DIR="${ROOT_DIR}/.tmux_done_all"
mkdir -p "${DONE_DIR}"
rm -f "${DONE_DIR}"/*.done
LOG_DIR="${ROOT_DIR}/.tmux_logs"
mkdir -p "${LOG_DIR}"

launch_exp() {
  local name="$1"
  local cmd="$2"

  if tmux has-session -t "${name}" 2>/dev/null; then
    tmux kill-session -t "${name}"
  fi

  local done_file="${DONE_DIR}/${name}.done"
  local log_file="${LOG_DIR}/${name}.log"
  local wrapped="set -euo pipefail; ${cmd} 2>&1 | tee \"${log_file}\"; status=\${PIPESTATUS[0]}; echo \${status} > \"${done_file}\"; exec bash"

  echo "Launching ${name}"
  tmux new-session -d -s "${name}" -c "${ROOT_DIR}" "${wrapped}"
}

# Heavy curriculum sweep uses all GPUs.
launch_exp "exp_curriculums" "./scripts/run_curriculums.sh \"${GPU_IDS_STR}\""

# Lighter experiments use a single GPU in round-robin.
idx=0
pick_gpu() {
  local gpu="${GPU_IDS[$((idx % ${#GPU_IDS[@]}))]}"
  idx=$((idx + 1))
  echo "${gpu}"
}

launch_exp "exp_invariance" "./scripts/run_invariance_eval.sh \"$(pick_gpu)\""
launch_exp "exp_budget" "./scripts/run_budget_sensitivity.sh \"$(pick_gpu)\""
launch_exp "exp_common_sense" "./scripts/run_common_sense_sweep.sh \"$(pick_gpu)\""
launch_exp "exp_horizon_sensitivity" "./scripts/run_horizon_sensitivity.sh \"$(pick_gpu)\""
launch_exp "exp_markov" "./scripts/run_markov_diagnostics.sh \"$(pick_gpu)\""

echo "All experiment sessions launched."
