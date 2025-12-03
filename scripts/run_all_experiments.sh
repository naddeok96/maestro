#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/run_all_experiments.sh "0 1"
# Optionally override config sets via env vars:
#   CLASS_CONFIGS="configs/experiments/mnist_small_cnn.yaml ..." \
#   DET_CONFIGS="configs/experiments/shapes_clean_tiny_yolo.yaml configs/experiments/shapes_noisy_tiny_yolo.yaml" \
#   NER_CONFIGS="configs/experiments/atis_mini_bilstm.yaml" \
#   ./scripts/run_all_experiments.sh "0"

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

shopt -s nullglob
if [[ -n "${CLASS_CONFIGS:-}" ]]; then
  read -ra CLASS_CONFIGS_ARR <<<"${CLASS_CONFIGS}"
else
  CLASS_CONFIGS_ARR=(configs/experiments/*_small_cnn.yaml)
fi

if [[ -n "${DET_CONFIGS:-}" ]]; then
  read -ra DET_CONFIGS_ARR <<<"${DET_CONFIGS}"
else
  DET_CONFIGS_ARR=(
    configs/experiments/shapes_clean_tiny_yolo.yaml
    configs/experiments/shapes_noisy_tiny_yolo.yaml
  )
fi

if [[ -n "${NER_CONFIGS:-}" ]]; then
  read -ra NER_CONFIGS_ARR <<<"${NER_CONFIGS}"
else
  NER_CONFIGS_ARR=(configs/experiments/atis_*.yaml)
fi
shopt -u nullglob

if [[ ${#CLASS_CONFIGS_ARR[@]} -eq 0 ]]; then
  echo "No classification configs found" >&2
  exit 1
fi
if [[ ${#DET_CONFIGS_ARR[@]} -eq 0 ]]; then
  echo "No detection configs found" >&2
  exit 1
fi
if [[ ${#NER_CONFIGS_ARR[@]} -eq 0 ]]; then
  echo "No NER configs found" >&2
  exit 1
fi

# Bootstrap environment once.
if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt

ROOT_DIR="$(pwd)"
DONE_DIR="${ROOT_DIR}/.tmux_done_all"
mkdir -p "${DONE_DIR}"
rm -f "${DONE_DIR}"/*.done
LOG_DIR="${ROOT_DIR}/.tmux_logs"
mkdir -p "${LOG_DIR}"

SESSION_PREFIX="all_"
SESSIONS=()
DONE_FILES=()
SESSION_GPUS=()
idx=0

active_sessions_on_gpu() {
  local gpu="$1"
  local active=0
  for i in "${!DONE_FILES[@]}"; do
    if [[ "${SESSION_GPUS[$i]}" == "${gpu}" ]]; then
      if [[ ! -f "${DONE_FILES[$i]}" ]]; then
        active=$((active + 1))
      fi
    fi
  done
  echo "$active"
}

wait_for_idle_detection_gpu() {
  local gpu
  while :; do
    for gpu in "${GPU_IDS[@]}"; do
      if (( $(active_sessions_on_gpu "${gpu}") == 0 )); then
        echo "${gpu}"
        return
      fi
    done
    sleep 5
  done
}

launch_session() {
  local task="$1"
  local cfg="$2"
  local gpu="$3"
  local name
  name=$(basename "$cfg")
  name="${name%.*}"
  local session="${SESSION_PREFIX}${task}_${name}"
  if tmux has-session -t "${session}" 2>/dev/null; then
    echo "Killing existing session ${session}"
    tmux kill-session -t "${session}"
  fi
  local done_file="${DONE_DIR}/${session}.done"
  local log_file="${LOG_DIR}/${session}.log"
  local cmd=""
  local env_prefix=""

  if [[ "${task}" == "classification" ]]; then
    env_prefix="CUDA_VISIBLE_DEVICES=${gpu}"
    cmd="source .venv/bin/activate && ${env_prefix} python -m maestro.training.train_supervised --config ${cfg}"
  elif [[ "${task}" == "detection" ]]; then
    env_prefix="CUDA_VISIBLE_DEVICES=${gpu}"
    cmd="source .venv/bin/activate && ${env_prefix} python -m maestro.training.train_shapes_detection --config ${cfg}"
  else
    # NER runs on CPU by default; honor GPU if provided.
    if [[ -n "${gpu}" ]]; then
      env_prefix="CUDA_VISIBLE_DEVICES=${gpu}"
    fi
    cmd="source .venv/bin/activate && ${env_prefix} python -m maestro.training.train_ner --config ${cfg}"
  fi

  cmd="set -euo pipefail; ${cmd} 2>&1 | tee \"${log_file}\"; status=\${PIPESTATUS[0]}; echo \${status} > \"${done_file}\"; echo \"${session} finished with status \${status}. Session left open.\"; exec bash"
  echo "Launching ${session} (task=${task}) on GPU ${gpu:-CPU} with config ${cfg}"
  tmux new-session -d -s "${session}" -c "${ROOT_DIR}" "${cmd}"
  SESSIONS+=("${session}")
  DONE_FILES+=("${done_file}")
  SESSION_GPUS+=("${gpu}")
}

# Queue all tasks and launch immediately to run in parallel.
for cfg in "${CLASS_CONFIGS_ARR[@]}"; do
  gpu=${GPU_IDS[$((idx % ${#GPU_IDS[@]}))]}
  launch_session "classification" "${cfg}" "${gpu}"
  idx=$((idx + 1))
done
for cfg in "${DET_CONFIGS_ARR[@]}"; do
  gpu=$(wait_for_idle_detection_gpu)
  launch_session "detection" "${cfg}" "${gpu}"
  idx=$((idx + 1))
done
for cfg in "${NER_CONFIGS_ARR[@]}"; do
  gpu=${GPU_IDS[$((idx % ${#GPU_IDS[@]}))]}
  launch_session "ner" "${cfg}" "${gpu}"
  idx=$((idx + 1))
done

echo "Waiting for all runs to finish (done markers)..."
while :; do
  pending=0
  for done_file in "${DONE_FILES[@]}"; do
    if [[ ! -f "${done_file}" ]]; then
      pending=1
      break
    fi
  done
  if [[ $pending -eq 0 ]]; then
    break
  fi
  sleep 5
done

echo "All sessions completed. Collecting aggregated results..."
python scripts/collect_all_results.py
