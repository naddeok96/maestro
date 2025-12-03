#!/usr/bin/env bash
set -euo pipefail

# Usage: ./scripts/run_shapes_detection_baselines.sh "0 1" configs/experiments/shapes_*.yaml

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 \"<gpu_ids>\" [config_paths...]" >&2
  exit 1
fi

GPU_IDS=($1)
shift || true

if [[ ${#GPU_IDS[@]} -eq 0 ]]; then
  echo "No GPU IDs provided" >&2
  exit 1
fi

if [[ $# -gt 0 ]]; then
  CONFIGS=("$@")
else
  CONFIGS=(
    configs/experiments/shapes_clean_tiny_yolo.yaml
  )
fi

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi

source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt

SESSION_PREFIX="shapes_"
ROOT_DIR="$(pwd)"
DONE_DIR="${ROOT_DIR}/.tmux_done_shapes"
mkdir -p "${DONE_DIR}"
rm -f "${DONE_DIR}"/*.done
LOG_DIR="${ROOT_DIR}/.tmux_logs"
mkdir -p "${LOG_DIR}"

SESSIONS=()
DONE_FILES=()
SESSION_GPUS=()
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

wait_for_idle_gpu() {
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

for cfg in "${CONFIGS[@]}"; do
  if [[ ! -f "$cfg" ]]; then
    echo "Config not found: $cfg" >&2
    exit 1
  fi
  gpu=$(wait_for_idle_gpu)
  name=$(basename "$cfg")
  name="${name%.*}"
  session="${SESSION_PREFIX}${name}"
  if tmux has-session -t "${session}" 2>/dev/null; then
    echo "Killing existing session ${session}"
    tmux kill-session -t "${session}"
  fi
  done_file="${DONE_DIR}/${session}.done"
  log_file="${LOG_DIR}/${session}.log"
  cmd="set -euo pipefail; source .venv/bin/activate && CUDA_VISIBLE_DEVICES=${gpu} python -m maestro.training.train_shapes_detection --config ${cfg} 2>&1 | tee \"${log_file}\"; status=\${PIPESTATUS[0]}; echo \${status} > \"${done_file}\"; echo \"${session} finished with status \${status}. Session left open.\"; exec bash"
  echo "Launching ${session} on GPU ${gpu} with config ${cfg}"
  tmux new-session -d -s "${session}" -c "${ROOT_DIR}" "${cmd}"
  SESSIONS+=("${session}")
  DONE_FILES+=("${done_file}")
  SESSION_GPUS+=("${gpu}")
done

echo "Waiting for runs to finish (done markers)..."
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

echo "All detection sessions completed. Collecting results..."
python scripts/collect_shapes_results.py
