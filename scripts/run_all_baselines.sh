#!/usr/bin/env bash
set -euo pipefail

# Usage: ./scripts/run_all_baselines.sh "0 1" configs/experiments/*.yaml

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
  CONFIGS=(configs/experiments/*.yaml)
fi

# Ensure the shapes noisy detection baseline runs at least once. If a user
# supplies only the clean shapes config (now clean-only), append the noisy
# config automatically.
shapes_clean_present=false
shapes_noisy_present=false
for cfg in "${CONFIGS[@]}"; do
  base_cfg="$(basename "$cfg")"
  if [[ "$base_cfg" == "shapes_clean_tiny_yolo.yaml" ]]; then
    shapes_clean_present=true
  elif [[ "$base_cfg" == "shapes_noisy_tiny_yolo.yaml" ]]; then
    shapes_noisy_present=true
  fi
done
if $shapes_clean_present && ! $shapes_noisy_present; then
  shapes_noisy_cfg="configs/experiments/shapes_noisy_tiny_yolo.yaml"
  if [[ -f "$shapes_noisy_cfg" ]]; then
    echo "Adding shapes noisy config to ensure noisy detection baseline runs: $shapes_noisy_cfg"
    CONFIGS+=("$shapes_noisy_cfg")
  else
    echo "Warning: shapes noisy config not found at $shapes_noisy_cfg" >&2
  fi
fi

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi

source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt

SESSION_PREFIX="exp_"
ROOT_DIR="$(pwd)"
DONE_DIR="${ROOT_DIR}/.tmux_done"
mkdir -p "${DONE_DIR}"
rm -f "${DONE_DIR}"/*.done
LOG_DIR="${ROOT_DIR}/.tmux_logs"
mkdir -p "${LOG_DIR}"

idx=0
SESSIONS=()
DONE_FILES=()
for cfg in "${CONFIGS[@]}"; do
  if [[ ! -f "$cfg" ]]; then
    echo "Config not found: $cfg" >&2
    exit 1
  fi
  gpu=${GPU_IDS[$((idx % ${#GPU_IDS[@]}))]}
  name=$(basename "$cfg")
  name="${name%.*}"
  session="${SESSION_PREFIX}${name}"
  if tmux has-session -t "${session}" 2>/dev/null; then
    echo "Killing existing session ${session}"
    tmux kill-session -t "${session}"
  fi
  done_file="${DONE_DIR}/${session}.done"
  log_file="${LOG_DIR}/${session}.log"
  cmd="set -euo pipefail; source .venv/bin/activate && CUDA_VISIBLE_DEVICES=${gpu} python -m maestro.training.train_supervised --config ${cfg} 2>&1 | tee \"${log_file}\"; status=\${PIPESTATUS[0]}; echo \${status} > \"${done_file}\"; echo \"${session} finished with status \${status}. Session left open.\"; exec bash"
  echo "Launching ${session} on GPU ${gpu} with config ${cfg}"
  tmux new-session -d -s "${session}" -c "${ROOT_DIR}" "${cmd}"
  SESSIONS+=("${session}")
  DONE_FILES+=("${done_file}")
  idx=$((idx + 1))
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

echo "All sessions completed. Collecting results..."
python scripts/collect_results.py
