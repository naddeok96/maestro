#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/run_baseline_curriculums.sh "0 1 2"
# Run curriculum learning baselines across all noisy dataset/model pairs

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 \"<gpu_ids>\"" >&2
  echo "Example: $0 \"0 1 2\"" >&2
  exit 1
fi

GPU_IDS_STR="$1"
GPU_IDS=($GPU_IDS_STR)
if [[ ${#GPU_IDS[@]} -eq 0 ]]; then
  echo "No GPU IDs provided" >&2
  exit 1
fi
MAX_PARALLEL=${#GPU_IDS[@]}

CURRICULUMS=(
  "uniform"
  "easy_to_hard"
  "hard_to_easy"
  "linucb"
  "thompson"
  "pbt"
  "bohb"
)

shopt -s nullglob
CLASS_CONFIGS=(configs/experiments/*_small_cnn.yaml)
DET_CONFIGS=(configs/experiments/shapes_noisy_tiny_yolo.yaml)
NER_CONFIGS=(configs/experiments/atis_*.yaml)
shopt -u nullglob

if [[ ${#CLASS_CONFIGS[@]} -eq 0 ]]; then
  echo "No classification configs found" >&2
  exit 1
fi
if [[ ${#DET_CONFIGS[@]} -eq 0 ]]; then
  echo "No detection configs found" >&2
  exit 1
fi
if [[ ${#NER_CONFIGS[@]} -eq 0 ]]; then
  echo "No NER configs found" >&2
  exit 1
fi

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt

ROOT_DIR="$(pwd)"
DONE_DIR="${ROOT_DIR}/.tmux_done_curriculum"
mkdir -p "${DONE_DIR}"
rm -f "${DONE_DIR}"/*.done
LOG_DIR="${ROOT_DIR}/.tmux_logs"
mkdir -p "${LOG_DIR}"

SESSION_PREFIX="curriculum_"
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

launch_curriculum_session() {
  local task="$1"
  local cfg="$2"
  local curriculum="$3"
  local gpu="$4"

  local name
  name=$(basename "$cfg")
  name="${name%.*}"

  local session="${SESSION_PREFIX}${task}_${name}_${curriculum}"
  if tmux has-session -t "${session}" 2>/dev/null; then
    echo "Killing existing session ${session}"
    tmux kill-session -t "${session}"
  fi

  local done_file="${DONE_DIR}/${session}.done"
  local log_file="${LOG_DIR}/${session}.log"
  local cmd=""
  local env_prefix="CUDA_VISIBLE_DEVICES=${gpu}"

  if [[ "${task}" == "classification" ]]; then
    cmd="source .venv/bin/activate && ${env_prefix} python -m maestro.training.train_supervised --config ${cfg} --curriculum ${curriculum}"
  elif [[ "${task}" == "detection" ]]; then
    cmd="source .venv/bin/activate && ${env_prefix} python -m maestro.training.train_shapes_detection --config ${cfg} --curriculum ${curriculum}"
  else
    cmd="source .venv/bin/activate && ${env_prefix} python -m maestro.training.train_ner --config ${cfg} --curriculum ${curriculum}"
  fi

  cmd="set -euo pipefail; ${cmd} 2>&1 | tee \"${log_file}\"; status=\${PIPESTATUS[0]}; echo \${status} > \"${done_file}\"; echo \"${session} finished with status \${status}. Session left open.\"; exec bash"

  echo "Launching ${session} (task=${task}, curriculum=${curriculum}) on GPU ${gpu} with config ${cfg}"
  tmux new-session -d -s "${session}" -c "${ROOT_DIR}" "${cmd}"
  SESSIONS+=("${session}")
  DONE_FILES+=("${done_file}")
  SESSION_GPUS+=("${gpu}")
}

launch_standard_session() {
  local task="$1"
  local cfg="$2"
  local gpu="$3"

  local name
  name=$(basename "$cfg")
  name="${name%.*}"

  local session="${SESSION_PREFIX}${task}_${name}_standard"
  if tmux has-session -t "${session}" 2>/dev/null; then
    echo "Killing existing session ${session}"
    tmux kill-session -t "${session}"
  fi

  local done_file="${DONE_DIR}/${session}.done"
  local log_file="${LOG_DIR}/${session}.log"
  local env_prefix="CUDA_VISIBLE_DEVICES=${gpu} MAESTRO_VARIANT_OVERRIDE=noisy"
  local cmd=""

  if [[ "${task}" == "classification" ]]; then
    cmd="source .venv/bin/activate && ${env_prefix} python -m maestro.training.train_supervised --config ${cfg}"
  elif [[ "${task}" == "detection" ]]; then
    cmd="source .venv/bin/activate && ${env_prefix} python -m maestro.training.train_shapes_detection --config ${cfg}"
  else
    cmd="source .venv/bin/activate && ${env_prefix} python -m maestro.training.train_ner --config ${cfg}"
  fi

  cmd="set -euo pipefail; ${cmd} 2>&1 | tee \"${log_file}\"; status=\${PIPESTATUS[0]}; echo \${status} > \"${done_file}\"; echo \"${session} finished with status \${status}. Session left open.\"; exec bash"

  echo "Launching ${session} (task=${task}, curriculum=standard) on GPU ${gpu} with config ${cfg}"
  tmux new-session -d -s "${session}" -c "${ROOT_DIR}" "${cmd}"
  SESSIONS+=("${session}")
  DONE_FILES+=("${done_file}")
  SESSION_GPUS+=("${gpu}")
}

echo "=== Launching curriculum experiments ==="
echo "Curriculums: ${CURRICULUMS[*]}"
echo "GPUs: ${GPU_IDS[*]}"
echo ""

for curriculum in "${CURRICULUMS[@]}"; do
  for cfg in "${CLASS_CONFIGS[@]}"; do
    gpu=${GPU_IDS[$((idx % ${#GPU_IDS[@]}))]}
    launch_curriculum_session "classification" "${cfg}" "${curriculum}" "${gpu}"
    idx=$((idx + 1))
  done

  for cfg in "${DET_CONFIGS[@]}"; do
    gpu=$(wait_for_idle_detection_gpu)
    launch_curriculum_session "detection" "${cfg}" "${curriculum}" "${gpu}"
    idx=$((idx + 1))
  done

  for cfg in "${NER_CONFIGS[@]}"; do
    gpu=${GPU_IDS[$((idx % ${#GPU_IDS[@]}))]}
    launch_curriculum_session "ner" "${cfg}" "${curriculum}" "${gpu}"
    idx=$((idx + 1))
  done
done

echo ""
echo "=== Launching standard (no curriculum) baselines on noisy only ==="
for cfg in "${CLASS_CONFIGS[@]}"; do
  gpu=${GPU_IDS[$((idx % ${#GPU_IDS[@]}))]}
  launch_standard_session "classification" "${cfg}" "${gpu}"
  idx=$((idx + 1))
done

for cfg in "${DET_CONFIGS[@]}"; do
  gpu=$(wait_for_idle_detection_gpu)
  launch_standard_session "detection" "${cfg}" "${gpu}"
  idx=$((idx + 1))
done

for cfg in "${NER_CONFIGS[@]}"; do
  gpu=${GPU_IDS[$((idx % ${#GPU_IDS[@]}))]}
  launch_standard_session "ner" "${cfg}" "${gpu}"
  idx=$((idx + 1))
done

echo ""
echo "Launched ${#SESSIONS[@]} curriculum training sessions"
echo "Waiting for all runs to finish..."

while :; do
  pending=0
  for done_file in "${DONE_FILES[@]}"; do
    if [[ ! -f "${done_file}" ]]; then
      pending=1
      break
    fi
  done
  # Build dynamic summary as results arrive
  if [[ -d results ]]; then
    python scripts/collect_curriculum_results.py --quiet || true
  fi
  if [[ $pending -eq 0 ]]; then
    break
  fi
  sleep 10
done

echo ""
echo "All curriculum sessions completed!"
echo "Collecting aggregated results..."
python scripts/collect_curriculum_results.py

echo ""
echo "✓ Curriculum experiments complete"
echo "  Results saved to: results/curriculum_summary.csv"
echo "  Individual results in: results/curriculum/<dataset>/<model>/"
