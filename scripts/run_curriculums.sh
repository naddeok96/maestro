#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/run_curriculums.sh "0 1 2" [seed_start] [num_seeds]
# Run curriculum evaluations (including MAESTRO) across all configs.

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 \"<gpu_ids>\" [seed_start] [num_seeds]" >&2
  exit 1
fi

GPU_IDS_STR="$1"
SEED_START="${2:-0}"
NUM_SEEDS="${3:-30}"
GPU_IDS=($GPU_IDS_STR)
if [[ ${#GPU_IDS[@]} -eq 0 ]]; then
  echo "No GPU IDs provided" >&2
  exit 1
fi

if [[ ! "$SEED_START" =~ ^[0-9]+$ ]] || [[ ! "$NUM_SEEDS" =~ ^[0-9]+$ ]]; then
  echo "seed_start and num_seeds must be integers" >&2
  exit 1
fi

CURRICULUMS=(
  "uniform"
  "easy_to_hard"
  "hard_to_easy"
  "linucb"
  "thompson"
  "pbt"
  "bohb"
  "maestro"
  "standard"
)

POLICY_PATH="${MAESTRO_POLICY_PATH:-}"
RESULTS_ROOT="${MAESTRO_RESULTS_ROOT:-curriculum_results}"

if [[ -z "${POLICY_PATH}" ]]; then
  echo "Set MAESTRO_POLICY_PATH to a trained MAESTRO policy checkpoint." >&2
  exit 1
fi
if [[ ! -f "${POLICY_PATH}" ]]; then
  echo "MAESTRO policy not found at ${POLICY_PATH}" >&2
  exit 1
fi

shopt -s nullglob
CLASS_CONFIGS=(configs/experiments/*_small_cnn.yaml)
DET_CONFIGS=(configs/experiments/shapes_*_tiny_yolo.yaml)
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
if [[ ! -f .venv/.deps_installed ]]; then
  python -m pip install -U pip
  python -m pip install -r requirements.txt
  touch .venv/.deps_installed
fi

ROOT_DIR="$(pwd)"
DONE_DIR="${ROOT_DIR}/.tmux_done_curriculums"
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

launch_session() {
  local task="$1"
  local cfg="$2"
  local curriculum="$3"
  local seed="$4"
  local gpu="$5"

  local name
  name=$(basename "$cfg")
  name="${name%.*}"

  local session="${SESSION_PREFIX}${task}_${name}_${curriculum}_seed${seed}"
  if tmux has-session -t "${session}" 2>/dev/null; then
    echo "Killing existing session ${session}"
    tmux kill-session -t "${session}"
  fi

  local done_file="${DONE_DIR}/${session}.done"
  local log_file="${LOG_DIR}/${session}.log"
  local env_prefix="CUDA_VISIBLE_DEVICES=${gpu} MAESTRO_RESULTS_ROOT=${RESULTS_ROOT}"
  local cmd=""

  cmd="source .venv/bin/activate && ${env_prefix} python -m maestro.training.evaluate_curriculum --config ${cfg} --curriculum ${curriculum} --seed ${seed} --results-root ${RESULTS_ROOT} --policy-path ${POLICY_PATH} --classification-groups difficulty --ner-metric span_f1 --budget-mode per_segment --budget-jitter-frac 0.0"

  cmd="set -euo pipefail; ${cmd} 2>&1 | tee \"${log_file}\"; status=\${PIPESTATUS[0]}; echo \${status} > \"${done_file}\"; echo \"${session} finished with status \${status}. Session left open.\"; exec bash"

  echo "Launching ${session} (task=${task}, curriculum=${curriculum}, seed=${seed}) on GPU ${gpu} with config ${cfg}"
  tmux new-session -d -s "${session}" -c "${ROOT_DIR}" "${cmd}"
  SESSIONS+=("${session}")
  DONE_FILES+=("${done_file}")
  SESSION_GPUS+=("${gpu}")
}

echo "=== Launching curriculum evaluations ==="
echo "Curriculums: ${CURRICULUMS[*]}"
echo "Seeds: ${SEED_START}..$((SEED_START + NUM_SEEDS - 1))"
echo "GPUs: ${GPU_IDS[*]}"
echo "Results root: ${RESULTS_ROOT}"
echo "Policy path: ${POLICY_PATH}"
echo ""

for curriculum in "${CURRICULUMS[@]}"; do
  for ((s=0; s<NUM_SEEDS; s++)); do
    seed=$((SEED_START + s))

    for cfg in "${CLASS_CONFIGS[@]}"; do
      gpu=${GPU_IDS[$((idx % ${#GPU_IDS[@]}))]}
      launch_session "classification" "${cfg}" "${curriculum}" "${seed}" "${gpu}"
      idx=$((idx + 1))
    done

    for cfg in "${DET_CONFIGS[@]}"; do
      gpu=$(wait_for_idle_detection_gpu)
      launch_session "detection" "${cfg}" "${curriculum}" "${seed}" "${gpu}"
      idx=$((idx + 1))
    done

    for cfg in "${NER_CONFIGS[@]}"; do
      gpu=${GPU_IDS[$((idx % ${#GPU_IDS[@]}))]}
      launch_session "ner" "${cfg}" "${curriculum}" "${seed}" "${gpu}"
      idx=$((idx + 1))
    done
  done
done

echo ""
echo "Launched ${#SESSIONS[@]} curriculum evaluation sessions"
echo "Waiting for all runs to finish..."

while :; do
  pending=0
  for done_file in "${DONE_FILES[@]}"; do
    if [[ ! -f "${done_file}" ]]; then
      pending=1
      break
    fi
  done
  if [[ -d "${RESULTS_ROOT}" ]]; then
    python scripts/collect_curriculum_results.py --results-dir "${RESULTS_ROOT}" --output-csv "${RESULTS_ROOT}/curriculum_summary.csv" --quiet || true
  fi
  if [[ $pending -eq 0 ]]; then
    break
  fi
  sleep 10
done

echo ""
echo "All curriculum evaluations completed!"
python scripts/analyze_curriculum_results.py --results-dir "${RESULTS_ROOT}" --out-dir "${RESULTS_ROOT}" --write-summary
