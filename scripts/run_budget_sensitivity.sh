#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/run_budget_sensitivity.sh "0 1" [seed_start] [num_seeds]

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 \"<gpu_ids>\" [seed_start] [num_seeds]" >&2
  exit 1
fi

GPU_IDS_STR="$1"
SEED_START="${2:-0}"
NUM_SEEDS="${3:-5}"
GPU_IDS=($GPU_IDS_STR)
if [[ ${#GPU_IDS[@]} -eq 0 ]]; then
  echo "No GPU IDs provided" >&2
  exit 1
fi
if [[ ! "$SEED_START" =~ ^[0-9]+$ ]] || [[ ! "$NUM_SEEDS" =~ ^[0-9]+$ ]]; then
  echo "seed_start and num_seeds must be integers" >&2
  exit 1
fi

CURRICULUMS=("maestro" "uniform")
BUDGET_MULTS_STR="${BUDGET_MULTIPLIERS:-"0.5 0.75 1.0 1.25"}"
BUDGET_MULTS=($BUDGET_MULTS_STR)
POLICY_PATH="${MAESTRO_POLICY_PATH:-}"
RESULTS_ROOT="${MAESTRO_RESULTS_ROOT:-curriculum_results_budget}"
MAESTRO_ACTION_MODE="${MAESTRO_ACTION_MODE:-stochastic}"
SESSION_PREFIX="${SESSION_PREFIX:-budget_}"

if [[ -z "${POLICY_PATH}" ]]; then
  echo "Set MAESTRO_POLICY_PATH to a trained MAESTRO policy checkpoint." >&2
  exit 1
fi
if [[ ! -f "${POLICY_PATH}" ]]; then
  echo "MAESTRO policy not found at ${POLICY_PATH}" >&2
  exit 1
fi

shopt -s nullglob
if [[ -n "${CLASS_CONFIGS:-}" ]]; then
  read -ra CLASS_CONFIGS <<<"${CLASS_CONFIGS}"
else
  CLASS_CONFIGS=(configs/experiments/*_small_cnn.yaml)
fi
if [[ -n "${DET_CONFIGS:-}" ]]; then
  read -ra DET_CONFIGS <<<"${DET_CONFIGS}"
else
  DET_CONFIGS=(configs/experiments/shapes_*_tiny_yolo.yaml)
fi
if [[ -n "${NER_CONFIGS:-}" ]]; then
  read -ra NER_CONFIGS <<<"${NER_CONFIGS}"
else
  NER_CONFIGS=(configs/experiments/atis_*.yaml)
fi
shopt -u nullglob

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
DONE_DIR="${ROOT_DIR}/.tmux_done_budget"
mkdir -p "${DONE_DIR}"
rm -f "${DONE_DIR}"/*.done
LOG_DIR="${ROOT_DIR}/.tmux_logs"
mkdir -p "${LOG_DIR}"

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
  local budget_mult="$5"
  local gpu="$6"

  local name
  name=$(basename "$cfg")
  name="${name%.*}"

  local session="${SESSION_PREFIX}${task}_${name}_${curriculum}_seed${seed}_b${budget_mult}"
  if tmux has-session -t "${session}" 2>/dev/null; then
    tmux kill-session -t "${session}"
  fi

  local done_file="${DONE_DIR}/${session}.done"
  local log_file="${LOG_DIR}/${session}.log"
  local env_prefix="CUDA_VISIBLE_DEVICES=${gpu} MAESTRO_RESULTS_ROOT=${RESULTS_ROOT}"
  local cmd=""

  cmd="source .venv/bin/activate && ${env_prefix} python -m maestro.training.evaluate_curriculum --config ${cfg} --curriculum ${curriculum} --seed ${seed} --results-root ${RESULTS_ROOT} --policy-path ${POLICY_PATH} --classification-groups difficulty --ner-metric span_f1 --budget-mode per_segment --budget-jitter-frac 0.0 --budget-multiplier ${budget_mult} --maestro-action-mode ${MAESTRO_ACTION_MODE}"

  cmd="set -euo pipefail; ${cmd} 2>&1 | tee \"${log_file}\"; status=\${PIPESTATUS[0]}; echo \${status} > \"${done_file}\"; exec bash"

  tmux new-session -d -s "${session}" -c "${ROOT_DIR}" "${cmd}"
  SESSIONS+=("${session}")
  DONE_FILES+=("${done_file}")
  SESSION_GPUS+=("${gpu}")
}

echo "=== Launching budget sensitivity evaluations ==="

echo "Curriculums: ${CURRICULUMS[*]}"
echo "Budget multipliers: ${BUDGET_MULTS[*]}"
echo "MAESTRO action mode: ${MAESTRO_ACTION_MODE}"
echo "Seeds: ${SEED_START}..$((SEED_START + NUM_SEEDS - 1))"
echo "GPUs: ${GPU_IDS[*]}"
echo "Results root: ${RESULTS_ROOT}"
echo ""

for budget_mult in "${BUDGET_MULTS[@]}"; do
  for curriculum in "${CURRICULUMS[@]}"; do
    for ((s=0; s<NUM_SEEDS; s++)); do
      seed=$((SEED_START + s))

      for cfg in "${CLASS_CONFIGS[@]}"; do
        gpu=${GPU_IDS[$((idx % ${#GPU_IDS[@]}))]}
        launch_session "classification" "${cfg}" "${curriculum}" "${seed}" "${budget_mult}" "${gpu}"
        idx=$((idx + 1))
      done

      for cfg in "${DET_CONFIGS[@]}"; do
        gpu=$(wait_for_idle_detection_gpu)
        launch_session "detection" "${cfg}" "${curriculum}" "${seed}" "${budget_mult}" "${gpu}"
        idx=$((idx + 1))
      done

      for cfg in "${NER_CONFIGS[@]}"; do
        gpu=${GPU_IDS[$((idx % ${#GPU_IDS[@]}))]}
        launch_session "ner" "${cfg}" "${curriculum}" "${seed}" "${budget_mult}" "${gpu}"
        idx=$((idx + 1))
      done
    done
  done
done

echo "Waiting for budget sensitivity runs to finish..."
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

python scripts/analyze_curriculum_results.py --results-dir "${RESULTS_ROOT}" --out-dir "${RESULTS_ROOT}" --write-summary
