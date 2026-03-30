#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

GPU_IDS_STR="${1:-${MAESTRO_EVAL_GPU_IDS:-0 1 2 4 5 6 7}}"
read -r -a GPU_IDS <<< "${GPU_IDS_STR}"

POLICY_PATH="${MAESTRO_POLICY_PATH:-}"
RESULTS_ROOT="${MAESTRO_RESULTS_ROOT:-curriculum_results}"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT_DIR}/.tmux_logs/maestro_eval_${RUN_STAMP}"

mkdir -p "${LOG_DIR}"

if [[ ${#GPU_IDS[@]} -eq 0 ]]; then
  echo "No GPU IDs provided." >&2
  exit 1
fi

if [[ -z "${POLICY_PATH}" ]]; then
  echo "Set MAESTRO_POLICY_PATH to a trained MAESTRO policy checkpoint." >&2
  exit 1
fi
if [[ ! -f "${POLICY_PATH}" ]]; then
  echo "MAESTRO policy not found at ${POLICY_PATH}" >&2
  exit 1
fi

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi

if [[ ! -f .venv/.deps_installed ]]; then
  .venv/bin/python -m pip install -U pip
  .venv/bin/python -m pip install -r requirements.txt
  touch .venv/.deps_installed
fi

TASKS=(
  "configs/experiments/cifar10_small_cnn.yaml|123|classification"
  "configs/experiments/fashion_mnist_small_cnn.yaml|43|classification"
  "configs/experiments/kmnist_small_cnn.yaml|44|classification"
  "configs/experiments/mnist_small_cnn.yaml|42|classification"
  "configs/experiments/shapes_noisy_tiny_yolo.yaml|7|detection"
  "configs/experiments/atis_mini_bilstm.yaml|1|ner"
)

if [[ ${#GPU_IDS[@]} -lt ${#TASKS[@]} ]]; then
  echo "Need at least ${#TASKS[@]} GPUs for this batch; got ${#GPU_IDS[@]}." >&2
  exit 1
fi

PIDS=()
DESCS=()
LOGS=()
DONE_FLAGS=()

launch_eval() {
  local config="$1"
  local seed="$2"
  local task="$3"
  local gpu="$4"
  local name
  name="$(basename "${config}" .yaml)"
  local log_file="${LOG_DIR}/${task}_${name}_seed${seed}.log"

  echo "[launch] gpu=${gpu} task=${task} seed=${seed} config=${config}"
  echo "[launch] log=${log_file}"

  PYTHONUNBUFFERED=1 \
  CUDA_VISIBLE_DEVICES="${gpu}" \
  MAESTRO_RESULTS_ROOT="${RESULTS_ROOT}" \
  .venv/bin/python -m maestro.training.evaluate_curriculum \
    --config "${config}" \
    --curriculum maestro \
    --seed "${seed}" \
    --results-root "${RESULTS_ROOT}" \
    --policy-path "${POLICY_PATH}" \
    --classification-groups difficulty \
    --ner-metric span_f1 \
    --budget-mode per_segment \
    --budget-jitter-frac 0.0 \
    > "${log_file}" 2>&1 &

  PIDS+=("$!")
  DESCS+=("${task} ${name} seed=${seed} gpu=${gpu}")
  LOGS+=("${log_file}")
  DONE_FLAGS+=(0)
}

echo "=== MAESTRO evaluation batch ==="
echo "Run stamp: ${RUN_STAMP}"
echo "Results root: ${RESULTS_ROOT}"
echo "Policy path: ${POLICY_PATH}"
echo "GPUs: ${GPU_IDS[*]}"
echo "Logs: ${LOG_DIR}"

for i in "${!TASKS[@]}"; do
  IFS="|" read -r config seed task <<< "${TASKS[$i]}"
  launch_eval "${config}" "${seed}" "${task}" "${GPU_IDS[$i]}"
done

overall_status=0
pending="${#PIDS[@]}"

while (( pending > 0 )); do
  echo "[status] $(date '+%Y-%m-%d %H:%M:%S') pending=${pending}"
  for i in "${!PIDS[@]}"; do
    if [[ "${DONE_FLAGS[$i]}" -ne 0 ]]; then
      continue
    fi

    pid="${PIDS[$i]}"
    if kill -0 "${pid}" 2>/dev/null; then
      continue
    fi

    if wait "${pid}"; then
      echo "[done] ${DESCS[$i]}"
    else
      status=$?
      echo "[fail] ${DESCS[$i]} exit=${status}"
      echo "[fail] inspect log: ${LOGS[$i]}"
      overall_status=1
    fi

    DONE_FLAGS[$i]=1
    pending=$((pending - 1))
  done

  if (( pending > 0 )); then
    sleep 20
  fi
done

echo "[post] refreshing ${RESULTS_ROOT}/curriculum_summary.csv"
if ! .venv/bin/python scripts/collect_curriculum_results.py \
  --results-dir "${RESULTS_ROOT}" \
  --output-csv "${RESULTS_ROOT}/curriculum_summary.csv" \
  --quiet; then
  echo "[warn] failed to refresh curriculum summary"
  overall_status=1
fi

echo "[post] writing aggregate analysis"
if ! .venv/bin/python scripts/analyze_curriculum_results.py \
  --results-dir "${RESULTS_ROOT}" \
  --out-dir "${RESULTS_ROOT}" \
  --write-summary; then
  echo "[warn] failed to write analysis artifacts"
  overall_status=1
fi

if [[ "${overall_status}" -eq 0 ]]; then
  echo "MAESTRO evaluation batch completed successfully."
else
  echo "MAESTRO evaluation batch finished with errors."
fi

exit "${overall_status}"
