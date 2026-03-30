#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

DATASET_ROOT="${DATASET_ROOT:-/data/TGSSE/IJCNN 2023/1 Drone/yolo_format/}"
MODEL_PATH="${MODEL_PATH:-${ROOT_DIR}/yolov8n.pt}"
POLICY_PATH="${POLICY_PATH:-${ROOT_DIR}/results/maestro_meta_training/20251222_105739/maestro_policy_final.pt}"
POLICY_SOURCE_RUN="${POLICY_SOURCE_RUN:-${ROOT_DIR}/maestro_search_results/curriculum/shapes/tiny_yolo/noisy_maestro_multitask_20251222_final_benchmark_mean/20260313_185211_560417_seed7_noisy_maestro_multitask_20251222_final_benchmark_mean.json}"
ACTION_MODE="${ACTION_MODE:-mean}"
MAESTRO_USAGE_MODE="${MAESTRO_USAGE_MODE:-discrete}"
ACTION_SEED="${ACTION_SEED:-0}"
MAESTRO_BUDGET_MODE="${MAESTRO_BUDGET_MODE:-remaining}"
MAESTRO_FINAL_BUDGET_MODE="${MAESTRO_FINAL_BUDGET_MODE:-raw}"
EXP_STAMP="$(date +%Y%m%d_%H%M%S)"
SWEEP_ROOT="${1:-${ROOT_DIR}/outputs/yolov8_quantile_group_order_sweep_${EXP_STAMP}}"
STD_GPU="${STD_GPU:-0}"
MAESTRO_GPUS=(${MAESTRO_GPUS:-1 2 4 5 6 7})
EPOCHS="${EPOCHS:-25}"
LESSONS="${LESSONS:-3}"
MAESTRO_HORIZON="${MAESTRO_HORIZON:-${EPOCHS}}"
BATCH="${BATCH:-32}"
IMGSZ="${IMGSZ:-640}"
WORKERS="${WORKERS:-8}"
SEED="${SEED:-7}"
OPTIMIZER="${OPTIMIZER:-Adam}"
LR0="${LR0:-0.001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0005}"
PROBE_IMAGES_PER_GROUP="${PROBE_IMAGES_PER_GROUP:-64}"
PROBE_BATCH_SIZE="${PROBE_BATCH_SIZE:-64}"
VAL_LOSS_BATCHES="${VAL_LOSS_BATCHES:-0}"

PERMUTATIONS=(
  "easy,medium,hard"
  "easy,hard,medium"
  "medium,easy,hard"
  "medium,hard,easy"
  "hard,easy,medium"
  "hard,medium,easy"
)

if [[ "${#MAESTRO_GPUS[@]}" -lt "${#PERMUTATIONS[@]}" ]]; then
  echo "Need at least ${#PERMUTATIONS[@]} MAESTRO_GPUS entries, got ${#MAESTRO_GPUS[@]}" >&2
  exit 1
fi

LOG_DIR="${ROOT_DIR}/.tmux_logs/yolov8_quantile_group_order_${EXP_STAMP}"
mkdir -p "${LOG_DIR}" "${SWEEP_ROOT}"

STANDARD_ROOT="${SWEEP_ROOT}/standard_reference"
STD_SUMMARY="${STANDARD_ROOT}/standard/evaluation_summary.json"
STD_SESSION="y8stdord_${EXP_STAMP}"
STD_LOG="${LOG_DIR}/standard.log"

STD_CMD="set -euo pipefail; cd '${ROOT_DIR}'; export CUDA_VISIBLE_DEVICES='${STD_GPU}'; source .venv/bin/activate && python scripts/run_yolov8_quantile_experiment.py train --curriculum standard --dataset-root '${DATASET_ROOT}' --experiment-root '${STANDARD_ROOT}' --model '${MODEL_PATH}' --epochs ${EPOCHS} --lessons ${LESSONS} --batch ${BATCH} --imgsz ${IMGSZ} --workers ${WORKERS} --device 0 --seed ${SEED} --optimizer ${OPTIMIZER} --lr0 ${LR0} --weight-decay ${WEIGHT_DECAY} 2>&1 | tee '${STD_LOG}'; status=\${PIPESTATUS[0]}; echo 'standard session finished with status' \${status}; exec bash"
tmux new-session -d -s "${STD_SESSION}" "${STD_CMD}"

echo "sweep_root=${SWEEP_ROOT}"
echo "standard_session=${STD_SESSION}"
echo "standard_log=${STD_LOG}"

for idx in "${!PERMUTATIONS[@]}"; do
  perm="${PERMUTATIONS[$idx]}"
  gpu="${MAESTRO_GPUS[$idx]}"
  label="${perm//,/_}"
  run_root="${SWEEP_ROOT}/maestro_order_${label}"
  maestro_summary="${run_root}/maestro/evaluation_summary.json"
  compare_output="${run_root}/comparison.json"

  mae_session="y8maeord${idx}_${EXP_STAMP}"
  cmp_session="y8cmpord${idx}_${EXP_STAMP}"
  mae_log="${LOG_DIR}/maestro_${label}.log"
  cmp_log="${LOG_DIR}/compare_${label}.log"

  mae_cmd="set -euo pipefail; cd '${ROOT_DIR}'; export CUDA_VISIBLE_DEVICES='${gpu}'; source .venv/bin/activate && python scripts/run_yolov8_quantile_experiment.py train --curriculum maestro --dataset-root '${DATASET_ROOT}' --experiment-root '${run_root}' --model '${MODEL_PATH}' --epochs ${EPOCHS} --lessons ${LESSONS} --maestro-horizon ${MAESTRO_HORIZON} --batch ${BATCH} --imgsz ${IMGSZ} --workers ${WORKERS} --device 0 --seed ${SEED} --optimizer ${OPTIMIZER} --lr0 ${LR0} --weight-decay ${WEIGHT_DECAY} --policy-path '${POLICY_PATH}' --policy-source-run '${POLICY_SOURCE_RUN}' --maestro-action-mode ${ACTION_MODE} --maestro-usage-mode ${MAESTRO_USAGE_MODE} --maestro-action-seed ${ACTION_SEED} --maestro-budget-mode ${MAESTRO_BUDGET_MODE} --maestro-final-budget-mode ${MAESTRO_FINAL_BUDGET_MODE} --maestro-group-order '${perm}' --probe-images-per-group ${PROBE_IMAGES_PER_GROUP} --probe-batch-size ${PROBE_BATCH_SIZE} --val-loss-batches ${VAL_LOSS_BATCHES} 2>&1 | tee '${mae_log}'; status=\${PIPESTATUS[0]}; echo 'maestro session finished with status' \${status}; exec bash"
  cmp_cmd="set -euo pipefail; cd '${ROOT_DIR}'; while [[ ! -f '${STD_SUMMARY}' || ! -f '${maestro_summary}' ]]; do sleep 30; done; source .venv/bin/activate && python scripts/run_yolov8_quantile_experiment.py compare --standard-summary '${STD_SUMMARY}' --maestro-summary '${maestro_summary}' --output '${compare_output}' 2>&1 | tee '${cmp_log}'; status=\${PIPESTATUS[0]}; echo 'compare session finished with status' \${status}; exec bash"

  tmux new-session -d -s "${mae_session}" "${mae_cmd}"
  tmux new-session -d -s "${cmp_session}" "${cmp_cmd}"

  echo "maestro_session[${label}]=${mae_session}"
  echo "compare_session[${label}]=${cmp_session}"
  echo "maestro_log[${label}]=${mae_log}"
  echo "compare_log[${label}]=${cmp_log}"
done
