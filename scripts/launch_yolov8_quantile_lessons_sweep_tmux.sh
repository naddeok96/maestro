#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

DATASET_ROOT="${DATASET_ROOT:-/data/TGSSE/IJCNN 2023/1 Drone/yolo_format/}"
MODEL_PATH="${MODEL_PATH:-${ROOT_DIR}/yolov8n.pt}"
POLICY_PATH="${POLICY_PATH:-${ROOT_DIR}/results/maestro_meta_training/20251222_105739/maestro_policy_step24231.pt}"
POLICY_SOURCE_RUN="${POLICY_SOURCE_RUN:-${ROOT_DIR}/maestro_search_results/curriculum/shapes/tiny_yolo/noisy_maestro_multitask_20251222_classification_train_match_stochastic_a0/20260313_175933_772456_seed7_noisy_maestro_multitask_20251222_classification_train_match_stochastic_a0.json}"
ACTION_MODE="${ACTION_MODE:-stochastic}"
MAESTRO_USAGE_MODE="${MAESTRO_USAGE_MODE:-continuous_sigmoid}"
ACTION_SEED="${ACTION_SEED:-0}"
MAESTRO_BUDGET_MODE="${MAESTRO_BUDGET_MODE:-remaining}"
LESSON_SWEEP="${LESSON_SWEEP:-1,3,5,10,20,50}"
MAESTRO_GPUS="${MAESTRO_GPUS:-1,2,4,5,6,7}"
STD_GPU="${STD_GPU:-0}"
EPOCHS="${EPOCHS:-100}"
BATCH="${BATCH:-128}"
IMGSZ="${IMGSZ:-640}"
WORKERS="${WORKERS:-8}"
SEED="${SEED:-7}"
EXP_STAMP="$(date +%Y%m%d_%H%M%S)"
EXPERIMENT_ROOT="${1:-${ROOT_DIR}/outputs/yolov8_quantile_ijcnn2023_1drone_sweep_${EXP_STAMP}}"

IFS=',' read -r -a LESSON_VALUES <<< "${LESSON_SWEEP}"
IFS=',' read -r -a GPU_VALUES <<< "${MAESTRO_GPUS}"

if [[ "${#GPU_VALUES[@]}" -lt "${#LESSON_VALUES[@]}" ]]; then
  echo "Need at least ${#LESSON_VALUES[@]} GPUs in MAESTRO_GPUS for lesson sweep ${LESSON_SWEEP}" >&2
  exit 1
fi

LOG_DIR="${ROOT_DIR}/.tmux_logs/yolov8_quantile_sweep_${EXP_STAMP}"
mkdir -p "${LOG_DIR}" "${EXPERIMENT_ROOT}/comparisons"

STD_ROOT="${EXPERIMENT_ROOT}/baseline_standard"
STD_LOG="${LOG_DIR}/standard.log"
STD_DONE="${LOG_DIR}/standard.exit"
STD_SUMMARY="${STD_ROOT}/standard/evaluation_summary.json"
STD_SESSION="y8stdsweep_${EXP_STAMP}"

STD_CMD="set -euo pipefail; cd '${ROOT_DIR}'; export CUDA_VISIBLE_DEVICES='${STD_GPU}'; source .venv/bin/activate && python scripts/run_yolov8_quantile_experiment.py train --curriculum standard --dataset-root '${DATASET_ROOT}' --experiment-root '${STD_ROOT}' --model '${MODEL_PATH}' --epochs ${EPOCHS} --lessons 1 --batch ${BATCH} --imgsz ${IMGSZ} --workers ${WORKERS} --device 0 --seed ${SEED} 2>&1 | tee '${STD_LOG}'; status=\${PIPESTATUS[0]}; echo \${status} > '${STD_DONE}'; echo 'standard sweep session finished with status' \${status}; exec bash"
tmux new-session -d -s "${STD_SESSION}" "${STD_CMD}"

SESSION_LIST=("${STD_SESSION}")

for idx in "${!LESSON_VALUES[@]}"; do
  lesson="${LESSON_VALUES[$idx]}"
  gpu="${GPU_VALUES[$idx]}"
  run_root="${EXPERIMENT_ROOT}/maestro_lessons_${lesson}"
  maestro_log="${LOG_DIR}/maestro_lessons_${lesson}.log"
  maestro_done="${LOG_DIR}/maestro_lessons_${lesson}.exit"
  maestro_summary="${run_root}/maestro/evaluation_summary.json"
  compare_log="${LOG_DIR}/compare_lessons_${lesson}.log"
  compare_done="${LOG_DIR}/compare_lessons_${lesson}.exit"
  compare_output="${EXPERIMENT_ROOT}/comparisons/lessons_${lesson}.json"
  maestro_session="y8maeL${lesson}_${EXP_STAMP}"
  compare_session="y8cmpL${lesson}_${EXP_STAMP}"

  maestro_cmd="set -euo pipefail; cd '${ROOT_DIR}'; export CUDA_VISIBLE_DEVICES='${gpu}'; source .venv/bin/activate && python scripts/run_yolov8_quantile_experiment.py train --curriculum maestro --dataset-root '${DATASET_ROOT}' --experiment-root '${run_root}' --model '${MODEL_PATH}' --epochs ${EPOCHS} --lessons ${lesson} --batch ${BATCH} --imgsz ${IMGSZ} --workers ${WORKERS} --device 0 --seed ${SEED} --policy-path '${POLICY_PATH}' --policy-source-run '${POLICY_SOURCE_RUN}' --maestro-action-mode ${ACTION_MODE} --maestro-usage-mode ${MAESTRO_USAGE_MODE} --maestro-action-seed ${ACTION_SEED} --maestro-budget-mode ${MAESTRO_BUDGET_MODE} 2>&1 | tee '${maestro_log}'; status=\${PIPESTATUS[0]}; echo \${status} > '${maestro_done}'; echo 'maestro lessons ${lesson} session finished with status' \${status}; exec bash"

  compare_cmd="set -euo pipefail; cd '${ROOT_DIR}'; while [[ ! -f '${STD_SUMMARY}' || ! -f '${maestro_summary}' ]]; do sleep 30; done; source .venv/bin/activate && python scripts/run_yolov8_quantile_experiment.py compare --standard-summary '${STD_SUMMARY}' --maestro-summary '${maestro_summary}' --output '${compare_output}' 2>&1 | tee '${compare_log}'; status=\${PIPESTATUS[0]}; echo \${status} > '${compare_done}'; echo 'compare lessons ${lesson} session finished with status' \${status}; exec bash"

  tmux new-session -d -s "${maestro_session}" "${maestro_cmd}"
  tmux new-session -d -s "${compare_session}" "${compare_cmd}"
  SESSION_LIST+=("${maestro_session}" "${compare_session}")
done

printf 'experiment_root=%s\n' "${EXPERIMENT_ROOT}"
printf 'standard_session=%s\n' "${STD_SESSION}"
printf 'lesson_sweep=%s\n' "${LESSON_SWEEP}"
printf 'maestro_usage_mode=%s\n' "${MAESTRO_USAGE_MODE}"
printf 'sessions=%s\n' "${SESSION_LIST[*]}"
printf 'log_dir=%s\n' "${LOG_DIR}"
