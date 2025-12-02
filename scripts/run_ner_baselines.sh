#!/usr/bin/env bash
set -euo pipefail

# Usage: ./scripts/run_ner_baselines.sh configs/experiments/atis_*.yaml

if [[ $# -gt 0 ]]; then
  CONFIGS=("$@")
else
  CONFIGS=(configs/experiments/atis_*.yaml)
fi

if [[ ${#CONFIGS[@]} -eq 0 ]]; then
  echo "No NER config paths provided" >&2
  exit 1
fi

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi

source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt

SESSION_PREFIX="ner_"
ROOT_DIR="$(pwd)"
DONE_DIR="${ROOT_DIR}/.tmux_done_ner"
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
  name=$(basename "$cfg")
  name="${name%.*}"
  session="${SESSION_PREFIX}${name}"
  if tmux has-session -t "${session}" 2>/dev/null; then
    echo "Killing existing session ${session}"
    tmux kill-session -t "${session}"
  fi
  done_file="${DONE_DIR}/${session}.done"
  log_file="${LOG_DIR}/${session}.log"
  cmd="set -euo pipefail; source .venv/bin/activate && python -m maestro.training.train_ner --config ${cfg} 2>&1 | tee \"${log_file}\"; status=\${PIPESTATUS[0]}; echo \${status} > \"${done_file}\"; echo \"${session} finished with status \${status}. Session left open.\"; exec bash"
  echo "Launching ${session} on CPU with config ${cfg}"
  tmux new-session -d -s "${session}" -c "${ROOT_DIR}" "${cmd}"
  SESSIONS+=("${session}")
  DONE_FILES+=("${done_file}")
  idx=$((idx + 1))
done

echo "Waiting for NER runs to finish (done markers)..."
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

echo "All NER sessions completed."
