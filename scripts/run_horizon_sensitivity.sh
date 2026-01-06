#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/run_horizon_sensitivity.sh "0 1" [config]

GPU_IDS_STR="${1:-""}"
CONFIG_PATH="${2:-configs/experiments/atis_mini_bilstm.yaml}"

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
if [[ ! -f .venv/.deps_installed ]]; then
  python -m pip install -U pip
  python -m pip install -r requirements.txt
  touch .venv/.deps_installed
fi

GPU_CSV=""
if [[ -n "${GPU_IDS_STR}" ]]; then
  GPU_CSV=$(echo "${GPU_IDS_STR}" | tr ' ' ',')
fi

ARGS=("--config" "${CONFIG_PATH}")
if [[ -n "${GPU_CSV}" ]]; then
  ARGS+=("--gpus" "${GPU_CSV}")
fi

python common_sense_sweep_horizon_sensitivity.py "${ARGS[@]}"
