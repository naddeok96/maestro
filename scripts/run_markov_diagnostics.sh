#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/run_markov_diagnostics.sh "0" [log_path]

LOG_PATH="${2:-${MARKOV_LOG_PATH:-}}"

if [[ -z "${LOG_PATH}" ]]; then
  echo "Provide a transitions log as the second argument or via MARKOV_LOG_PATH." >&2
  exit 1
fi

if [[ ! -f "${LOG_PATH}" ]]; then
  echo "No transitions log found at ${LOG_PATH}" >&2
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

python scripts/markov_diagnostics.py --log-path "${LOG_PATH}"
