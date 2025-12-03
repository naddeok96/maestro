#!/usr/bin/env bash
set -euo pipefail

# Kill tmux sessions started by the MAESTRO run scripts.
# Usage: ./scripts/kill_run_sessions.sh [prefixes...]
# Defaults: exp_ shapes_ ner_ all_ curriculum_

PREFIXES=("$@")
if [[ ${#PREFIXES[@]} -eq 0 ]]; then
  PREFIXES=(exp_ shapes_ ner_ all_ curriculum_ standard_)
fi

sessions=$(tmux list-sessions -F "#{session_name}" 2>/dev/null || true)
if [[ -z "${sessions}" ]]; then
  echo "No tmux sessions found."
  exit 0
fi

to_kill=()
for s in ${sessions}; do
  for p in "${PREFIXES[@]}"; do
    if [[ "${s}" == ${p}* ]]; then
      to_kill+=("${s}")
      break
    fi
  done
done

if [[ ${#to_kill[@]} -eq 0 ]]; then
  echo "No matching tmux sessions to kill."
  exit 0
fi

for s in "${to_kill[@]}"; do
  echo "Killing tmux session: ${s}"
  tmux kill-session -t "${s}" || true
done

echo "Done."
