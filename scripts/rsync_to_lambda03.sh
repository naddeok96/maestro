#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./scripts/rsync_to_lambda03.sh /remote/path [user@host]
#
# Examples:
#   ./scripts/rsync_to_lambda03.sh ~/maestro lambda03
#   REMOTE_USER=naddeok ./scripts/rsync_to_lambda03.sh /srv/maestro lambda03

REMOTE_DIR="${1:-}"
REMOTE_HOST="${2:-lambda03}"
shift $(( $# > 0 ? 1 : 0 )) || true
shift $(( $# > 0 ? 1 : 0 )) || true

REMOTE_USER="${REMOTE_USER:-$USER}"
REMOTE="${REMOTE_USER}@${REMOTE_HOST}"

DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
  shift
done

if [[ -z "${REMOTE_DIR}" ]]; then
  echo "Usage: $0 /remote/path [user@host] [--dry-run]" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PATHS=(
  "results/maestro_meta_training/20251222_105739/"
  "data/atis_mini/"
)

RSYNC_FLAGS=(-av --progress)
if [[ ${DRY_RUN} -eq 1 ]]; then
  RSYNC_FLAGS+=(--dry-run)
fi

ssh "${REMOTE}" "mkdir -p '${REMOTE_DIR}'"

for rel_path in "${PATHS[@]}"; do
  src="${ROOT_DIR}/${rel_path}"
  if [[ ! -e "${src}" ]]; then
    echo "Skipping missing path: ${rel_path}" >&2
    continue
  fi
  dest="${REMOTE_DIR}/${rel_path}"
  ssh "${REMOTE}" "mkdir -p '${dest}'"
  echo "Syncing ${rel_path} -> ${REMOTE}:${dest}"
  rsync "${RSYNC_FLAGS[@]}" "${src}" "${REMOTE}:${dest}"
 done

LOG_SRC="${ROOT_DIR}/results/maestro_meta_training/transitions.jsonl"
if [[ ! -f "${LOG_SRC}" ]]; then
  ALT_LOG="${ROOT_DIR}/results/maestro_meta_training/20251222_105739/transitions.jsonl"
  if [[ -f "${ALT_LOG}" ]]; then
    LOG_SRC="${ALT_LOG}"
  else
    LOG_SRC=""
  fi
fi
if [[ -n "${LOG_SRC}" ]]; then
  dest_dir="${REMOTE_DIR}/results/maestro_meta_training/"
  ssh "${REMOTE}" "mkdir -p '${dest_dir}'"
  echo "Syncing transitions.jsonl -> ${REMOTE}:${dest_dir}"
  rsync "${RSYNC_FLAGS[@]}" "${LOG_SRC}" "${REMOTE}:${dest_dir}/transitions.jsonl"
else
  echo "Skipping transitions.jsonl (not found locally)." >&2
fi

 echo "Done."
