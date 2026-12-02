#!/bin/bash
# Laptop <-> EC2 box helper for the final project.
#   tools/box.sh push              rsync code/docs to ~/fp on the box (never results/ or third_party/)
#   tools/box.sh pull              rsync ~/fp/results and docs/grader_validation.* back
#   tools/box.sh run '<cmd>'       run a command in ~/fp on the box
# The box address comes from ~/.cs2680_a4_box (BOX=user@ip, BOX_KEY=...), as in A4/A5.
set -euo pipefail
# shellcheck disable=SC1090
source "$HOME/.cs2680_a4_box"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
SSH=(ssh -i "$BOX_KEY" -o ConnectTimeout=10 "$BOX")
RSYNC_SSH="ssh -i $BOX_KEY -o ConnectTimeout=10"

case "${1:-}" in
  push)
    rsync -az -e "$RSYNC_SSH" \
      --exclude '.venv/' --exclude 'third_party/' --exclude 'results/' --exclude 'project-info/' \
      --exclude '__pycache__/' --exclude '.DS_Store' --exclude 'docs/grader_validation.*' \
      --exclude 'requirements.lock' --exclude 'pull.log' --exclude '*.sh.log' \
      --exclude 'pull_candidates*.sh' --exclude 'runs/' --exclude '.serve_key' \
      --exclude '*.log' --exclude 'tasks.json' \
      "$HERE/" "$BOX:fp/"
    echo "pushed $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo '?') to $BOX:fp"
    ;;
  pull)
    mkdir -p "$HERE/results"
    rsync -az -e "$RSYNC_SSH" "$BOX:fp/results/" "$HERE/results/" || true
    rsync -az -e "$RSYNC_SSH" "$BOX:fp/docs/grader_validation.*" "$HERE/docs/" || true
    rsync -az -e "$RSYNC_SSH" "$BOX:fp/requirements.lock" "$HERE/" || true
    rsync -az -e "$RSYNC_SSH" "$BOX:fp/tasks.json" "$HERE/" 2>/dev/null || true
    ;;
  run)
    shift
    "${SSH[@]}" "cd ~/fp && $*"
    ;;
  *)
    sed -n 2,6p "$0"; exit 2 ;;
esac
