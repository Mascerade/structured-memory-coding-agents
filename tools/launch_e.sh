#!/bin/bash
# Exploratory E phase (docs/PREREG_E.md): E + same-session A, 14 held-out tasks x 3 reps = 84 runs.
# Run on the box inside tmux:   tmux new -d -s e 'bash ~/fp/tools/launch_e.sh'
# The key is read from ~/fp/.serve_key at run time (never written here or printed).
set -euo pipefail
cd ~/fp
export FP_API_KEY="$(cat .serve_key)"
T=$(.venv/bin/python -c "import json; print(' '.join(json.load(open('tasks.json'))['heldout']))")
# shellcheck disable=SC2086
exec .venv/bin/python harness/run_matrix.py --phase e --tasks $T --arms E A --budget 64k --reps 3 \
  --workers 16 --seed 2682 > results/e.out 2>&1
