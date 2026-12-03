#!/bin/bash
# Exploratory TS phase (docs/PREREG_TS.md): TS + same-session A and T, 14 held-out tasks x 3 reps = 126 runs.
# Run on the box inside tmux:   tmux new -d -s ts 'bash ~/fp/tools/launch_ts.sh'
# The key is read from ~/fp/.serve_key at run time (never written here or printed).
set -euo pipefail
cd ~/fp
export FP_API_KEY="$(cat .serve_key)"
T=$(.venv/bin/python -c "import json; print(' '.join(json.load(open('tasks.json'))['heldout']))")
# shellcheck disable=SC2086
exec .venv/bin/python harness/run_matrix.py --phase ts --tasks $T --arms TS A T --budget 64k --reps 3 \
  --workers 16 --seed 2681 > results/ts.out 2>&1
