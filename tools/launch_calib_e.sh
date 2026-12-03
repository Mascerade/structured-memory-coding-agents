#!/bin/bash
# Calibration check for arm E (docs/PREREG_E.md): E on the 3 calibration tasks, 1 run each (not held out).
#   tmux new -d -s calib_e 'bash ~/fp/tools/launch_calib_e.sh'
set -euo pipefail
cd ~/fp
export FP_API_KEY="$(cat .serve_key)"
exec .venv/bin/python harness/run_matrix.py --phase calib_e --tasks cherry plac bleach --arms E --budget 64k \
  --reps 1 --workers 3 --seed 2682 > results/calib_e.out 2>&1
