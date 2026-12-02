"""Run a batch of (task, arm, budget, rep) runs concurrently, in a seeded shuffled order, resumable.

  .venv/bin/python harness/run_matrix.py --phase calib --tasks cherry plac bleach \
      --arms B1 B2 A T --budget 64k --reps 1 --workers 12

- The schedule is written to results/<phase>/schedule.json on first use and reused afterwards
  (so a restart resumes the same order). Runs with a result.json are skipped.
- Each run is a separate process (harness/run_task.py) with a hard timeout.
- Before launching a run, the model endpoint must answer /v1/models (waits while it is down,
  so a relay outage does not burn runs).
- Progress: results/<phase>/progress.log.
- --rerun-infra deletes and reruns runs whose result shows an infrastructure failure
  (agent error:* exit, grader error, or no workspace; a grader timeout scores 0 and is kept), per the pre-registered rule;
  each rerun is appended to results/<phase>/reruns.log.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
LOCK = threading.Lock()


def log(phase_dir: Path, msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    with LOCK:
        print(line, flush=True)
        with open(phase_dir / "progress.log", "a") as f:
            f.write(line + "\n")


def endpoint_ok(base: str, key: str) -> bool:
    try:
        req = urllib.request.Request(base.rstrip("/") + "/models",
                                     headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def wait_endpoint(base: str, key: str, phase_dir: Path) -> None:
    waited = 0
    while not endpoint_ok(base, key):
        if waited % 300 == 0:
            log(phase_dir, f"endpoint {base} down; waiting ({waited}s)")
        time.sleep(15)
        waited += 15


def run_id(task: str, arm: str, budget: str, rep: int) -> str:
    return f"{task}__{arm}__{budget}__r{rep}"


def is_infra_failure(res: dict) -> bool:
    # A grader timeout is NOT infrastructure: the submission's own tests hang, and the official
    # grader (no timeout) would never report a pass count either. It scores 0 and is kept.
    return (str(res.get("exit_status", "")).startswith("error:")
            or res.get("grade_status") in ("error", "no_workspace"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", default=["B1", "B2", "A", "T"])
    ap.add_argument("--budget", default="64k")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2680)
    ap.add_argument("--step-limit", type=int, default=150)
    ap.add_argument("--wall-time", type=int, default=3600)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rerun-infra", action="store_true")
    args = ap.parse_args()

    phase_dir = ROOT / "results" / args.phase
    phase_dir.mkdir(parents=True, exist_ok=True)
    sched_path = phase_dir / "schedule.json"
    if sched_path.exists():
        sched = json.loads(sched_path.read_text())
    else:
        sched = [{"task": t, "arm": a, "budget": args.budget, "rep": r}
                 for t in args.tasks for a in args.arms for r in range(1, args.reps + 1)]
        random.Random(args.seed).shuffle(sched)
        sched_path.write_text(json.dumps({"seed": args.seed, "step_limit": args.step_limit,
                                          "wall_time": args.wall_time, "runs": sched}, indent=1))
        sched = json.loads(sched_path.read_text())
    runs = sched["runs"]
    step_limit, wall_time = sched["step_limit"], sched["wall_time"]

    base = os.environ.get("FP_API_BASE", "http://172.17.0.1:30000/v1")
    key = os.environ.get("FP_API_KEY", "none")

    todo = []
    for r in runs:
        out = phase_dir / run_id(r["task"], r["arm"], r["budget"], r["rep"])
        res_path = out / "result.json"
        if res_path.exists():
            res = json.loads(res_path.read_text())
            if args.rerun_infra and is_infra_failure(res):
                with open(phase_dir / "reruns.log", "a") as f:
                    f.write(json.dumps({"t": time.time(), "run_id": out.name,
                                        "exit_status": res.get("exit_status"),
                                        "grade_status": res.get("grade_status")}) + "\n")
                shutil.rmtree(out)
            else:
                continue
        todo.append((r, out))
    log(phase_dir, f"{len(runs)} runs in schedule, {len(todo)} to do, workers={args.workers}")
    if args.dry_run:
        for r, out in todo:
            print(out.name)
        return 0

    def one(item):
        r, out = item
        wait_endpoint(base, key, phase_dir)
        out.mkdir(parents=True, exist_ok=True)
        cmd = [PY, str(ROOT / "harness" / "run_task.py"), "--task", r["task"], "--arm", r["arm"],
               "--budget", r["budget"], "--rep", str(r["rep"]), "--out", str(out),
               "--step-limit", str(step_limit), "--wall-time", str(wall_time)]
        log(phase_dir, f"START {out.name}")
        t0 = time.time()
        with open(out / "run.log", "w") as lf:
            try:
                subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=wall_time + 2700,
                               env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            except subprocess.TimeoutExpired:
                lf.write("\nKILLED: run exceeded its hard timeout\n")
        res_path = out / "result.json"
        if res_path.exists():
            res = json.loads(res_path.read_text())
            log(phase_dir, f"END   {out.name} exit={res.get('exit_status')} steps={res.get('steps')} "
                           f"comp={res.get('n_compactions')} passed={res.get('passed')}/"
                           f"{res.get('declared_tests')} ({res.get('frac', 0):.0%}) "
                           f"{(time.time() - t0) / 60:.1f} min")
        else:
            log(phase_dir, f"END   {out.name} NO RESULT ({(time.time() - t0) / 60:.1f} min)")

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, todo))
    log(phase_dir, "phase done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
