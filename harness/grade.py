"""Grade one workspace with the official NL2Repo-Bench grader (unchanged).

Calls third_party/NL2RepoBench/openhands/post_processor.py::post_process_task on a
*copy* of the workspace (the grader deletes packaging and test files in place), with
a hard timeout (the official grader has none), then removes the per-run test image.

Score = the official one: sum of "(N) passed" over pytest commands, and
fraction = min(passed / declared_total, 1).

CLI (used by run_task.py and validate_grader.py; prints one JSON line):
  python harness/grade.py --task jsonlines --workspace /path/to/workspace --id run123 \
      [--timeout 1800] [--out result.json]
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "third_party" / "NL2RepoBench"
DEFAULT_TIMEOUT_S = 600  # official gradings take 10-90 s; longer = the submission's tests hang


def task_spec(task: str) -> dict:
    d = BENCH / "test_files" / task
    return {
        "task": task,
        "tests": int((d / "test_case_count.txt").read_text().strip()),
        "test_commands": json.loads((d / "test_commands.json").read_text()),
        "test_files": json.loads((d / "test_files.json").read_text()),
        "spec": (d / "start.md").read_text(),
    }


def _grade_inprocess(task: str, workspace: Path, gid: str) -> dict:
    """Runs inside a child process (see grade()). Imports the official grader."""
    sys.path.insert(0, str(BENCH))
    os.chdir(BENCH)  # the grader's modules use paths relative to the repo root
    from openhands.post_processor import post_process_task  # noqa: E402
    from test_data_service import TestData  # noqa: E402

    spec = task_spec(task)
    td = TestData(task, spec["tests"], spec["test_commands"], spec["test_files"], "", "")
    log = logging.getLogger("grade")
    work = Path(tempfile.mkdtemp(prefix=f"grade-{gid}-"))
    try:
        ws = work / "workspace"
        shutil.copytree(workspace, ws, symlinks=True)
        # The official grader zips the workspace first, and zip rejects mtimes before 1980
        # (some sdists ship them). Reset times on our private copy; contents are untouched.
        now = time.time()
        for f in ws.rglob("*"):
            if f.is_file() and not f.is_symlink():
                os.utime(f, (now, now))
        res = post_process_task(gid, str(ws), td, log)
        out = {"status": res.get("status"), "error": res.get("error")}
        if res.get("status") == "success":
            pr = res["pytest_results"]
            out.update(passed=pr["passed"], failed=pr["failed"], errors=pr["errors"],
                       total=pr["total"], frac=pr["success_rate"])
            out["commands"] = [{"command": c["command"], "exit_code": c["exit_code"],
                                "output_tail": c["output"][-6000:]}
                               for c in res["test_results"]["command_results"]]
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _cleanup_docker(gid: str) -> None:
    name = f"python-test-{gid}"
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    subprocess.run(["docker", "rmi", "-f", name], capture_output=True)


GRADE_SLOTS = int(os.environ.get("FP_GRADE_SLOTS", "4"))


@contextlib.contextmanager
def grade_slot():
    """At most GRADE_SLOTS gradings at once across processes (lock files in /tmp)."""
    while True:
        for i in range(GRADE_SLOTS):
            f = open(f"/tmp/fp-grade-slot-{i}.lock", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            try:
                yield i
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
                f.close()
            return
        time.sleep(3)


def grade(task: str, workspace: Path, gid: str | None = None,
          timeout_s: int = DEFAULT_TIMEOUT_S) -> dict:
    """Grade in a child process with a timeout. Never raises; returns a result dict."""
    with grade_slot():
        return _grade(task, workspace, gid, timeout_s)


def _grade(task: str, workspace: Path, gid: str | None, timeout_s: int) -> dict:
    gid = (gid or uuid.uuid4().hex[:12]).lower()
    t0 = time.time()
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", "--task", task,
           "--workspace", str(Path(workspace).resolve()), "--id", gid]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        line = next((ln for ln in reversed(p.stdout.splitlines()) if ln.startswith("{")), None)
        out = json.loads(line) if line else {"status": "error",
                                             "error": f"no result; rc={p.returncode}; "
                                                      f"stderr tail: {p.stderr[-800:]}"}
    except subprocess.TimeoutExpired:
        out = {"status": "grader_timeout", "error": f"grading exceeded {timeout_s}s"}
    finally:
        _cleanup_docker(gid)
    if out.get("status") != "success":
        out.setdefault("passed", 0)
        out.setdefault("frac", 0.0)
    out.update(task=task, grade_id=gid, grade_seconds=round(time.time() - t0, 1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--id", default=None)
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        logging.basicConfig(level=logging.WARNING)
        try:
            res = _grade_inprocess(args.task, args.workspace, args.id)
        except Exception as e:  # noqa: BLE001
            res = {"status": "error", "error": f"{type(e).__name__}: {e}"}
        print(json.dumps(res))
        return 0
    res = grade(args.task, args.workspace, args.id, args.timeout)
    if args.out:
        args.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "commands"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
