"""Seeded task selection for the experiment (pre-registered; run before any agent run).

1. Filter docs/task_catalog.csv with fixed, programmatic rules (below).
2. Shuffle each tier's eligible tasks with random.Random(SEED).
3. Walk each tier's order: the first CAL[tier] tasks that pass grader validation are
   calibration tasks, the next HELD[tier] that pass are held-out tasks. Validation
   results come from docs/grader_validation.json (written by validate_grader.py);
   tasks not yet validated are listed as pending, so validation can proceed in order
   and only as many images as needed are pulled.
4. The 128k boundary subset is the first BOUNDARY[tier] held-out tasks of each tier
   (in the shuffled order).

Writes tasks.json (when complete) and prints the per-tier order with status.

Usage: python3 harness/select_tasks.py [--order-only]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "docs" / "task_catalog.csv"
VALIDATION = ROOT / "docs" / "grader_validation.json"
OUT = ROOT / "tasks.json"

SEED = 2680
TIERS = ("Easy", "Medium", "Hard")
CAL = {"Easy": 1, "Medium": 1, "Hard": 1}
HELD = {"Easy": 8, "Medium": 4, "Hard": 2}
BOUNDARY = {"Easy": 2, "Medium": 2, "Hard": 2}

MAX_IMAGE_MB = 1000      # compressed size on GHCR
MAX_SPEC_BYTES = 80_000  # ~20k tokens: the spec alone stays far below the 48k trigger
MIN_TESTS = 10
# Documented grader/image defects (NL2RepoBench issues #12, #17, #21, #23, #24), plus
# tasks whose tests need things the sandbox cannot provide.
KNOWN_BAD = {
    "justext", "asteval", "pytorch-grad-cam",          # #21 upstream package preinstalled
    "markdownify", "icecream", "boto",                 # #23 missing deps / no pytest
    "more-Itertools",                                  # #17 invalid docker tag
    "humanize", "python-pathspec", "pytest-cov",       # #12/#24 agent-written tests counted
    "pyperclip",                                       # 2 tests, needs a clipboard
    "pyautogui",                                       # needs a display (xvfb-run)
}
# The official grader splits commands with shlex and runs them without a shell (#13).
SHELL_SYNTAX = re.compile(r"&|\||;|>|<|\$\(|`")
SHELL_BUILTINS = ("set ", "echo ", "touch ", "export ", "cd ", "source ")


def eligible(row: dict) -> tuple[bool, str]:
    cmds = json.loads(row["test_commands"])
    if row["task"] in KNOWN_BAD:
        return False, "known grader/image defect"
    if int(row["image_mb"] or 10**9) > MAX_IMAGE_MB:
        return False, f"image {row['image_mb']} MB"
    if int(row["spec_bytes"]) > MAX_SPEC_BYTES:
        return False, f"spec {int(row['spec_bytes']) // 1000} KB"
    if int(row["tests"]) < MIN_TESTS:
        return False, f"{row['tests']} tests"
    for c in cmds:
        if SHELL_SYNTAX.search(c) or c.strip().startswith(SHELL_BUILTINS):
            return False, f"shell syntax in {c!r}"
    pytest_cmds = [c for c in cmds if "pytest" in c]
    if not pytest_cmds:
        return False, "no pytest command"
    for c in pytest_cmds:
        args = [a for a in c.split() if not a.startswith("-") and "pytest" not in a
                and a not in ("python", "xvfb-run", "0")]
        if not args:  # bare `pytest`: agent-written tests anywhere would be collected
            return False, "pytest without an explicit test path"
    return True, ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--order-only", action="store_true", help="print the order, write nothing")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(CATALOG, newline="")))
    validation = json.loads(VALIDATION.read_text()) if VALIDATION.exists() else {}
    rng = random.Random(SEED)

    result = {"seed": SEED, "rules": {
        "max_image_mb": MAX_IMAGE_MB, "max_spec_bytes": MAX_SPEC_BYTES, "min_tests": MIN_TESTS,
        "known_bad": sorted(KNOWN_BAD)}, "calibration": [], "heldout": [], "boundary": [],
        "order": {}, "excluded": {}}
    complete = True
    for tier in TIERS:
        pool = sorted(r["task"] for r in rows if r["tier"] == tier and eligible(r)[0])
        for r in rows:
            ok, why = eligible(r)
            if r["tier"] == tier and not ok:
                result["excluded"][r["task"]] = why
        rng.shuffle(pool)
        result["order"][tier] = pool
        need_cal, need_held = CAL[tier], HELD[tier]
        print(f"\n{tier}: {len(pool)} eligible (need {need_cal} cal + {need_held} held-out)")
        held_this_tier = []
        for t in pool:
            v = validation.get(t)
            status = "pending" if v is None else ("PASS" if v.get("valid") else "FAIL: " + v.get("why", ""))
            role = ""
            if v is not None and v.get("valid"):
                if need_cal:
                    result["calibration"].append(t); need_cal -= 1; role = "calibration"
                elif need_held:
                    result["heldout"].append(t); held_this_tier.append(t); need_held -= 1; role = "held-out"
            print(f"  {t:24} {status:10} {role}")
            if v is None and (need_cal or need_held):
                complete = False
            if not need_cal and not need_held:
                break
        result["boundary"] += held_this_tier[:BOUNDARY[tier]]
        if need_cal or need_held:
            complete = False

    if args.order_only:
        return 0
    if complete:
        OUT.write_text(json.dumps(result, indent=2) + "\n")
        print(f"\nwrote {OUT}")
    else:
        print("\nselection incomplete: validate the pending tasks above, in order, then rerun",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
