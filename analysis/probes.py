"""Mechanism probes: what happens around compactions (pre-registered secondary measures).

  python3 analysis/probes.py results/main [--json analysis/probes_main.json] [--md docs/probes_main.md]

Per run (from traj.json, events.jsonl, calls.jsonl):
- spec_rereads_after / _before: commands that read start.md (cat/sed/head/grep/less ... start.md)
  per 100 steps after the first compaction vs. before it.
- rewrites_after: files written again (cat > f, tee f, python open(f, 'w')...) after the first
  compaction that already existed before it, per 100 steps.
- regressions: compactions followed (within 10 steps) by a pytest run whose passed count is lower
  than the last pytest run before the compaction.
- early_submit: exit Submitted before 50% of the step limit.
- steps_to_trigger: agent step at which the counted input first reached the trigger.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

SPEC_READ = re.compile(r"\b(cat|sed|head|tail|grep|less|more|awk|nl|wc)\b[^|;&]*\bstart\.md\b")
WRITE_TARGETS = [
    re.compile(r"cat\s+<<-?\s*['\"]?\w+['\"]?\s*>\s*(\S+)"),
    re.compile(r"cat\s*>\s*(\S+)\s*<<"),
    re.compile(r"\btee\s+(?:-a\s+)?(\S+)"),
    re.compile(r"open\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"]w"),
]
SUMMARY = re.compile(r"=+ [^=\n]*?(\d+) passed[^=\n]*? in [\d.]+s")


def norm(p: str) -> str:
    return p.strip("'\"").removeprefix("/workspace/").removeprefix("./")


def run_probes(run_dir: Path) -> dict | None:
    res_p, traj_p = run_dir / "result.json", run_dir / "traj.json"
    if not res_p.exists() or not traj_p.exists():
        return None
    res = json.loads(res_p.read_text())
    msgs = json.loads(traj_p.read_text())["messages"]
    events = [json.loads(x) for x in (run_dir / "events.jsonl").read_text().splitlines()] \
        if (run_dir / "events.jsonl").exists() else []
    calls = [json.loads(x) for x in (run_dir / "calls.jsonl").read_text().splitlines()] \
        if (run_dir / "calls.jsonl").exists() else []
    comp_steps = [e["step"] for e in events if e["event"] == "compaction"]
    first_comp = comp_steps[0] if comp_steps else None

    step = 0
    cmds: list[tuple[int, str]] = []
    tests: list[tuple[int, int]] = []  # (step, passed)
    for m in msgs:
        if m.get("role") == "assistant":
            step += 1
            for a in (m.get("extra") or {}).get("actions", []):
                cmds.append((step, a.get("command", "")))
        elif m.get("role") == "tool":
            out = (m.get("extra") or {}).get("raw_output") or m.get("content") or ""
            s = list(SUMMARY.finditer(out if isinstance(out, str) else str(out)))
            if s:
                tests.append((step, int(s[-1].group(1))))
    n_steps = step

    def per100(n, steps):
        return 100.0 * n / steps if steps > 0 else None

    before_steps = (first_comp or n_steps)
    after_steps = n_steps - before_steps if first_comp else 0
    rereads_before = sum(1 for s, c in cmds if s <= before_steps and SPEC_READ.search(c))
    rereads_after = sum(1 for s, c in cmds if first_comp and s > first_comp and SPEC_READ.search(c))

    written_before: set[str] = set()
    rewrites_after = 0
    for s, c in cmds:
        targets = {norm(m.group(1)) for rx in WRITE_TARGETS for m in rx.finditer(c)}
        if first_comp and s > first_comp:
            rewrites_after += len(targets & written_before)
        else:
            written_before |= targets

    regressions = 0
    for cs in comp_steps:
        before = [p for s, p in tests if s <= cs]
        after = [p for s, p in tests if cs < s <= cs + 10]
        if before and after and after[0] < before[-1]:
            regressions += 1

    trigger = res.get("trigger_tokens", 48_000)
    steps_to_trigger = next((c["step"] for c in calls if c["kind"] == "agent"
                             and c["counted_input"] >= trigger * 0.98), None)
    if steps_to_trigger is None and comp_steps:
        steps_to_trigger = comp_steps[0]
    limit = (res.get("limits") or {}).get("step_limit", 150)
    return {
        "run_id": res["run_id"], "task": res["task"], "arm": res["arm"], "budget": res.get("budget"),
        "steps": n_steps, "compactions": len(comp_steps), "steps_to_trigger": steps_to_trigger,
        "spec_rereads_before_per100": per100(rereads_before, before_steps),
        "spec_rereads_after_per100": per100(rereads_after, after_steps),
        "rewrites_after_per100": per100(rewrites_after, after_steps),
        "regressions": regressions, "regression_rate": regressions / len(comp_steps) if comp_steps else None,
        "pytest_runs": len(tests),
        "early_submit": res.get("exit_status") == "Submitted" and n_steps < 0.5 * limit,
        "exit_status": res.get("exit_status"), "frac": res.get("frac"),
        "state_ok_rate": (st.fmean([1.0 if e.get("state_ok") else 0.0 for e in events
                                    if e["event"] == "compaction" and "state_ok" in e]) or None)
        if any("state_ok" in e for e in events) else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase_dir", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--md", type=Path)
    args = ap.parse_args()
    rows = [r for d in sorted(args.phase_dir.iterdir()) if d.is_dir() and (r := run_probes(d))]
    by_arm = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)

    def mean(arm, key):
        v = [r[key] for r in by_arm[arm] if r[key] is not None]
        return st.fmean([float(x) for x in v]) if v else None

    keys = ["steps", "compactions", "steps_to_trigger", "spec_rereads_before_per100",
            "spec_rereads_after_per100", "rewrites_after_per100", "regression_rate", "pytest_runs",
            "early_submit"]
    lines = ["# Mechanism probes", "", "| arm | runs | " + " | ".join(keys) + " |",
             "|---|---|" + "---|" * len(keys)]
    for arm in ["B1", "B2", "A", "T", "TS", "E"]:
        if arm in by_arm:
            vals = [mean(arm, k) for k in keys]
            lines.append(f"| {arm} | {len(by_arm[arm])} | " +
                         " | ".join("—" if v is None else f"{v:.2f}" for v in vals) + " |")
    md = "\n".join(lines) + "\n"
    print(md)
    if args.md:
        args.md.write_text(md)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
