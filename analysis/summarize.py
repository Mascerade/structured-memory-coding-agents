"""Summarize a phase's results: per-task table, paired differences with bootstrap CIs, pressure split.

  python3 analysis/summarize.py results/main [--md docs/results_main.md] [--json analysis/main.json]

Primary metric (pre-registered): the official test-pass fraction (passed / declared, capped at 1),
averaged over reps within (task, arm), then over tasks. Arms are compared as paired per-task
differences; the 95% CI is a percentile bootstrap over tasks (10,000 resamples, seed 2680).

Context-pressure split (pre-registered at the freeze, after calibration showed every B1 run reaching
the trigger): a task's pressure is how fast its context fills, measured as B1's mean step at which the
trigger was reached (a B1 run that never reaches it counts as step_limit + 1). Fewer steps = higher
pressure. Tasks are sorted by that and split in half (the faster-filling half is "high"). Uses only
the baseline arm, so it is not affected by the treatment.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

ARMS = ["B1", "B2", "A", "T", "TS", "E"]  # TS, E: exploratory arms (docs/PREREG_TS.md, docs/PREREG_E.md)
PAIRS = [("T", "B1"), ("T", "B2"), ("T", "A"), ("A", "B1"), ("B2", "B1"),
         ("TS", "A"), ("TS", "T"), ("TS", "B1"), ("E", "A")]  # pairs with an absent arm are skipped
N_BOOT, SEED = 10_000, 2680


def load(phase_dir: Path) -> list[dict]:
    rows = []
    for p in sorted(phase_dir.glob("*/result.json")):
        rows.append(json.loads(p.read_text()))
    return rows


def boot_ci(diffs: list[float]) -> tuple[float, float, float]:
    if not diffs:
        return (float("nan"),) * 3
    rng = random.Random(SEED)
    n = len(diffs)
    means = sorted(st.fmean(rng.choice(diffs) for _ in range(n)) for _ in range(N_BOOT))
    return st.fmean(diffs), means[int(0.025 * N_BOOT)], means[int(0.975 * N_BOOT) - 1]


def summarize(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[(r["task"], r["arm"])].append(r)
    tasks = sorted({r["task"] for r in rows})
    arms = [a for a in ARMS if any(r["arm"] == a for r in rows)]
    tier = {r["task"]: r.get("tier", "") for r in rows}

    def m(task, arm, key, f=st.fmean):
        v = [float(x.get(key) or 0) for x in by.get((task, arm), [])]
        return f(v) if v else None

    per_task = {}
    for t in tasks:
        per_task[t] = {"tier": tier[t]}
        for a in arms:
            runs = by.get((t, a), [])
            if not runs:
                continue
            per_task[t][a] = {
                "n": len(runs),
                "frac": m(t, a, "frac"),
                "frac_sd": st.pstdev([float(x.get("frac") or 0) for x in runs]) if len(runs) > 1 else 0.0,
                "full_pass": m(t, a, "full_pass"),
                "install_ok": st.fmean([1.0 if x.get("install_ok") else 0.0 for x in runs
                                        if x.get("install_ok") is not None] or [0.0]),
                "steps": m(t, a, "steps"), "compactions": m(t, a, "n_compactions"),
                "reached_trigger": m(t, a, "reached_trigger"),
                "max_counted_input": m(t, a, "max_counted_input"),
                "max_full_history_est": m(t, a, "max_full_history_est"),
                "input_tokens": m(t, a, "input_tokens"), "output_tokens": m(t, a, "output_tokens"),
                "wall_min": (m(t, a, "wall_seconds") or 0) / 60,
                "exit": sorted({str(x.get("exit_status")) for x in runs}),
            }

    overall = {}
    for a in arms:
        vals = [per_task[t][a]["frac"] for t in tasks if a in per_task[t]]
        overall[a] = {
            "tasks": len(vals), "mean_frac": st.fmean(vals) if vals else None,
            "full_pass_runs": sum(1 for r in rows if r["arm"] == a and r.get("full_pass")),
            "runs": sum(1 for r in rows if r["arm"] == a),
            "mean_input_tokens": st.fmean([r.get("input_tokens") or 0 for r in rows if r["arm"] == a] or [0]),
            "mean_output_tokens": st.fmean([r.get("output_tokens") or 0 for r in rows if r["arm"] == a] or [0]),
            "mean_wall_min": st.fmean([(r.get("wall_seconds") or 0) / 60 for r in rows if r["arm"] == a] or [0]),
            "trigger_rate": st.fmean([1.0 if r.get("reached_trigger") else 0.0 for r in rows if r["arm"] == a] or [0]),
        }

    pairs = {}
    for x, y in PAIRS:
        common = [t for t in tasks if x in per_task[t] and y in per_task[t]]
        diffs = [per_task[t][x]["frac"] - per_task[t][y]["frac"] for t in common]
        mean, lo, hi = boot_ci(diffs)
        pairs[f"{x}-{y}"] = {"tasks": len(common), "mean": mean, "ci95": [lo, hi],
                             "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs),
                             "ties": sum(d == 0 for d in diffs)}

    pressure = {}
    if "B1" in arms:
        def steps_to_trigger(r):
            limit = (r.get("limits") or {}).get("step_limit", 150)
            return (r.get("steps") or 0) if r.get("exit_status") == "ContextExhausted" else limit + 1
        p = {t: st.fmean([steps_to_trigger(r) for r in by[(t, "B1")]]) for t in tasks if (t, "B1") in by}
        if p:
            order = sorted(p, key=lambda t: (p[t], t))
            high, low = order[: len(order) // 2], order[len(order) // 2:]
            med = st.median(p.values())
            for x, y in [("T", "B1"), ("T", "A"), ("T", "B2")]:
                for name, group in (("high", high), ("low", low)):
                    d = [per_task[t][x]["frac"] - per_task[t][y]["frac"] for t in group
                         if x in per_task[t] and y in per_task[t]]
                    mean, lo, hi = boot_ci(d)
                    pressure[f"{x}-{y}:{name}"] = {"tasks": group, "mean": mean, "ci95": [lo, hi]}
            pressure["median_b1_steps_to_trigger"] = med
            pressure["b1_steps_to_trigger"] = p
    return {"tasks": tasks, "arms": arms, "per_task": per_task, "overall": overall,
            "pairs": pairs, "pressure": pressure, "n_runs": len(rows)}


def fmt_pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}"


def to_md(s: dict, title: str) -> str:
    arms = s["arms"]
    out = [f"# {title}", "", f"{s['n_runs']} runs, {len(s['tasks'])} tasks, arms {', '.join(arms)}.", "",
           "## Mean test-pass % per task (mean over reps; ± = SD over reps)", "",
           "| task | tier | " + " | ".join(arms) + " | B1 max ctx | trigger hit (B1) |",
           "|---|---|" + "---|" * len(arms) + "---|---|"]
    for t in s["tasks"]:
        pt = s["per_task"][t]
        cells = []
        for a in arms:
            if a in pt:
                cells.append(f"{fmt_pct(pt[a]['frac'])} ± {fmt_pct(pt[a]['frac_sd'])}")
            else:
                cells.append("—")
        b1 = pt.get("B1", {})
        out.append(f"| {t} | {pt['tier']} | " + " | ".join(cells) +
                   f" | {b1.get('max_counted_input') or 0:,.0f} | {fmt_pct(b1.get('reached_trigger'))} |")
    out += ["", "## Overall", "", "| arm | mean pass % | full-pass runs | trigger rate | input tok/run | output tok/run | wall min/run |",
            "|---|---|---|---|---|---|---|"]
    for a in arms:
        o = s["overall"][a]
        out.append(f"| {a} | {fmt_pct(o['mean_frac'])} | {o['full_pass_runs']}/{o['runs']} | "
                   f"{fmt_pct(o['trigger_rate'])} | {o['mean_input_tokens']:,.0f} | "
                   f"{o['mean_output_tokens']:,.0f} | {o['mean_wall_min']:.1f} |")
    out += ["", "## Paired differences (percentage points; 95% bootstrap CI over tasks)", "",
            "| comparison | tasks | mean | 95% CI | wins/losses/ties |", "|---|---|---|---|---|"]
    for k, v in s["pairs"].items():
        if v["tasks"]:
            out.append(f"| {k} | {v['tasks']} | {100 * v['mean']:+.1f} | [{100 * v['ci95'][0]:+.1f}, "
                       f"{100 * v['ci95'][1]:+.1f}] | {v['wins']}/{v['losses']}/{v['ties']} |")
    if s["pressure"]:
        out += ["", f"## Context-pressure split (B1 steps to trigger; median "
                    f"{s['pressure']['median_b1_steps_to_trigger']:.1f}; high = faster-filling half)", "",
                "| comparison | group | tasks | mean | 95% CI |", "|---|---|---|---|---|"]
        for k, v in s["pressure"].items():
            if k in ("median_b1_steps_to_trigger", "b1_steps_to_trigger"):
                continue
            comp, grp = k.split(":")
            out.append(f"| {comp} | {grp} | {len(v['tasks'])} | {100 * v['mean']:+.1f} | "
                       f"[{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}] |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase_dir", type=Path)
    ap.add_argument("--md", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    s = summarize(load(args.phase_dir))
    md = to_md(s, f"Results: {args.phase_dir.name}")
    if args.md:
        args.md.write_text(md)
    if args.json:
        args.json.write_text(json.dumps(s, indent=1))
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
