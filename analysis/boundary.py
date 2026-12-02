"""H4 (pre-registered): on the 6 boundary tasks, is T−B1 smaller at 128k than at 64k?

  python3 analysis/boundary.py [--md docs/results_boundary.md] [--json analysis/boundary.json]

Per task: mean over 3 runs of B1 and T at each budget; T−B1 at each budget; the change
(T−B1 at 128k) − (T−B1 at 64k). 95% percentile bootstrap over the 6 tasks (seed 2680).
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from summarize import boot_ci, load

ROOT = Path(__file__).resolve().parents[1]


def means(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[(r["task"], r["arm"])].append(r)
    return {k: {"frac": st.fmean(float(x.get("frac") or 0) for x in v),
                "steps": st.fmean(float(x.get("steps") or 0) for x in v),
                "comp": st.fmean(float(x.get("n_compactions") or 0) for x in v),
                "trigger": st.fmean(1.0 if x.get("reached_trigger") else 0.0 for x in v),
                "wall": st.fmean(float(x.get("wall_seconds") or 0) / 60 for x in v),
                "in_tok": st.fmean(float(x.get("input_tokens") or 0) for x in v),
                "n": len(v)} for k, v in by.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    tasks = json.loads((ROOT / "tasks.json").read_text())["boundary"]
    m64 = means([r for r in load(ROOT / "results" / "main") if r["task"] in tasks and r["arm"] in ("B1", "T")])
    m128 = means(load(ROOT / "results" / "boundary"))
    rows, d64, d128, dd = [], [], [], []
    for t in tasks:
        a, b = m64[(t, "T")]["frac"] - m64[(t, "B1")]["frac"], m128[(t, "T")]["frac"] - m128[(t, "B1")]["frac"]
        d64.append(a); d128.append(b); dd.append(b - a)
        rows.append((t, m64[(t, "B1")], m64[(t, "T")], m128[(t, "B1")], m128[(t, "T")], a, b))
    out = {"tasks": tasks}
    for name, d in (("T-B1@64k", d64), ("T-B1@128k", d128), ("change", dd)):
        mu, lo, hi = boot_ci(d)
        out[name] = {"mean": mu, "ci95": [lo, hi]}
    agg = {}
    for label, m in (("64k", m64), ("128k", m128)):
        for arm in ("B1", "T"):
            vals = [m[(t, arm)] for t in tasks]
            agg[f"{arm}@{label}"] = {k: st.fmean(v[k] for v in vals) for k in ("frac", "steps", "comp", "trigger", "wall", "in_tok")}
    out["aggregate"] = agg

    L = ["# Boundary condition: 64k vs 128k budget (B1 vs T, 6 tasks)", "",
         "Source: `results/main` (64k, same tasks) and `results/boundary` (128k), 3 runs per task and arm.", "",
         "| | B1 @64k | T @64k | B1 @128k | T @128k |", "|---|---|---|---|---|"]
    for k, lab, fmt in (("frac", "mean tests passed", lambda x: f"{100 * x:.1f}%"),
                        ("steps", "steps per run", lambda x: f"{x:.0f}"),
                        ("trigger", "runs reaching the trigger", lambda x: f"{100 * x:.0f}%"),
                        ("comp", "compactions per run", lambda x: f"{x:.1f}"),
                        ("in_tok", "input tokens per run", lambda x: f"{x / 1e6:.2f} M"),
                        ("wall", "wall minutes per run", lambda x: f"{x:.1f}")):
        L.append(f"| {lab} | " + " | ".join(fmt(agg[c][k]) for c in ("B1@64k", "T@64k", "B1@128k", "T@128k")) + " |")
    L += ["", "| task | B1 @64k | T @64k | B1 @128k | T @128k | T−B1 @64k | T−B1 @128k |", "|---|---|---|---|---|---|---|"]
    for t, b64, t64, b128, t128, a, b in rows:
        L.append(f"| {t} | {100 * b64['frac']:.1f} | {100 * t64['frac']:.1f} | {100 * b128['frac']:.1f} | "
                 f"{100 * t128['frac']:.1f} | {100 * a:+.1f} | {100 * b:+.1f} |")
    L += [""] + [f"- **{k}**: {100 * v['mean']:+.1f} pp [{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}]"
                 for k, v in out.items() if k in ("T-B1@64k", "T-B1@128k", "change")]
    L.append("- H4 predicted the change to be negative (the gap shrinks when the budget doubles).")
    md = "\n".join(L) + "\n"
    print(md)
    if args.md:
        args.md.write_text(md)
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
