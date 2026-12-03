"""Exploratory E phase (docs/PREREG_E.md): E (stub old file writes) vs a same-session A.

  python3 analysis/elide_phase.py [--phase results/e] [--md docs/results_e.md] [--json analysis/e.json]

Paired by task, 10k bootstrap resamples over tasks, seed 2680 (analysis/summarize.py). The primary
contrast E − A counts as supported only if its 95% CI is above 0.
"""
from __future__ import annotations

import argparse
import json
import re
import tarfile
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import probes
from log_mining import EDIT, READ_VERB, TOKEN, actions, targets
from probes import norm
from summarize import boot_ci, load, summarize
from ts import pct, per_task_means, pp, rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
from elide import STUB_MARK  # noqa: E402

BODY_IS_STUB = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?[^\n]*\n[^\n]*" + re.escape(STUB_MARK) + r"[^\n]*\n\s*\1\s*(?:\n|$)")


def copying(d: Path) -> dict:
    """Post hoc: commands that contain the placeholder (the agent copied it), whether the heredoc body is only
    the placeholder (the file is overwritten by one line), steps until that path is written again, steps since
    the last elision, and files in the final workspace that still contain the placeholder."""
    acts = actions(json.loads((d / "traj.json").read_text())["messages"]) if (d / "traj.json").exists() else []
    el = [e["step"] for e in jl(d / "events.jsonl") if e["event"] == "elision" and e.get("writes_stubbed")]
    hits = [(s_, c) for _, s_, c in acts if STUB_MARK in c]
    out = {"commands": len(hits), "destructive": sum(1 for _, c in hits if BODY_IS_STUB.search(c)),
           "rewritten_after": [], "since_elision": [], "final_files": None, "tmp": []}
    for s_, c in hits:
        tg = targets(c)
        out["tmp"].append(bool(tg) and all(t.startswith("/tmp/") for t in tg))  # scratch scripts, not project files
        nxt = [s2 for _, s2, c2 in acts if s2 > s_ and (targets(c2) & tg) and STUB_MARK not in c2]
        out["rewritten_after"].append(nxt[0] - s_ if nxt else None)
        prev = [s_ - e for e in el if e <= s_]
        out["since_elision"].append(min(prev) if prev else None)
    ws = d / "workspace.tar.gz"
    if ws.exists():
        files = []
        with tarfile.open(ws) as tf:
            for m in tf.getmembers():
                if m.isfile() and m.size < 2_000_000:
                    f = tf.extractfile(m)
                    if f and STUB_MARK.encode() in f.read():
                        files.append(m.name)
        out["final_files"] = files
    return out

ARMS = ["A", "E"]


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def run_metrics(d: Path) -> dict:
    res = json.loads((d / "result.json").read_text())
    ev = jl(d / "events.jsonl")
    calls = jl(d / "calls.jsonl")
    comp = [e for e in ev if e["event"] == "compaction"]
    el = [e for e in ev if e["event"] == "elision"]
    trig_steps = sorted([e["step"] for e in comp] + [e["step"] for e in el])
    first_trig = trig_steps[0] if trig_steps else None
    steps = res.get("steps") or 0
    msgs = json.loads((d / "traj.json").read_text())["messages"] if (d / "traj.json").exists() else []
    acts = actions(msgs)
    # re-reads of the agent's own files (as in log_mining.py), and of paths stubbed by an earlier elision
    written: set[str] = set()
    stubbed_at: dict[str, int] = {}
    for e in el:
        for p in e.get("paths") or []:
            stubbed_at.setdefault(norm(p), e["step"])
    rr_after = rr_post10 = rr_stubbed = 0
    imitation = 0
    for _, s, cmd in acts:
        if STUB_MARK in cmd:
            imitation += 1
        tg = targets(cmd)
        if not tg and READ_VERB.search(" " + cmd) and not EDIT.search(cmd):
            toks = {norm(t) for t in TOKEN.findall(cmd)}
            hits = toks & written
            if hits and not any(h.endswith("start.md") for h in hits):
                if first_trig is not None and s > first_trig:
                    rr_after += 1
                    if s <= first_trig + 10:
                        rr_post10 += 1
            if any(p in toks and s > st_ for p, st_ in stubbed_at.items()):
                rr_stubbed += 1
        written |= tg
    after_steps = max(steps - first_trig, 0) if first_trig is not None else 0
    comp_calls = [c for c in calls if c.get("kind") == "compaction"]
    inp = res.get("input_tokens") or 0
    return {
        "task": res["task"], "arm": res["arm"], "frac": res.get("frac") or 0.0, "steps": steps,
        "exit": res.get("exit_status"), "wall_min": (res.get("agent_seconds") or 0) / 60,
        "summaries": len(comp), "elisions": sum(1 for e in el if e.get("writes_stubbed")),
        "triggers": len(el) if res["arm"] == "E" else len(comp),
        "handled_by_elision": sum(1 for e in el if e.get("enough")),
        "writes_stubbed": sum(e.get("writes_stubbed") or 0 for e in el),
        "chars_removed": sum(e.get("chars_removed") or 0 for e in el),
        "tokens_freed": [e["counted_before"] - e["counted_after"] for e in el if e.get("writes_stubbed")],
        "first_trigger": first_trig, "first_summary": comp[0]["step"] if comp else None,
        "compaction_seconds": sum(c.get("latency_s") or 0 for c in comp_calls),
        "compaction_out_tokens": sum(c.get("server_completion_tokens") or 0 for c in comp_calls),
        "rereads_after_per100": 100 * rr_after / after_steps if after_steps else None,
        "rereads_post10": rr_post10 if first_trig is not None else None,
        "rereads_stubbed": rr_stubbed, "imitation": imitation,
        "input_tokens": inp, "cached_share": (res.get("cached_tokens") or 0) / inp if inp else None,
    }


def paired(rows: list[dict], key: str, tasks: list[str]) -> tuple[float, float, float] | None:
    by = defaultdict(list)
    for r in rows:
        if r[key] is not None:
            by[(r["task"], r["arm"])].append(float(r[key]))
    d = [st.fmean(by[(t, "E")]) - st.fmean(by[(t, "A")]) for t in tasks if by[(t, "E")] and by[(t, "A")]]
    return boot_ci(d) if d else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.fmean(xs) if xs else None


def f(v, fmt):
    return "—" if v is None else fmt.format(v)


def analyse(phase: Path, main: Path, ts_phase: Path) -> tuple[dict, str]:
    rows = [r for r in load(phase) if r["arm"] in ARMS]
    if not rows:
        return {}, f"_No runs in `{rel(phase)}` yet._\n"
    s = summarize(rows)
    arms = [a for a in ARMS if a in s["arms"]]
    out: dict = {"phase": rel(phase), "n_runs": len(rows), "tasks": s["tasks"], "arms": arms}
    L = ["# Exploratory E phase: stub old file writes (`docs/PREREG_E.md`)", "",
         f"Source: `{rel(phase)}/*/` ({len(rows)} runs, {len(s['tasks'])} tasks; generated by "
         "`analysis/elide_phase.py`). **Exploratory**: decided after the pre-registered study; reported separately.", ""]

    ex = Counter((r["arm"], r.get("exit_status")) for r in rows)
    L += ["## Arms", "",
          "| arm | runs | mean tests passed | full-pass runs | submitted | step cap | time cap | wall min |",
          "|---|---|---|---|---|---|---|---|"]
    out["overall"] = {}
    for a in arms:
        o = s["overall"][a]
        out["overall"][a] = {"mean_frac": o["mean_frac"], "runs": o["runs"], "full_pass_runs": o["full_pass_runs"],
                             "submitted": ex[(a, "Submitted")], "step_cap": ex[(a, "LimitsExceeded")],
                             "time_cap": ex[(a, "TimeExceeded")], "wall_min": o["mean_wall_min"]}
        r = out["overall"][a]
        L.append(f"| {a} | {r['runs']} | {pct(r['mean_frac'])} | {r['full_pass_runs']} | {r['submitted']} | "
                 f"{r['step_cap']} | {r['time_cap']} | {r['wall_min']:.1f} |")

    L += ["", "## Primary contrast (percentage points, 95% bootstrap CI over tasks, wins/losses/ties by task)", ""]
    v = s["pairs"].get("E-A")
    if v and v["tasks"]:
        lo, hi = v["ci95"]
        verdict = ("supported (CI above 0)" if lo > 0 else "opposite direction (CI below 0)" if hi < 0
                   else "inconclusive (CI spans 0)")
        out["E-A"] = {**v, "verdict": verdict}
        L.append(f"- **E − A**: {pp(v['mean'])} pp [{pp(lo)}, {pp(hi)}], {v['wins']}/{v['losses']}/{v['ties']} → {verdict}")

    # consistency of this session's A
    L += ["", "## Consistency: this session's A against earlier sessions (paired by task)", "",
          "| session | this session's A | that session's A | this − that (pp, 95% CI) |", "|---|---|---|---|"]
    out["consistency"] = {}
    tt = per_task_means(rows)
    for name, p in (("main (Dec 2)", main), ("TS (Dec 2–3)", ts_phase)):
        other = [r for r in load(p) if r["arm"] == "A"] if p.exists() else []
        if not other:
            continue
        mt = per_task_means(other)
        common = [t for t in s["tasks"] if (t, "A") in mt and (t, "A") in tt]
        d = [tt[(t, "A")] - mt[(t, "A")] for t in common]
        mu, lo, hi = boot_ci(d)
        a1, a2 = st.fmean(tt[(t, "A")] for t in common), st.fmean(mt[(t, "A")] for t in common)
        out["consistency"][name] = {"this": a1, "that": a2, "diff": mu, "ci95": [lo, hi]}
        L.append(f"| {name} | {pct(a1)} | {pct(a2)} | {pp(mu)} [{pp(lo)}, {pp(hi)}] |")

    # mechanism
    dirs = [d for d in sorted(phase.iterdir()) if d.is_dir() and (d / "result.json").exists()]
    M = [run_metrics(d) for d in dirs]
    M = [m for m in M if m["arm"] in arms]
    out["runs"] = M
    tasks = s["tasks"]
    L += ["", "## Mechanism (per run; E − A paired by task, 95% CI)", "",
          "| measure | A | E | E − A [95% CI] | predicted |", "|---|---|---|---|---|"]
    out["mechanism"] = {}

    def row(label, key, fmt, pred, scale=1.0):
        a = mean([m[key] for m in M if m["arm"] == "A"])
        e = mean([m[key] for m in M if m["arm"] == "E"])
        pc = paired(M, key, tasks)
        out["mechanism"][key] = {"A": a, "E": e, "paired": pc}
        ci = "—" if pc is None else f"{pc[0] * scale:+.2f} [{pc[1] * scale:+.2f}, {pc[2] * scale:+.2f}]"
        L.append(f"| {label} | {f(a, fmt)} | {f(e, fmt)} | {ci} | {pred} |")

    row("summary (compaction) calls per run", "summaries", "{:.2f}", "E < A")
    row("seconds in compaction calls per run", "compaction_seconds", "{:.0f}", "E < A")
    row("compaction output tokens per run", "compaction_out_tokens", "{:,.0f}", "—")
    row("re-reads of own files per 100 steps after the first trigger", "rereads_after_per100", "{:.1f}", "—")
    row("re-reads of own files in the 10 steps after the first trigger", "rereads_post10", "{:.2f}", "—")
    row("agent input tokens per run", "input_tokens", "{:,.0f}", "—")
    row("cached share of agent input", "cached_share", "{:.1%}", "—")
    row("steps", "steps", "{:.1f}", "—")
    row("wall minutes", "wall_min", "{:.1f}", "—")

    for a in arms:
        mm = [m for m in M if m["arm"] == a]
        fs = [m["first_summary"] for m in mm if m["first_summary"] is not None]
        ft = [m["first_trigger"] for m in mm if m["first_trigger"] is not None]
        out["mechanism"][f"first_summary_{a}"] = {"median": st.median(fs) if fs else None,
                                                  "never": sum(1 for m in mm if m["first_summary"] is None),
                                                  "runs": len(mm), "first_trigger_median": st.median(ft) if ft else None}
    fa, fe = out["mechanism"].get("first_summary_A", {}), out["mechanism"].get("first_summary_E", {})
    L += ["", f"- **Steps before the first summary** (predicted E > A): A median {f(fa.get('median'), '{:.0f}')} "
          f"({fa.get('never', 0)} of {fa.get('runs', 0)} runs never summarized); E median "
          f"{f(fe.get('median'), '{:.0f}')} ({fe.get('never', 0)} of {fe.get('runs', 0)} never). First trigger: "
          f"A {f(fa.get('first_trigger_median'), '{:.0f}')}, E {f(fe.get('first_trigger_median'), '{:.0f}')} (median step)."]
    ee = [m for m in M if m["arm"] == "E"]
    if ee:
        trig = sum(m["triggers"] for m in ee)
        hand = sum(m["handled_by_elision"] for m in ee)
        freed = [x for m in ee for x in m["tokens_freed"]]
        out["elision"] = {"elisions_per_run": mean([m["elisions"] for m in ee]), "triggers": trig,
                          "handled_by_elision": hand, "writes_stubbed_per_run": mean([m["writes_stubbed"] for m in ee]),
                          "tokens_freed_median": st.median(freed) if freed else None,
                          "rereads_stubbed_per_run": mean([m["rereads_stubbed"] for m in ee]),
                          "imitation_runs": sum(1 for m in ee if m["imitation"]),
                          "imitation_commands": sum(m["imitation"] for m in ee)}
        o = out["elision"]
        L += [f"- **Elision (E only):** {o['elisions_per_run']:.2f} elisions per run; {hand} of {trig} triggers "
              f"({pct(hand / trig if trig else None)}) handled by elision alone, the rest went on to a summary; "
              f"{o['writes_stubbed_per_run']:.1f} writes stubbed per run; median tokens freed per elision "
              f"{f(o['tokens_freed_median'], '{:,.0f}')}; reads of an already-stubbed path {o['rereads_stubbed_per_run']:.2f} per run.",
              f"- **Placeholder copied into a new command** (predicted ≈ 0): {o['imitation_commands']} commands in "
              f"{o['imitation_runs']} runs."]

    # post hoc: placeholder copying
    edirs = [d for d in dirs if json.loads((d / "result.json").read_text())["arm"] == "E"]
    if edirs:
        cp = {d.name: copying(d) for d in edirs}
        frac = {d.name: json.loads((d / "result.json").read_text()).get("frac") or 0.0 for d in edirs}
        task = {d.name: json.loads((d / "result.json").read_text())["task"] for d in edirs}
        amean = {t: st.fmean(m["frac"] for m in M if m["arm"] == "A" and m["task"] == t) for t in tasks
                 if any(m["arm"] == "A" and m["task"] == t for m in M)}
        withc = [n for n in cp if cp[n]["commands"]]
        without = [n for n in cp if not cp[n]["commands"]]
        n_cmd = sum(c["commands"] for c in cp.values())
        n_destr = sum(c["destructive"] for c in cp.values())
        rew = [x for c in cp.values() for x in c["rewritten_after"]]
        since = [x for c in cp.values() for x in c["since_elision"] if x is not None]
        final = {n: c["final_files"] for n, c in cp.items() if c["final_files"]}
        proj = [(r, t) for c in cp.values() for r, t in zip(c["rewritten_after"], c["tmp"]) if not t]
        n_tmp = sum(t for c in cp.values() for t in c["tmp"])
        proj_runs = [n for n in cp if any(not t for t in cp[n]["tmp"])]
        tmp_runs = [n for n in cp if any(cp[n]["tmp"])]
        checked = sum(1 for c in cp.values() if c["final_files"] is not None)
        out["copying"] = {"runs": len(withc), "commands": n_cmd, "destructive": n_destr,
                          "rewritten_after": rew, "since_elision": since, "final_files": final,
                          "workspaces_checked": checked, "project_commands": len(proj), "project_runs": len(proj_runs),
                          "tmp_commands": n_tmp, "tmp_runs": len(tmp_runs),
                          "project_never_rewritten": sum(1 for r, _ in proj if r is None)}
        L += ["", "## Post hoc (not pre-registered): the agent copied the placeholder", "",
              f"- {n_cmd} commands in {len(withc)} of {len(edirs)} E runs contain the placeholder text; in {n_destr} of them the "
              "heredoc body is only the placeholder line, so the command overwrote a file with that one line.",
              f"- {len(proj)} of them, in {len(proj_runs)} runs, wrote it into project files; {n_tmp}, in {len(tmp_runs)} run(s), "
              "into scratch scripts under /tmp. Of the project-file writes, "
              f"{sum(1 for r, _ in proj if r is None)} were never followed by another write to that path.",
              f"- The overwritten path was written again {sum(1 for x in rew if x is not None)} times "
              f"(after {f(st.median([x for x in rew if x is not None]) if any(x is not None for x in rew) else None, '{:.0f}')} "
              f"steps, median) and never in {sum(1 for x in rew if x is None)} cases. Copying came "
              f"{f(st.median(since) if since else None, '{:.0f}')} steps after the last elision (median).",
              f"- Final workspaces still containing the placeholder ({checked} of {len(edirs)} workspaces checked): "
              + ("; ".join(f"`{n}`: {', '.join(v)}" for n, v in final.items()) or "none") + "."]
        for label, names in (("E runs that copied it", withc), ("E runs that did not", without)):
            if not names:
                continue
            by = defaultdict(list)
            for n in names:
                by[task[n]].append(frac[n])
            dd = [st.fmean(v) - amean[t] for t, v in by.items() if t in amean]
            mu, lo, hi = boot_ci(dd)
            out["copying"][label] = {"runs": len(names), "mean": st.fmean(frac[n] for n in names),
                                     "A_same_tasks": st.fmean(amean[task[n]] for n in names),
                                     "paired": [mu, lo, hi], "tasks": len(dd)}
            L.append(f"- {label}: {len(names)} runs, {pct(st.fmean(frac[n] for n in names))} vs A on the same tasks "
                     f"{pct(st.fmean(amean[task[n]] for n in names))}; paired by task ({len(dd)} tasks) {pp(mu)} pp "
                     f"[{pp(lo)}, {pp(hi)}].")
        L.append("- This split is chosen after seeing the data and is correlational: runs that were already going badly "
                 "may be more likely to copy. It locates the deficit; it does not show the copying caused it.")

    # probes, per task
    keys = ["spec_rereads_after_per100", "rewrites_after_per100", "regression_rate", "pytest_runs", "early_submit"]
    prs = defaultdict(list)
    for d in dirs:
        a = json.loads((d / "result.json").read_text())["arm"]
        p = probes.run_probes(d) if a in arms else None
        if p:
            prs[a].append(p)
    L += ["", "## Probes (`analysis/probes.py`, mean per run)", "", "| arm | " + " | ".join(keys) + " |",
          "|---|" + "---|" * len(keys)]
    out["probes"] = {}
    for a in arms:
        vals = {k: mean([float(p[k]) if p[k] is not None else None for p in prs[a]]) for k in keys}
        out["probes"][a] = vals
        L.append(f"| {a} | " + " | ".join(f(vals[k], "{:.2f}") for k in keys) + " |")
    L += ["", "## Per task (mean tests passed over 3 runs)", "", "| task | tier | " + " | ".join(arms) + " |",
          "|---|---|" + "---|" * len(arms)]
    for t in tasks:
        pt = s["per_task"][t]
        L.append(f"| {t} | {pt['tier']} | " + " | ".join(pct(pt[a]["frac"]) if a in pt else "—" for a in arms) + " |")
    infra = sum(1 for r in rows if str(r.get("exit_status", "")).startswith("error"))
    rr = phase / "reruns.log"
    L += ["", f"Infrastructure: {infra} runs with an agent error exit; reruns logged: "
          f"{len(rr.read_text().splitlines()) if rr.exists() else 0} (`{rel(phase)}/reruns.log`)."]
    return out, "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=Path, default=ROOT / "results" / "e")
    ap.add_argument("--main", type=Path, default=ROOT / "results" / "main")
    ap.add_argument("--ts", type=Path, default=ROOT / "results" / "ts")
    ap.add_argument("--md", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    out, md = analyse(args.phase, args.main, args.ts)
    print(md)
    if args.md:
        args.md.write_text(md)
    if args.json:
        args.json.write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
