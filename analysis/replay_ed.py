"""Replay of logged main-phase histories (A, T, B2) under arm ED, the go/no-go gate before building it.

  python3 analysis/replay_ed.py [--md docs/replay_ed.md]
  (needs analysis/msg_tokens.json.gz from analysis/context_composition.py, and the main-phase traj.json files)

ED (graph report, `reports/Graph context management for repo generation.md`) acts only where E's stubbing is not
enough. At a trigger, as in `analysis/replay_e.py`: stub write bodies older than the ~12k-token tail; if the request
is then <= 0.75 x trigger, continue (E). Otherwise ED, on the old steps (before the tail):
  - keep up to K = 5 ancestor steps of the tail verbatim,
  - replace every other old tool output with "[output omitted: N lines]" (~10 tokens),
  - cut every other old step's reasoning + text to 300 characters (~80 tokens),
and continue if the request is now <= 0.75 x trigger; only otherwise summarize as A (tail kept, ~700-token summary).
Changes persist, like E's stubs.

Ancestors ("dep"): each old step (command + output) is scored against the tail steps as
3 x shared file paths + shared code identifiers (snake_case, CamelCase, or called names) + 0.5 x recency (0..1),
the rule-built step graph of ContextWeaver/ContextRender as adapted in the report; the top K with any shared path or
identifier are kept. Bounds: "none" keeps no ancestor (most freed), "largest" keeps the K largest old outputs (least).

Gate, fixed in the plan before this script was run: build and run ED only if its replayed summary calls per run
are at most half of E's (E replays at 2.18 per run at 0.75; E ran live at 2.02).

Like replay_e.py this is an upper bound on what is freed: a live agent re-runs commands whose output it lost.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from context_composition import CACHE, overhead_fit, msg_total  # noqa: E402
from log_mining import TOKEN  # noqa: E402
from probes import norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STUB, ART, TRIG, TAIL, LOW = 40, 700, 48_000, 12_000, 0.75
OMIT, CUT, K = 10, 80, 5
IDENT = re.compile(r"\b(?:[A-Za-z]\w*_\w+|[A-Z][a-z0-9]+[A-Z]\w*|[A-Za-z_]\w{2,}(?=\())")


def step_text(m: dict) -> str:
    if m.get("role") == "assistant":
        return "\n".join(a.get("command", "") for a in (m.get("extra") or {}).get("actions", []))
    return str(m.get("content") or "")


def feats(text: str) -> tuple[set[str], set[str]]:
    return {norm(t) for t in TOKEN.findall(text)}, set(IDENT.findall(text))


def sim(run: dict, traj: list[dict], mode: str, sel: str, oh: float) -> dict:
    fixed = run["calls"][0]["counted_input"]
    idx = [j for j, m in enumerate(run["msgs"]) if j >= 2 and m["r"] in ("assistant", "tool")]
    hist = [run["msgs"][j] for j in idx]
    steps = sum(1 for m in hist if m["r"] == "assistant")
    fcache: dict[int, tuple[set, set]] = {}

    def F(i):  # paths, identifiers of hist step i (assistant i plus its tool output i+1)
        if i not in fcache:
            t = step_text(traj[idx[i]])
            if i + 1 < len(hist) and hist[i + 1]["r"] == "tool":
                t += "\n" + step_text(traj[idx[i + 1]])
            fcache[i] = feats(t)
        return fcache[i]

    ts, art = 0, 0
    elided, omitted, cut = set(), set(), set()
    n_el = n_ed = n_sum = 0
    first_sum = None
    sizes, comp = [], []

    def tok(i):
        m = hist[i]
        if m["r"] == "assistant":
            t = msg_total(m) + oh
            if i in elided and m["write"]:
                t += STUB - m["write"]
            if i in cut:
                t += min(m["reason"] + m["text"], CUT) - m["reason"] - m["text"]
            return t
        if i in omitted:
            return OMIT + oh
        return msg_total(m) + oh

    for k in range(1, steps + 1):
        end = 2 * (k - 1)
        size = lambda: fixed + art + sum(tok(i) for i in range(ts, end))  # noqa: E731
        s = size()
        if s >= TRIG:
            b, tot = end, 0
            for i in range(end - 1, ts - 1, -1):
                tot += tok(i)
                if tot > TAIL:
                    break
                if hist[i]["r"] == "assistant":
                    b = i
            if mode in ("E", "ED"):
                new = {i for i in range(ts, b) if hist[i]["r"] == "assistant" and hist[i]["write"]} - elided
                elided |= new
                s = size()
                if new and s <= LOW * TRIG:
                    n_el += 1
                    sizes.append(s)
                    continue
                if mode == "E":  # composition of a view E could not get under the threshold
                    old = range(ts, b)
                    comp.append({"fixed": fixed, "summary": art,
                                 "tail": sum(tok(i) for i in range(b, end)),
                                 "old_outputs": sum(tok(i) - oh for i in old if hist[i]["r"] == "tool"),
                                 "old_reasoning": sum(hist[i]["reason"] for i in old if hist[i]["r"] == "assistant"),
                                 "old_text": sum(hist[i]["text"] for i in old if hist[i]["r"] == "assistant"),
                                 "old_commands": sum(hist[i]["cmd"] for i in old if hist[i]["r"] == "assistant"),
                                 "old_writes_left": sum(tok(i) - oh - hist[i]["reason"] - hist[i]["text"] - hist[i]["cmd"]
                                                        for i in old if hist[i]["r"] == "assistant"),
                                 "template": oh * len(old), "total": s})
            if mode == "ED":
                olds = [i for i in range(ts, b) if hist[i]["r"] == "assistant"]
                tails = [i for i in range(b, end) if hist[i]["r"] == "assistant"]
                if sel == "dep":
                    scored = []
                    for i in olds:
                        p, d = F(i)
                        dep = max((3 * len(p & F(t)[0]) + len(d & F(t)[1]) for t in tails), default=0)
                        if dep > 0:
                            scored.append((dep + 0.5 * (i - ts) / max(b - ts, 1), i))
                    keep = {i for _, i in sorted(scored, reverse=True)[:K]}
                elif sel == "largest":
                    keep = set(sorted(olds, key=lambda i: -(hist[i + 1]["obs"] if i + 1 < b and hist[i + 1]["r"] == "tool" else 0))[:K])
                else:
                    keep = set()
                changed = False
                for i in olds:
                    if i in keep:
                        continue
                    if i + 1 < b and hist[i + 1]["r"] == "tool" and i + 1 not in omitted:
                        omitted.add(i + 1)
                        changed = True
                    if i not in cut and hist[i]["reason"] + hist[i]["text"] > CUT:
                        cut.add(i)
                        changed = True
                s = size()
                if (new or changed) and s <= LOW * TRIG:
                    n_ed += 1
                    sizes.append(s)
                    continue
            n_sum += 1
            first_sum = first_sum or k
            ts, art = b, ART
            s = size()
        sizes.append(s)
    return {"n_el": n_el, "n_ed": n_ed, "n_sum": n_sum, "first_sum": first_sum, "steps": steps,
            "mean_size": st.fmean(sizes) if sizes else 0, "comp": comp}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", type=Path)
    args = ap.parse_args()
    data = json.load(gzip.open(CACHE, "rt"))
    oh = overhead_fit(data)["per_message"]
    keys = [k for k, r in data["runs"].items() if r["phase"] == "main" and r["arm"] in ("A", "T", "B2") and r["calls"]]
    trajs = {k: json.loads((ROOT / "results" / k / "traj.json").read_text())["messages"] for k in keys}
    out, rows = {}, []
    for label, mode, sel in [("A as run (summary at every trigger)", "A", ""), ("E (stub writes; summary if > 36k)", "E", ""),
                             ("ED, dependency-selected ancestors (K = 5)", "ED", "dep"),
                             ("ED bound: no ancestors kept (most freed)", "ED", "none"),
                             ("ED bound: 5 largest outputs kept (least freed)", "ED", "largest")]:
        rs = [sim(data["runs"][k], trajs[k], mode, sel, oh) for k in keys]
        fs = [x["first_sum"] for x in rs if x["first_sum"]]
        trig = sum(x["n_el"] + x["n_ed"] + x["n_sum"] for x in rs)
        out[label] = {"summaries": st.fmean(x["n_sum"] for x in rs), "elision_only": st.fmean(x["n_el"] for x in rs),
                      "ed_only": st.fmean(x["n_ed"] for x in rs), "triggers": trig / len(rs),
                      "first_summary_median": st.median(fs) if fs else None, "never": sum(1 for x in rs if not x["first_sum"]),
                      "mean_request": st.fmean(x["mean_size"] for x in rs)}
        if mode == "E":
            comp = [c for x in rs for c in x["comp"]]
        rows.append(label)
    e_sum, ed_sum = out[rows[1]]["summaries"], out[rows[2]]["summaries"]
    go = ed_sum <= 0.5 * e_sum
    L = ["# ED replay: does dependency-selected dropping avoid E's summary fallbacks? (offline, no GPU)", "",
         f"`analysis/replay_ed.py` over the {len(keys)} logged main-phase A/T/B2 histories (as `analysis/replay_e.py`, which "
         "set E's threshold; E replayed at 2.18 summaries per run and ran live at 2.02). Trigger 48k, tail 12k, "
         "threshold 0.75 × trigger. Exact token counts per message from `analysis/msg_tokens.json.gz`. An upper bound on "
         "what is freed: a live agent re-runs commands whose output it lost.", "",
         "| policy | summaries per run | triggers handled by stubbing alone | by ED's drop | triggers per run | first summary, median step (runs with none) | mean request |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        o = out[r]
        L.append(f"| {r} | {o['summaries']:.2f} | {o['elision_only']:.2f} | {o['ed_only']:.2f} | {o['triggers']:.2f} | "
                 f"{o['first_summary_median']} ({o['never']}/{len(keys)}) | {o['mean_request']:,.0f} |")
    keys_c = ["fixed", "summary", "tail", "old_writes_left", "old_commands", "old_outputs", "old_reasoning", "old_text", "template"]
    lab = {"fixed": "system + spec + tool schema", "summary": "earlier summary", "tail": "newest turns (tail)",
           "old_writes_left": "old writes left after stubbing (short bodies, stubs)", "old_commands": "old other commands",
           "old_outputs": "old tool outputs", "old_reasoning": "old reasoning", "old_text": "old assistant text",
           "template": "chat template"}
    L += ["", f"## What fills a view that stubbing could not get under 36k ({len(comp)} such triggers in the E replay)", "",
          "| part | mean tokens | share |", "|---|---|---|"]
    tot = st.fmean(c["total"] for c in comp) if comp else 0
    for kk in keys_c:
        v = st.fmean(c[kk] for c in comp) if comp else 0
        L.append(f"| {lab[kk]} | {v:,.0f} | {100 * v / tot:.0f}% |")
    L.append(f"| **total** | {tot:,.0f} | |")
    need = st.fmean(max(c["total"] - LOW * TRIG, 0) for c in comp) if comp else 0
    L += ["", f"To get under 36k these views must lose {need:,.0f} tokens on average; ED can only take from old tool "
          "outputs and old reasoning/text.", "",
          "## Gate (fixed in the plan before running this)", "",
          f"Go only if ED's summaries per run ≤ half of E's: ED {ed_sum:.2f} vs E {e_sum:.2f} (half = {0.5 * e_sum:.2f}). "
          f"**{'GO' if go else 'NO-GO'}.**", ""]
    text = "\n".join(L) + "\n"
    if args.md:
        args.md.write_text(text)
    print(text)
    (ROOT / "analysis" / "replay_ed.json").write_text(json.dumps({"policies": out, "gate": {"E": e_sum, "ED": ed_sum, "go": go}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
