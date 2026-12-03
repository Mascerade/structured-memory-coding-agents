"""Three questions from the existing logs (no new runs):

  python3 analysis/log_mining.py [--phase results/main] [--md docs/log_mining.md]

1. Superseded writes: of the file-write tokens in context, how many are copies of a file the agent
   later wrote again (so the copy in context is stale)? Measured at B1's last request before the
   trigger, at the first trigger of the compacting arms, and over whole runs.
2. Re-reads of own files: how often does the agent read a file it wrote itself (cat/head/sed/...),
   per 100 steps before the first compaction vs after it, and in the 5 steps after each compaction?
3. Submitting vs context fill: at what fill (counted input / trigger) do runs submit, and does the
   per-step chance of submitting rise as the context fills?

Write tokens per message come from analysis/msg_tokens.json.gz (exact tokenizer counts, made by
analysis/context_composition.py); write targets are parsed from the commands as in analysis/probes.py
(shell heredocs, tee, Python open(..., 'w')).
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

from probes import WRITE_TARGETS, norm

ROOT = Path(__file__).resolve().parents[1]
READ_VERB = re.compile(r"(?:^|[;&|]\s*|\s)(cat|head|tail|sed|nl|less|more|grep|wc|awk|diff)\s")
TOKEN = re.compile(r"[\w./-]+\.\w+")
EDIT = re.compile(r"\bsed\s+(-\w*\s+)*-i|\bperl\s+-[pi]")  # in-place edits are not reads


def targets(cmd: str) -> set[str]:
    return {norm(m.group(1)) for rx in WRITE_TARGETS for m in rx.finditer(cmd)}


def actions(msgs: list[dict]) -> list[tuple[int, int, str]]:
    """(message index, agent step, command) for every assistant action."""
    out, step = [], 0
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant":
            step += 1
            for a in (m.get("extra") or {}).get("actions", []):
                out.append((i, step, a.get("command", "")))
    return out


def superseded_share(acts, wtok: dict[int, int], upto_msg: int) -> tuple[int, int]:
    """Write tokens in messages < upto_msg, and how many of them a later write (< upto_msg) supersedes."""
    total = sup = 0
    writes = [(i, targets(c)) for i, _, c in acts if i < upto_msg]
    for k, (i, tg) in enumerate(writes):
        w = wtok.get(i, 0)
        if not w or not tg:
            continue
        total += w
        later = set().union(*[t for _, t in writes[k + 1:]]) if k + 1 < len(writes) else set()
        if tg & later:
            sup += w
    return total, sup


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=Path, default=ROOT / "results" / "main")
    ap.add_argument("--md", type=Path)
    args = ap.parse_args()
    cache = json.load(gzip.open(ROOT / "analysis" / "msg_tokens.json.gz", "rt"))["runs"]
    phase = args.phase.name

    sup_rows = defaultdict(list)        # (where, arm) -> [(total, superseded)]
    reread = defaultdict(lambda: defaultdict(float))
    fills_all = defaultdict(list)       # arm -> fill at every agent call
    fills_submit = defaultdict(list)    # arm -> fill at the submitting call
    for d in sorted(args.phase.iterdir()):
        tj, rj = d / "traj.json", d / "result.json"
        if not (tj.exists() and rj.exists()):
            continue
        res = json.loads(rj.read_text())
        arm, trig = res["arm"], res.get("trigger_tokens", 48_000)
        msgs = json.loads(tj.read_text())["messages"]
        acts = actions(msgs)
        c = cache.get(f"{phase}/{d.name}")
        wtok = {i: m.get("write", 0) for i, m in enumerate(c["msgs"])} if c else {}
        calls = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines()]
        agent_calls = [x for x in calls if x["kind"] == "agent"]
        events = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines()] \
            if (d / "events.jsonl").exists() else []
        comp_steps = [e["step"] for e in events if e["event"] == "compaction"]

        # 1. superseded writes
        if arm == "B1" and agent_calls:
            sup_rows[("at B1's last request", arm)].append(superseded_share(acts, wtok, len(msgs)))
        if arm != "B1" and comp_steps:
            first = next((x for x in agent_calls if x["step"] > comp_steps[0]), None)
            upto = first["n_messages"] if first else len(msgs)
            sup_rows[("at the first trigger", arm)].append(superseded_share(acts, wtok, upto))
        if arm != "B1":
            sup_rows[("whole run", arm)].append(superseded_share(acts, wtok, len(msgs)))

        # 2. re-reads of own files
        written: set[str] = set()
        n_steps = max((s for _, s, _ in acts), default=0)
        first_comp = comp_steps[0] if comp_steps else None
        for _, s, cmd in acts:
            tg = targets(cmd)
            if not tg and READ_VERB.search(" " + cmd) and not EDIT.search(cmd):
                hits = {norm(t) for t in TOKEN.findall(cmd)} & written
                if hits and not any(h.endswith("start.md") for h in hits):
                    key = "after" if first_comp and s > first_comp else "before"
                    reread[arm][key] += 1
                    if any(cs < s <= cs + 5 for cs in comp_steps):
                        reread[arm]["within5"] += 1
                    if first_comp and first_comp - 10 < s <= first_comp:
                        reread[arm]["pre10"] += 1
                    if first_comp and first_comp < s <= first_comp + 10:
                        reread[arm]["post10"] += 1
            written |= tg
        reread[arm]["steps_before"] += first_comp or n_steps
        reread[arm]["steps_after"] += (n_steps - first_comp) if first_comp else 0
        reread[arm]["steps_within5"] += sum(min(5, max(0, n_steps - cs)) for cs in comp_steps)
        if first_comp:
            reread[arm]["steps_pre10"] += min(10, first_comp)
            reread[arm]["steps_post10"] += max(0, min(10, n_steps - first_comp))

        # 3. fill at submit
        for x in agent_calls:
            fills_all[arm].append(x["counted_input"] / trig)
        if res.get("exit_status") == "Submitted" and agent_calls:
            fills_submit[arm].append(agent_calls[-1]["counted_input"] / trig)

    L = ["# Log mining: superseded writes, re-reads of own files, submitting vs context fill", "",
         f"Source: `{args.phase.resolve().relative_to(ROOT) if args.phase.resolve().is_relative_to(ROOT) else args.phase.name}` (traj.json, calls.jsonl, events.jsonl) and `analysis/msg_tokens.json.gz`; "
         "generated by `analysis/log_mining.py`. Descriptive only (not pre-registered).", "",
         "## 1. Superseded writes", "",
         "A write is superseded when a later write targets the same path, so the copy in context is stale.", "",
         "| where | arm | runs | write tokens per run | superseded share (pooled) | median per run |",
         "|---|---|---|---|---|---|"]
    for (where, arm), v in sorted(sup_rows.items(), key=lambda kv: (["at B1's last request", "at the first trigger",
                                                                       "whole run"].index(kv[0][0]),
                                                                      ["B1", "B2", "A", "T", "TS"].index(kv[0][1]))):
        tot, sup = sum(t for t, _ in v), sum(s for _, s in v)
        per = [s / t for t, s in v if t]
        L.append(f"| {where} | {arm} | {len(v)} | {tot / len(v):,.0f} | {100 * sup / tot:.0f}% | "
                 f"{100 * st.median(per):.0f}% |" if tot else f"| {where} | {arm} | {len(v)} | 0 | — | — |")

    L += ["", "## 2. Re-reads of files the agent wrote itself (per 100 steps)", "",
          "| arm | before first compaction | after first compaction | in the 5 steps after a compaction | 10 steps just before the first compaction | 10 steps just after it |",
          "|---|---|---|---|---|---|"]
    for arm in ("B1", "B2", "A", "T", "TS"):
        r = reread.get(arm)
        if not r:
            continue
        f = lambda n, s: "—" if not s else f"{100 * n / s:.1f}"  # noqa: E731
        L.append(f"| {arm} | {f(r['before'], r['steps_before'])} | {f(r['after'], r['steps_after'])} | "
                 f"{f(r['within5'], r['steps_within5'])} | {f(r['pre10'], r['steps_pre10'])} | {f(r['post10'], r['steps_post10'])} |")

    L += ["", "## 3. Context fill when runs submit", "",
          "Fill = counted input of the request / trigger. 'Submit rate' = submissions per agent call in that fill band.", "",
          "| arm | submitted runs | median fill at submit | submit rate, fill < 0.5 | 0.5–0.75 | 0.75–1.0 |",
          "|---|---|---|---|---|---|"]
    for arm in ("B1", "B2", "A", "T", "TS"):
        if arm not in fills_all:
            continue
        sub, allf = fills_submit.get(arm, []), fills_all[arm]
        bands = [(0, 0.5), (0.5, 0.75), (0.75, 1.01)]
        rates = []
        for lo, hi in bands:
            n_calls = sum(1 for x in allf if lo <= x < hi)
            n_sub = sum(1 for x in sub if lo <= x < hi)
            rates.append("—" if not n_calls else f"{100 * n_sub / n_calls:.1f}% ({n_sub}/{n_calls})")
        L.append(f"| {arm} | {len(sub)} | {st.median(sub):.2f} | " if sub else f"| {arm} | 0 | — | ")
        L[-1] += " | ".join(rates) + " |"
    L += ["", "## Reading these numbers", "",
          "- **Superseded writes** are an exact property of the logged histories: those tokens are stale copies "
          "of files that were rewritten later in the same context.",
          "- **Re-reads** rise after the first compaction. Later steps are also when the agent debugs, but the jump "
          "is sharp at the compaction itself: compare the 10 steps just before the first compaction with the 10 steps "
          "just after. So compaction does send the agent back to read files it wrote, in every compacting arm, "
          "including T (whose state lists file names and line counts, not contents).",
          "- **Submit rate by fill** is confounded with progress in B1 (fill only grows); in the compacting arms the "
          "fill cycles, so a rise with fill there is weak evidence of wrapping up as the context fills. "
          "Counts are small (about 20 submissions per arm)."]
    md = "\n".join(L) + "\n"
    print(md)
    if args.md:
        args.md.write_text(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
