"""Post hoc (found Dec 4 while adding TS to the demo): how often did a summary call return no summary?

  python3 analysis/summary_quality.py [--md docs/summary_quality.md] [--json analysis/summary_quality.json]

The summary call (`ContextAgent._compaction_call`, used by A, TS and E's fallback) sends the bash tool schema with
`tool_choice="none"` and ends with "Reply with the summary only; do not call any tool." The model often
continued the task instead: it wrote a bash tool call. With tool_choice="none" the server does not parse it, so the
raw `<tool_call>...</tool_call>` text came back as the reply, and the harness's check (`summary_ok = bool(text)`)
counted it as a summary. That text then replaced the previous summary in the request (A keeps only the newest).

Rule: remove every `<tool_call>` block (an unclosed one runs to the end); if a tool call was present and fewer than
500 characters of prose remain, the call returned **no summary** (what remains is empty or one line such as
"Let me continue fixing the tests:"). The threshold was chosen after seeing the distribution, which is bimodal:
replies with no tool call are 242-6,000+ characters (median ~2,200); replies with one leave a median of ~50.
Sensitivity at 300 and 1,000 characters is reported.

T's state call is not affected the same way: its reply must parse as JSON, it is retried once if not, and on
failure the previous state is kept.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TC = re.compile(r"<tool_call>.*?(?:</tool_call>|$)", re.S)
PHASES = [("main", ["A"]), ("ts", ["A", "TS"]), ("e", ["A", "E"])]
CUT = 500


def classify(text: str | None, cut: int = CUT) -> str:
    s = text or ""
    if not s.strip():
        return "empty"
    if "<tool_call>" not in s:
        return "summary"
    return "no_summary" if len(TC.sub("", s).strip()) < cut else "summary_plus_command"


def runs(phase: str, arm: str):
    for d in sorted((ROOT / "results" / phase).glob(f"*__{arm}__64k__r*")):
        res = json.loads((d / "result.json").read_text())
        ev = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines()] if (d / "events.jsonl").exists() else []
        comps = [e for e in ev if e["event"] == "compaction" and "summary" in e]
        yield {"task": res["task"], "frac": res.get("frac") or 0.0, "comps": comps}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", type=Path)
    ap.add_argument("--json", type=Path, default=ROOT / "analysis" / "summary_quality.json")
    args = ap.parse_args()
    out = {}
    L = ["# Summary calls that returned no summary (post hoc)", "",
         "`analysis/summary_quality.py`. Found on Dec 4 while adding TS to the demo, after every study was done. "
         "The summary call (A, TS, and E's fallback) asked for \"the summary only; do not call any tool\" with "
         "`tool_choice=\"none\"`, but the model often wrote a bash tool call instead. The server returned it as raw "
         "`<tool_call>` text and the harness's check (non-empty reply) counted it as a summary, so "
         "`docs/results_ts.md` reports \"summary parsed 100%\". That text replaced the previous summary in the request.", "",
         f"**No summary** = the reply had a tool call and fewer than {CUT} characters of prose besides it (chosen after "
         "seeing the bimodal distribution; sensitivity below).", "",
         "| phase | arm | summary calls | no summary | summary + a stray command | runs with ≥ 1 no-summary / runs that compacted | first compaction had no summary |",
         "|---|---|---|---|---|---|---|"]
    for phase, arms in PHASES:
        for arm in arms:
            rs = list(runs(phase, arm))
            cl = [classify(e.get("summary")) for r in rs for e in r["comps"]]
            n = len(cl)
            comp_runs = [r for r in rs if r["comps"]]
            bad_runs = [r for r in comp_runs if any(classify(e.get("summary")) in ("no_summary", "empty") for e in r["comps"])]
            first_bad = sum(1 for r in comp_runs if classify(r["comps"][0].get("summary")) in ("no_summary", "empty"))
            ns = sum(1 for c in cl if c in ("no_summary", "empty"))
            spc = cl.count("summary_plus_command")
            sens = {c: sum(1 for r in rs for e in r["comps"] if classify(e.get("summary"), c) in ("no_summary", "empty"))
                    for c in (300, 1000)}
            # correlational: same-task comparison of runs with and without a missing summary
            by_task = defaultdict(lambda: {"bad": [], "ok": []})
            for r in comp_runs:
                by_task[r["task"]]["bad" if r in bad_runs else "ok"].append(r["frac"])
            both = {t: v for t, v in by_task.items() if v["bad"] and v["ok"]}
            pair = (st.fmean(st.fmean(v["bad"]) for v in both.values()), st.fmean(st.fmean(v["ok"]) for v in both.values())) if both else None
            out[f"{phase}/{arm}"] = {"calls": n, "no_summary": ns, "summary_plus_command": spc, "runs": len(rs),
                                     "runs_compacted": len(comp_runs), "runs_with_no_summary": len(bad_runs),
                                     "first_compaction_no_summary": first_bad, "sensitivity": sens,
                                     "same_task": {"tasks": len(both), "with": pair[0], "without": pair[1]} if pair else None}
            L.append(f"| {phase} | {arm} | {n} | {ns} ({100 * ns / n:.0f}%) | {spc} ({100 * spc / n:.0f}%) | "
                     f"{len(bad_runs)}/{len(comp_runs)} | {first_bad}/{len(comp_runs)} |")
    L += ["", "Sensitivity (no-summary calls at a 300 / 1,000-character cut): " + "; ".join(
        f"{k} {v['sensitivity'][300]} / {v['sensitivity'][1000]} (at 500: {v['no_summary']})" for k, v in out.items()) + ".", "",
          "## Does it go with lower scores? (correlational)", "",
          "Mean tests passed, on tasks that have both kinds of run in that arm (runs with at least one no-summary "
          "compaction vs runs with none). Runs that compact more often have more chances to hit one, so this is not "
          "an effect estimate.", "", "| phase/arm | tasks | runs with a missing summary | runs without |", "|---|---|---|---|"]
    for k, v in out.items():
        p = v["same_task"]
        if p:
            L.append(f"| {k} | {p['tasks']} | {100 * p['with']:.1f}% | {100 * p['without']:.1f}% |")
    m = out["main/A"]
    t = {}
    for phase in ("main", "ts"):
        ncomp = ncalls = 0
        for d in sorted((ROOT / "results" / phase).glob("*__T__64k__r*")):
            if not (d / "events.jsonl").exists():
                continue
            ncomp += sum(1 for x in (d / "events.jsonl").read_text().splitlines() if json.loads(x)["event"] == "compaction")
            ncalls += sum(1 for x in (d / "calls.jsonl").read_text().splitlines() if json.loads(x)["kind"] == "compaction")
        t[phase] = (ncomp, ncalls - ncomp)
    out["T_state_calls"] = {p: {"compactions": a, "retries": b} for p, (a, b) in t.items()}
    # what A's summaries say, over all summary calls and over real summaries only (the blog's explanation 2)
    texts = [e.get("summary") or "" for r in runs("main", "A") for e in r["comps"]]
    desc = {}
    for name, xs in (("all calls", texts), ("real summaries", [s for s in texts if classify(s) == "summary"])):
        desc[name] = {"n": len(xs), "median_words": st.median(len(s.split()) for s in xs),
                      "mention_test": sum(1 for s in xs if re.search("test", s, re.I)) / len(xs),
                      "mention_fail": sum(1 for s in xs if re.search("fail", s, re.I)) / len(xs)}
    out["main/A_content"] = desc
    L += ["", "## What A's summaries say (main study)", "",
          "| over | n | median words | mention \"test\" | mention \"fail\" |", "|---|---|---|---|---|"]
    for name, d in desc.items():
        L.append(f"| {name} | {d['n']} | {d['median_words']:.0f} | {100 * d['mention_test']:.0f}% | {100 * d['mention_fail']:.0f}% |")
    L += ["", "The blog draft's \"median 239 words; 81% mention tests, 30% failures\" was computed over all calls, commands "
          "included; the real-summary row replaces it."]
    L += ["", "## What it means for the results", "",
          f"- In the main study, {m['no_summary']} of {m['calls']} of A's summary calls ({100 * m['no_summary'] / m['calls']:.0f}%) "
          f"carried no summary forward, in {m['runs_with_no_summary']} of {m['runs_compacted']} runs that compacted. "
          "A therefore often ran as \"newest 12k tokens + spec\" with no summary at all.",
          f"- T's state call did not fail this way: it must parse as JSON, is retried once, and the old state is kept on "
          f"failure; in the main study all {t['main'][0]} state calls parsed on the first try (TS phase: {t['ts'][1]} "
          f"retries in {t['ts'][0]} T compactions). Asked for a JSON object, the model complied; asked for free text, "
          "it often kept working on the task.",
          "- So the defect works against A, not T: it cannot be what kept T from beating A. Whether a working "
          "summary would have raised A is not measured. T − A compares T with A as it ran. The primary contrast "
          "T − B1 is unaffected (B1 makes no compaction call).",
          "- It is consistent with the ED replay (`docs/replay_ed.md`): what fills the request is the spec and "
          "the newest turns, and the carried-forward artifact may matter less than either arm assumed.",
          "- Fix for a next version: treat a reply containing a tool call as a failed summary, retry once (as T "
          "does), and keep the previous summary on failure; or send the summary request without the tool schema.", ""]
    text = "\n".join(L) + "\n"
    if args.md:
        args.md.write_text(text)
    args.json.write_text(json.dumps(out, indent=1))
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
