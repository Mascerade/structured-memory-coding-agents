"""What fills the context, and how far would masking old tool outputs push back the trigger?

  python3 analysis/context_composition.py --tokenizer-json PATH/tokenizer.json   # count (once), then analyse
  python3 analysis/context_composition.py                                       # analyse from the cache

Step 1 (needs the served model's tokenizer.json, nvidia/Qwen3.6-35B-A3B-NVFP4 @ 1355db6a, and the
`tokenizers` package): count every message of every run's traj.json, split into
  tool output | assistant reasoning | assistant text | file-write commands | other commands,
and cache the counts in analysis/msg_tokens.json.gz.
Step 2: composition of the request at B1's trigger (uncompressed history), composition of the full
message log of the compacting arms, and a replay of each logged history under masking policies
(Lindenbauer et al. 2025, "The Complexity Trap"): at which step would the request first reach the
48k trigger? This is a replay of the histories the runs actually produced, not a new run: an agent
that sees masked outputs would act differently (e.g. re-read files).
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "analysis" / "msg_tokens.json.gz"
OUT_MD = ROOT / "docs" / "context_composition.md"
PHASES = {"main": 48_000, "boundary": 96_000}
OBS_PLACEHOLDER = "<returncode>0</returncode>\n<output>\n[Old tool output omitted.]\n</output>"
WRITE_PLACEHOLDER = "[file write omitted: the file is on disk]"
# a command that writes a file from a heredoc: its first line has << and a redirect to a path (not 2>&1) or tee
REDIRECT_RE = re.compile(r"(?<![0-9&])>>?\s*(?!&)\S")


def _args_text(tc: dict) -> str:
    """The command as the chat template renders it: decoded from the arguments JSON (no escapes)."""
    a = (tc.get("function") or {}).get("arguments")
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except json.JSONDecodeError:
            return a
    if isinstance(a, dict):
        return "\n".join(str(v) for v in a.values())
    return json.dumps(a)


def _is_write(cmd: str) -> bool:
    head = cmd.split("\n", 1)[0]
    return "<<" in head and (bool(REDIRECT_RE.search(head)) or "tee " in head)


def count_runs(tok_json: Path) -> dict:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_json))
    n = lambda s: len(tok.encode(s or "", add_special_tokens=False).ids)  # noqa: E731
    out = {"placeholders": {"obs": n(OBS_PLACEHOLDER), "write": n(WRITE_PLACEHOLDER)}, "runs": {}}
    for phase in PHASES:
        for d in sorted((ROOT / "results" / phase).iterdir()):
            tj, cj = d / "traj.json", d / "calls.jsonl"
            if not (tj.exists() and cj.exists()):
                continue
            msgs = json.loads(tj.read_text())["messages"]
            rows = []
            for m in msgs:
                r = m.get("role")
                if r == "tool":
                    rows.append({"r": "tool", "obs": n(m.get("content"))})
                elif r == "assistant":
                    w = o = 0
                    for tc in m.get("tool_calls") or []:
                        a = _args_text(tc)
                        if _is_write(a):
                            w += n(a)
                        else:
                            o += n(a)
                    rows.append({"r": "assistant", "reason": n(m.get("reasoning_content")),
                                 "text": n(m.get("content")), "write": w, "cmd": o})
                else:
                    rows.append({"r": r})
            calls = [json.loads(x) for x in cj.read_text().splitlines() if x.strip()]
            calls = [{k: c.get(k) for k in ("kind", "step", "counted_input", "components", "n_messages", "tail_start")}
                     for c in calls if c.get("kind") == "agent"]
            arm = d.name.split("__")[1]
            out["runs"][f"{phase}/{d.name}"] = {"phase": phase, "arm": arm, "task": d.name.split("__")[0],
                                                "msgs": rows, "calls": calls}
    return out


def msg_total(m: dict) -> int:
    return m.get("obs", 0) + m.get("reason", 0) + m.get("text", 0) + m.get("write", 0) + m.get("cmd", 0)


def overhead_fit(data: dict) -> dict:
    """Template tokens per message: (counted tail - first-call tail - message tokens) / messages, B1 runs."""
    per = []
    for run in data["runs"].values():
        if run["arm"] != "B1" or not run["calls"]:
            continue
        base = run["calls"][0]["components"]["tail"]
        for c in run["calls"][1:]:
            hist = run["msgs"][2:c["n_messages"]]
            k = len(hist)
            if k:
                per.append((c["components"]["tail"] - base - sum(msg_total(m) for m in hist)) / k)
    return {"per_message": st.fmean(per), "p05": sorted(per)[len(per) // 20], "p95": sorted(per)[-len(per) // 20],
            "n_calls": len(per)}


def replay(run: dict, oh: float, ph: dict, trigger: int, keep: int, elide_writes: bool, mask: bool) -> tuple[int | None, int]:
    """First agent step whose request would reach the trigger under the policy (None = never in this log)."""
    fixed = run["calls"][0]["counted_input"]
    hist = [m for m in run["msgs"][2:] if m["r"] in ("assistant", "tool")]
    steps = sum(1 for m in hist if m["r"] == "assistant")
    for k in range(1, steps + 2):
        # request at step k carries the first k-1 assistant/tool pairs (k = steps+1: the request after the
        # last logged action, which for B1 is the one that hit the trigger and ended the run)
        h = hist[: 2 * (k - 1)]
        tools = [i for i, m in enumerate(h) if m["r"] == "tool"]
        asst = [i for i, m in enumerate(h) if m["r"] == "assistant"]
        old_t = set(tools[:-keep]) if mask and keep and len(tools) > keep else set()
        old_a = set(asst[:-keep]) if elide_writes and keep and len(asst) > keep else set()
        size = fixed + oh * len(h)
        for i, m in enumerate(h):
            if m["r"] == "tool":
                size += ph["obs"] if i in old_t else m["obs"]
            else:
                w = m["write"]
                if i in old_a and w:
                    w = ph["write"]
                size += m["reason"] + m["text"] + m["cmd"] + w
        if size >= trigger:
            return k, steps
    return None, steps


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "n/a"


def analyse(data: dict) -> str:
    oh = overhead_fit(data)
    ph = data["placeholders"]
    runs = data["runs"]
    L = ["# What fills the context (generated by `analysis/context_composition.py`)", "",
         "Exact token counts with the served model's tokenizer (Qwen3.6-35B-A3B-NVFP4 @ 1355db6a) over every "
         "message of every run's `traj.json`. Chat-template tokens are not in the message counts; fitted on "
         f"B1 calls they add {oh['per_message']:.1f} tokens per message (5–95%: {oh['p05']:.1f}–{oh['p95']:.1f}, "
         f"{oh['n_calls']:,} calls), shown as 'template' below.", ""]

    # 1. Composition of B1's request at the trigger (uncompressed history)
    keys = [("spec", "system + task (spec) + tool schema"), ("obs", "tool outputs"), ("write", "file-write commands"),
            ("cmd", "other commands"), ("reason", "reasoning"), ("text", "assistant text"), ("tmpl", "template")]
    for phase, trig in PHASES.items():
        b1 = [r for r in runs.values() if r["phase"] == phase and r["arm"] == "B1" and r["calls"]]
        if not b1:
            continue
        tot = {k: 0.0 for k, _ in keys}
        per_run_obs = []
        for r in b1:
            last = r["calls"][-1]
            hist = [m for m in r["msgs"][2:last["n_messages"]] if m["r"] in ("assistant", "tool")]
            parts = {"spec": r["calls"][0]["counted_input"], "tmpl": oh["per_message"] * len(hist)}
            for k in ("obs", "write", "cmd", "reason", "text"):
                parts[k] = sum(m.get(k, 0) for m in hist)
            s = sum(parts.values())
            for k in tot:
                tot[k] += parts[k] / s / len(b1)
            hs = sum(parts[k] for k in ("obs", "write", "cmd", "reason", "text", "tmpl"))
            per_run_obs.append(parts["obs"] / hs if hs else 0)
        L += [f"## B1's last request before the trigger ({phase}, {trig // 1000}k trigger, {len(b1)} runs)", "",
              "Mean share of the request (each run weighted equally):", "", "| part | share |", "|---|---|"]
        L += [f"| {lab} | {100 * tot[k]:.1f}% |" for k, lab in keys]
        hist_share = 1 - tot["spec"]
        L += ["", f"Tool outputs are {100 * tot['obs'] / hist_share:.0f}% of the history part (everything but the "
              f"fixed prefix); per run {100 * min(per_run_obs):.0f}–{100 * max(per_run_obs):.0f}%, median "
              f"{100 * st.median(per_run_obs):.0f}%.", ""]

    # 2. Full message log of the compacting arms (what accumulates over a whole run)
    L += ["## Whole runs, compacting arms (main phase): where the tokens written to the log go", "",
          "| arm | runs | tool outputs | file writes | other commands | reasoning | text | mean log tokens |",
          "|---|---|---|---|---|---|---|---|"]
    for arm in ("B2", "A", "T"):
        rr = [r for r in runs.values() if r["phase"] == "main" and r["arm"] == arm]
        sums = {k: 0 for k in ("obs", "write", "cmd", "reason", "text")}
        for r in rr:
            for m in r["msgs"]:
                for k in sums:
                    sums[k] += m.get(k, 0)
        T = sum(sums.values())
        L.append(f"| {arm} | {len(rr)} | " + " | ".join(pct(sums[k], T) for k in ("obs", "write", "cmd", "reason", "text"))
                 + f" | {T / len(rr):,.0f} |")

    # 3. Replay under masking
    pols = [("none (as run)", 0, False, False), ("mask outputs, keep last 10", 10, False, True),
            ("mask outputs, keep last 5", 5, False, True),
            ("mask outputs + elide file writes, keep last 10", 10, True, True)]
    for phase, trig in PHASES.items():
        rr = [r for r in runs.values() if r["phase"] == phase and r["calls"]]
        if not rr:
            continue
        arms = sorted({r["arm"] for r in rr}, key=["B1", "B2", "A", "T"].index)
        L += ["", f"## Replay: first step at which the request would reach {trig // 1000}k ({phase})", "",
              "Each logged history replayed under the policy. 'never' = the request stays under the trigger "
              "for the whole logged run. B1 logs stop at the trigger, so for B1 only 'none' is observed "
              "and masked rows show how far below the trigger the same history would be.", ""]
        L.append("| policy | " + " | ".join(f"{a}: median step / never" for a in arms) + " |")
        L.append("|---|" + "---|" * len(arms))
        for name, keep, elide, mask in pols:
            cells = []
            for a in arms:
                ks, nev = [], 0
                for r in (x for x in rr if x["arm"] == a):
                    k, steps = replay(r, oh["per_message"], ph, trig, keep, elide, mask)
                    if k is None:
                        nev += 1
                    else:
                        ks.append(k)
                n = len([x for x in rr if x["arm"] == a])
                cells.append(f"{st.median(ks):.0f} / {nev} of {n}" if ks else f"— / {nev} of {n}")
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        # B1: size of the trigger-step history if masked
        b1 = [r for r in rr if r["arm"] == "B1"]
        if b1:
            red = []
            for r in b1:
                last = r["calls"][-1]
                h = [m for m in r["msgs"][2:last["n_messages"]] if m["r"] in ("assistant", "tool")]
                tools = [i for i, m in enumerate(h) if m["r"] == "tool"]
                old = set(tools[:-10]) if len(tools) > 10 else set()
                saved = sum(h[i]["obs"] - ph["obs"] for i in old)
                red.append((last["counted_input"], last["counted_input"] - saved))
            L += ["", f"B1 at its last request: {st.fmean(a for a, _ in red):,.0f} tokens as run; "
                  f"{st.fmean(b for _, b in red):,.0f} with outputs older than the last 10 masked "
                  f"(median reduction {100 * st.median(1 - b / a for a, b in red):.0f}%)."]
    L += ["", "Caveat: a replay of logged histories. Under masking the agent would see different context and "
          "could act differently (re-read files, re-run tests), so 'never' is an upper bound on how long masking "
          "alone holds, not a prediction.",
          "",
          "File writes are shell heredocs only (`cat <<EOF > path`, `tee`). Python heredoc scripts that write "
          "files (about 4% of command characters in the main phase) count as 'other commands', so the "
          "file-write share is a slight undercount."]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-json", type=Path)
    ap.add_argument("--recount", action="store_true")
    args = ap.parse_args()
    if args.recount or not CACHE.exists():
        if not args.tokenizer_json:
            raise SystemExit(f"{CACHE} missing: pass --tokenizer-json")
        data = count_runs(args.tokenizer_json)
        with gzip.open(CACHE, "wt") as f:
            json.dump(data, f)
    with gzip.open(CACHE, "rt") as f:
        data = json.load(f)
    md = analyse(data)
    OUT_MD.write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
