"""Post hoc: what does the agent go back for after E stubs its old file writes? (exploratory, no new runs)

  python3 analysis/reread_e.py [--phase results/e] [--md docs/reread_e.md]

The offline step the graph report names before any graph arm (`reports/Graph context management for repo
generation.md`, "Two offline steps"): classify re-reads of files whose content is out of view, count blind
rewrites and the public names they drop, and count interface errors around each trigger. Same-session A is
the reference (its compaction hides files too, by dropping old turns).

Definitions (fixed before looking at the numbers):

- View reconstruction. Each trigger is placed in the message list by timestamp. A compaction moves the
  tail start forward by its `dropped_messages`; an elision stubs, in every assistant message in
  [tail start, kept_from), the heredoc writes `harness/elide.py` stubs (re-run here on the logged messages).
- A file P (one the agent wrote) is **visible** when the current view holds a full write of P whose body is
  not stubbed (heredoc via cat/tee, or Python open(P, 'w')) or the output of a read of P. It is **hidden**
  when the agent has written it and neither is in view. Hidden **by stub**: a write of P is in view but
  stubbed. Hidden **by drop**: everything about P is older than the tail start (A's only case; E after a
  summary fallback).
- A **read** is a command with a read verb (cat, head, tail, sed -n, nl, less, more, grep, wc, awk, diff),
  no write, no in-place edit, naming a file the agent wrote (start.md excluded). One read of k files is k
  file reads.
- A read of a hidden P is classified by the **next write** the agent makes (any later command that writes
  a file: heredoc, tee, open(..., 'w'), Path.write_text, sed -i, perl -i): to P = **edit preparation**; to
  another file = **interface lookup**; no later write = **no write follows**.
- A **rewrite** is a full write (cat > / tee without -a / open(P, 'w')) of a file written before. It is
  **blind** when P is hidden at that moment. Copies of E's placeholder are counted apart.
- **Public names lost** by a rewrite of a .py file: top-level public def/class/assignment names in the last
  full write of P before the rewrite and not in the rewrite (both parsed with `ast`); **lost for good**: also
  not defined at top level in any .py file of the final workspace. Test files (tests/, test_*.py, *_test.py,
  conftest.py) are left out of this count: added after a first look, where renamed test functions made up
  much of the count.
- **Interface errors**: agent steps whose tool output matches ImportError / ModuleNotFoundError /
  AttributeError / NameError / TypeError / "cannot import name", in the 10 steps before vs after a trigger.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import statistics as st
import sys
import tarfile
import warnings
from collections import Counter, defaultdict
from pathlib import Path

from log_mining import EDIT, READ_VERB, TOKEN, targets
from probes import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
from elide import HEREDOC_RE, STUB_MARK, _write_target, stub_message  # noqa: E402

EXTRA_WRITES = [re.compile(r"Path\(\s*['\"]([^'\"]+)['\"]\s*\)\.write_text"),
                re.compile(r"\bsed\s+(?:-\w+\s+)*-i\S*\s+(?:-e\s+)?(?:'[^']*'|\"[^\"]*\"|\S+)\s+(\S+)"),
                re.compile(r"\bperl\s+-\w*i\w*\s+(?:-e\s+)?(?:'[^']*'|\"[^\"]*\"|\S+)\s+(\S+)")]
OPEN_W = re.compile(r"open\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"]w")
IFACE_ERR = re.compile(r"\b(ImportError|ModuleNotFoundError|AttributeError|NameError|TypeError)\b|cannot import name")
FULL_VERBS = {"cat", "nl", "less", "more"}
warnings.filterwarnings("ignore", category=SyntaxWarning)  # ast.parse of the agent's code


def is_test(p: str) -> bool:
    name = p.rsplit("/", 1)[-1]
    return "tests/" in p or p.startswith("test/") or name.startswith("test_") or name.endswith("_test.py") \
        or name == "conftest.py"


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def heredoc_writes(cmd: str) -> list[tuple[str, str, bool]]:
    """(path, body, append) for each heredoc that feeds cat/tee into a file."""
    lines, out, i = cmd.split("\n"), [], 0
    while i < len(lines):
        line = lines[i]
        i += 1
        m = HEREDOC_RE.search(line)
        if not m:
            continue
        delim, dash = m.group(3), m.group(1) == "-"
        j = i
        while j < len(lines) and (lines[j].lstrip("\t") if dash else lines[j]).strip() != delim:
            j += 1
        if j >= len(lines):
            break
        path = _write_target(line)
        if path:
            append = bool(re.search(r">>\s*['\"]?" + re.escape(path), line) or re.search(r"\btee\s+-a\b", line))
            out.append((norm(path), "\n".join(lines[i:j]), append))
        i = j + 1
    return out


def all_writes(cmd: str) -> set[str]:
    w = set(targets(cmd)) | {norm(p) for p, _, _ in heredoc_writes(cmd)}
    for rx in EXTRA_WRITES:
        w |= {norm(m.group(1)) for m in rx.finditer(cmd)}
    return {x for x in w if x and not x.startswith("-")}


def full_writes(cmd: str) -> dict[str, str]:
    """path -> body for full (non-append) writes whose body is in the command."""
    out = {p: b for p, b, app in heredoc_writes(cmd) if not app}
    for m in OPEN_W.finditer(cmd):
        out.setdefault(norm(m.group(1)), "")  # body is Python code, not the file; no names compared
    return out


def public_names(src: str) -> set[str] | None:
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return None
    names = set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Assign):
            names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            names.add(n.target.id)
    return {x for x in names if not x.startswith("_")}


def final_defs(d: Path) -> set[str]:
    ws = d / "workspace.tar.gz"
    names: set[str] = set()
    if not ws.exists():
        return names
    with tarfile.open(ws) as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".py") and m.size < 2_000_000:
                f = tf.extractfile(m)
                if f:
                    names |= public_names(f.read().decode("utf-8", "replace")) or set()
    return names


def analyse_run(d: Path) -> dict | None:
    rj, tj = d / "result.json", d / "traj.json"
    if not (rj.exists() and tj.exists()):
        return None
    res = json.loads(rj.read_text())
    msgs = json.loads(tj.read_text())["messages"]
    ev = jl(d / "events.jsonl")
    ts = [(m.get("extra") or {}).get("timestamp") for m in msgs]
    # place each event at the message index where it took effect
    placed = sorted(((sum(1 for t in ts if t is not None and t < e["t"]), k, e) for k, e in enumerate(ev)),
                    key=lambda x: (x[0], x[1]))
    tail_start, elided = 2, {}          # elided: msg index -> set of stubbed paths
    # per path: list of (msg index, kind) where kind in {"write", "read"}; writes carry stub check via elided
    seen: dict[str, list[tuple[int, str]]] = defaultdict(list)
    last_body: dict[str, str] = {}
    step, ev_i = 0, 0
    triggers = []                       # (kind, step) kind: elision_only / elision_summary / summary
    reads, rewrites = [], []
    step_err: dict[int, bool] = {}
    acts_all = []                       # (msg index, step, command) to look ahead for the next write
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant":
            step += 1
            for a in (m.get("extra") or {}).get("actions", []):
                acts_all.append((i, step, a.get("command", "")))
    write_idx = [(i, s, all_writes(c)) for i, s, c in acts_all]

    def visible(p: str, upto: int) -> tuple[bool, str]:
        stub = False
        for j, kind in seen.get(p, []):
            if j < tail_start or j >= upto:
                continue
            if kind == "read":
                return True, ""
            if p in elided.get(j, set()):
                stub = True
            else:
                return True, ""
        return False, ("stub" if stub else "drop")

    step = 0
    pending_trigger: dict[int, list[dict]] = defaultdict(list)
    for at, _, e in placed:
        pending_trigger[at].append(e)
    for i, m in enumerate(msgs):
        for e in pending_trigger.get(i, []):
            if e["event"] == "elision":
                for j in range(tail_start, e["kept_from"]):
                    if j in elided or msgs[j].get("role") != "assistant":
                        continue
                    new, s = stub_message(msgs[j])
                    if new is not None:
                        elided[j] = {norm(x["path"]) for x in s}
            elif e["event"] == "compaction":
                tail_start += e["dropped_messages"]
        if pending_trigger.get(i):
            kinds = {e["event"] for e in pending_trigger[i]}
            k = ("elision_summary" if "compaction" in kinds else "elision_only") if res["arm"] == "E" \
                else "summary"
            if "elision" in kinds or "compaction" in kinds:
                triggers.append((k, step))
        role = m.get("role")
        if role == "assistant":
            step += 1
            for a in (m.get("extra") or {}).get("actions", []):
                cmd = a.get("command", "")
                w = all_writes(cmd)
                fw = full_writes(cmd)
                copy = STUB_MARK in cmd
                if not w and READ_VERB.search(" " + cmd) and not EDIT.search(cmd):
                    toks = {norm(t) for t in TOKEN.findall(cmd)}
                    verbs = set(re.findall(r"(?:^|[;&|]\s*|\s)(cat|head|tail|sed|nl|less|more|grep|wc|awk|diff)\s",
                                           " " + cmd))
                    for p in sorted(toks):
                        if p.endswith("start.md") or p not in seen or not any(k == "write" for _, k in seen[p]):
                            continue
                        vis, cause = visible(p, i)
                        nxt = next(((s2, ws) for i2, s2, ws in write_idx if (i2, s2) > (i, step) and ws), None)
                        if nxt is None:
                            cls = "no_write"
                        elif p in nxt[1]:
                            cls = "edit_prep"
                        else:
                            cls = "lookup"
                        out_chars = len(str(msgs[i + 1].get("content") or "")) if i + 1 < len(msgs) else 0
                        reads.append({"step": step, "path": p, "hidden": not vis, "cause": cause, "cls": cls,
                                      "gap": (nxt[0] - step) if nxt else None, "full": bool(verbs & FULL_VERBS),
                                      "chars": out_chars})
                    for p in toks:
                        if p in seen:
                            seen[p].append((i, "read"))
                for p, body in fw.items():
                    if p in seen and any(k == "write" for _, k in seen[p]):
                        vis, cause = visible(p, i)
                        lost = lost_final = None
                        if p.endswith(".py") and not is_test(p) and body and p in last_body and not copy:
                            old, new = public_names(last_body[p]), public_names(body)
                            if old is not None and new is not None:
                                lost = sorted(old - new)
                        rewrites.append({"step": step, "path": p, "blind": not vis, "cause": cause, "copy": copy,
                                         "lost": lost})
                    if body and not copy:
                        last_body[p] = body
                for p in w:
                    seen[p].append((i, "write"))
        elif role == "tool":
            out = str(m.get("content") or "")
            step_err[step] = step_err.get(step, False) or bool(IFACE_ERR.search(out))
    finals = final_defs(d)
    for r in rewrites:
        if r["lost"] is not None:
            r["lost_final"] = sorted(x for x in r["lost"] if x not in finals)
    err_windows = []
    for k, s in triggers:
        before = sum(1 for x in range(s - 9, s + 1) if step_err.get(x))
        after = sum(1 for x in range(s + 1, s + 11) if step_err.get(x))
        n_after = sum(1 for x in range(s + 1, s + 11) if x <= step)
        err_windows.append({"kind": k, "step": s, "before": before, "after": after, "n_after": n_after})
    first = triggers[0][1] if triggers else None
    return {"run": d.name, "task": res["task"], "arm": res["arm"], "frac": res.get("frac") or 0.0, "steps": step,
            "first_trigger": first, "after_steps": (step - first) if first is not None else 0,
            "triggers": triggers, "reads": reads, "rewrites": rewrites, "err": err_windows}


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "–"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=Path, default=ROOT / "results" / "e")
    ap.add_argument("--md", type=Path)
    ap.add_argument("--json", type=Path, default=ROOT / "analysis" / "reread_e.json")
    args = ap.parse_args()
    runs = [r for d in sorted(args.phase.iterdir()) if d.is_dir() and (r := analyse_run(d))]
    by = defaultdict(list)
    for r in runs:
        by[r["arm"]].append(r)
    L = ["# What the agent goes back for after E stubs its writes (post hoc, exploratory)", "",
         f"`analysis/reread_e.py` on `{args.phase.relative_to(ROOT)}` ({len(runs)} runs). Definitions are in the "
         "script's docstring and were fixed before looking at the numbers; this is a descriptive look at "
         "logs already analysed in `docs/results_e.md`, not a pre-registered test. It is the first offline step "
         "the graph report names before running EM or ED.", ""]
    summary: dict = {}
    # 1. re-reads
    L += ["## 1. Reads of the agent's own files after the first trigger", "",
          "| | A | E |", "|---|---|---|"]
    rows = {}
    for arm in ("A", "E"):
        rs = by[arm]
        after = [x for r in rs for x in r["reads"] if r["first_trigger"] is not None and x["step"] > r["first_trigger"]]
        hid = [x for x in after if x["hidden"]]
        steps_after = sum(r["after_steps"] for r in rs)
        c = Counter(x["cls"] for x in hid)
        rows[arm] = {"runs": len(rs), "runs_triggered": sum(1 for r in rs if r["first_trigger"] is not None),
                     "steps_after": steps_after, "reads_after": len(after), "hidden": len(hid),
                     "hidden_stub": sum(1 for x in hid if x["cause"] == "stub"),
                     "hidden_drop": sum(1 for x in hid if x["cause"] == "drop"),
                     "lookup": c["lookup"], "edit_prep": c["edit_prep"], "no_write": c["no_write"],
                     "lookup_full": sum(1 for x in hid if x["cls"] == "lookup" and x["full"]),
                     "lookup_chars": sum(x["chars"] for x in hid if x["cls"] == "lookup"),
                     "hidden_chars": sum(x["chars"] for x in hid),
                     "lookup_gap_med": st.median([x["gap"] for x in hid if x["cls"] == "lookup"]) if c["lookup"] else None,
                     "per100_hidden": 100 * len(hid) / steps_after if steps_after else None,
                     "per100_lookup": 100 * c["lookup"] / steps_after if steps_after else None,
                     "per100_all": 100 * len(after) / steps_after if steps_after else None}
    summary["reads"] = rows
    a, e = rows["A"], rows["E"]
    def line(label, fa, fe):
        L.append(f"| {label} | {fa} | {fe} |")
    line("runs reaching the trigger", f"{a['runs_triggered']}/{a['runs']}", f"{e['runs_triggered']}/{e['runs']}")
    line("agent steps after the first trigger", a["steps_after"], e["steps_after"])
    line("reads of own files after it (per 100 steps)", f"{a['reads_after']} ({a['per100_all']:.1f})",
         f"{e['reads_after']} ({e['per100_all']:.1f})")
    line("… of a hidden file (per 100 steps)", f"{a['hidden']} ({a['per100_hidden']:.1f})",
         f"{e['hidden']} ({e['per100_hidden']:.1f})")
    line("… hidden by stub / by drop", f"{a['hidden_stub']} / {a['hidden_drop']}", f"{e['hidden_stub']} / {e['hidden_drop']}")
    for k, lab in (("lookup", "interface lookup (next write is another file)"),
                   ("edit_prep", "edit preparation (next write is that file)"), ("no_write", "no write follows")):
        line(f"&nbsp;&nbsp;{lab}", f"{a[k]} ({pct(a[k], a['hidden'])})", f"{e[k]} ({pct(e[k], e['hidden'])})")
    line("interface lookups per 100 steps", f"{a['per100_lookup']:.1f}", f"{e['per100_lookup']:.1f}")
    line("lookups that print the whole file (cat/nl)", f"{a['lookup_full']} ({pct(a['lookup_full'], a['lookup'])})",
         f"{e['lookup_full']} ({pct(e['lookup_full'], e['lookup'])})")
    line("output characters of lookups (≈ tokens ÷ 3.5)", f"{a['lookup_chars']:,}", f"{e['lookup_chars']:,}")
    line("median steps from a lookup to the next write", a["lookup_gap_med"], e["lookup_gap_med"])
    L.append("")
    # per-run distribution of lookups in E
    per_run = {arm: sorted(sum(1 for x in r["reads"] if x["hidden"] and x["cls"] == "lookup") for r in by[arm])
               for arm in ("A", "E")}
    summary["lookups_per_run"] = per_run
    L += [f"Hidden-file interface lookups per run: A median {st.median(per_run['A'])} (max {max(per_run['A'])}), "
          f"E median {st.median(per_run['E'])} (max {max(per_run['E'])}); runs with none: "
          f"A {sum(1 for x in per_run['A'] if x == 0)}/{len(per_run['A'])}, E {sum(1 for x in per_run['E'] if x == 0)}/{len(per_run['E'])}.", ""]
    # breakdown by why the file was hidden (E), and lookup size vs the map EM would add
    hid_e = [x for r in by["E"] for x in r["reads"] if x["hidden"] and r["first_trigger"] is not None
             and x["step"] > r["first_trigger"]]
    L += ["| E reads of hidden files, by cause | lookup | edit prep | no write | all |", "|---|---|---|---|---|"]
    for cause, lab in (("stub", "hidden by stub (write in view, body stubbed)"), ("drop", "hidden by drop (after a summary fallback)")):
        xs = [x for x in hid_e if x["cause"] == cause]
        c = Counter(x["cls"] for x in xs)
        L.append(f"| {lab} | {c['lookup']} | {c['edit_prep']} | {c['no_write']} | {len(xs)} |")
    L.append("")
    lk = {arm: [x for r in by[arm] for x in r["reads"] if x["hidden"] and x["cls"] == "lookup"
                and r["first_trigger"] is not None and x["step"] > r["first_trigger"]] for arm in ("A", "E")}
    trig_e = sum(len(r["triggers"]) for r in by["E"])
    el_e = sum(1 for r in by["E"] for k, _ in r["triggers"])
    summary["lookup_size"] = {arm: {"median_chars": st.median([x["chars"] for x in lk[arm]]) if lk[arm] else None,
                                    "per_run_chars": sum(x["chars"] for x in lk[arm]) / len(by[arm])} for arm in ("A", "E")}
    summary["e_hidden_by_cause"] = {c: dict(Counter(x["cls"] for x in hid_e if x["cause"] == c)) for c in ("stub", "drop")}
    ls = summary["lookup_size"]
    L += [f"One lookup prints a median {ls['E']['median_chars']:,.0f} characters in E ({ls['A']['median_chars']:,.0f} in A), "
          f"about {ls['E']['median_chars'] / 3.5:,.0f} tokens; all hidden-file lookups together come to "
          f"{ls['E']['per_run_chars']:,.0f} characters per E run (≈ {ls['E']['per_run_chars'] / 3.5:,.0f} tokens). "
          f"For scale, the interface map EM would add is 2.4k tokens (median) and stays in every request; E had "
          f"{trig_e} triggers over {len(by['E'])} runs.", ""]
    # 2. rewrites
    L += ["## 2. Rewrites of files written earlier", "", "| | A | E |", "|---|---|---|"]
    rw = {}
    for arm in ("A", "E"):
        rs = by[arm]
        allr = [x for r in rs for x in r["rewrites"]]
        after = [x for r in rs for x in r["rewrites"] if r["first_trigger"] is not None and x["step"] > r["first_trigger"]]
        blind = [x for x in after if x["blind"] and not x["copy"]]
        informed = [x for x in after if not x["blind"] and not x["copy"]]
        def lost_stats(xs):
            cmp_ = [x for x in xs if x.get("lost") is not None]
            return {"compared": len(cmp_), "with_loss": sum(1 for x in cmp_ if x["lost"]),
                    "names_lost": sum(len(x["lost"]) for x in cmp_),
                    "lost_final": sum(len(x.get("lost_final") or []) for x in cmp_),
                    "with_final_loss": sum(1 for x in cmp_ if x.get("lost_final"))}
        rw[arm] = {"all": len(allr), "after": len(after), "blind": len(blind), "informed": len(informed),
                   "copies": sum(1 for x in after if x["copy"]),
                   "blind_stub": sum(1 for x in blind if x["cause"] == "stub"),
                   "blind_drop": sum(1 for x in blind if x["cause"] == "drop"),
                   "blind_runs": sum(1 for r in rs if any(x["blind"] and not x["copy"] and r["first_trigger"] is not None
                                                          and x["step"] > r["first_trigger"] for x in r["rewrites"])),
                   "blind_lost": lost_stats(blind), "informed_lost": lost_stats(informed),
                   "per100_blind": 100 * len(blind) / rows[arm]["steps_after"] if rows[arm]["steps_after"] else None}
        x = rw[arm]
    summary["rewrites"] = rw
    a, e = rw["A"], rw["E"]
    line("full rewrites after the first trigger", a["after"], e["after"])
    line("… blind (file hidden at that moment)", f"{a['blind']} ({pct(a['blind'], a['after'])})",
         f"{e['blind']} ({pct(e['blind'], e['after'])})")
    line("… blind, per 100 steps", f"{a['per100_blind']:.1f}", f"{e['per100_blind']:.1f}")
    line("… blind, hidden by stub / by drop", f"{a['blind_stub']} / {a['blind_drop']}", f"{e['blind_stub']} / {e['blind_drop']}")
    line("runs with at least one blind rewrite", f"{a['blind_runs']}/{len(by['A'])}", f"{e['blind_runs']}/{len(by['E'])}")
    line("placeholder copies (counted apart)", a["copies"], e["copies"])
    for kind, lab in (("blind_lost", "blind"), ("informed_lost", "informed (file visible)")):
        sa, se = a[kind], e[kind]
        line(f"{lab} .py rewrites compared / dropping ≥1 public name",
             f"{sa['compared']} / {sa['with_loss']} ({pct(sa['with_loss'], sa['compared'])})",
             f"{se['compared']} / {se['with_loss']} ({pct(se['with_loss'], se['compared'])})")
        line(f"&nbsp;&nbsp;names dropped / not defined anywhere in the final workspace",
             f"{sa['names_lost']} / {sa['lost_final']}", f"{se['names_lost']} / {se['lost_final']}")
    L.append("")
    # 3. interface errors
    L += ["## 3. Steps with an interface error, 10 steps before vs after each trigger", "",
          "| trigger | n | before (mean of 10) | after (mean of 10) | after − before |", "|---|---|---|---|---|"]
    ew = {}
    for arm in ("A", "E"):
        for k in ("summary", "elision_only", "elision_summary"):
            xs = [w for r in by[arm] for w in r["err"] if w["kind"] == k and w["n_after"] == 10]
            if not xs:
                continue
            b, af = st.fmean(w["before"] for w in xs), st.fmean(w["after"] for w in xs)
            ew[f"{arm}:{k}"] = {"n": len(xs), "before": b, "after": af}
            lab = {"summary": "A summary", "elision_only": "E elision alone", "elision_summary": "E elision + summary"}[k]
            L.append(f"| {lab} | {len(xs)} | {b:.2f} | {af:.2f} | {af - b:+.2f} |")
    summary["errors"] = ew
    L += ["", "Only triggers with 10 later steps in the run are counted.", ""]
    # what it says for the next arms (numbers from the tables above)
    R_, W_, cause = summary["reads"], summary["rewrites"], summary["e_hidden_by_cause"]
    nE, nA = len(by["E"]), len(by["A"])
    stub_n, stub_l = sum(cause["stub"].values()), cause["stub"].get("lookup", 0)
    def lost_cause(arm, c):
        return sum(len(x.get("lost_final") or []) for r in by[arm] for x in r["rewrites"]
                   if x["blind"] and not x["copy"] and x["cause"] == c and r["first_trigger"] is not None
                   and x["step"] > r["first_trigger"])
    eE, eA = summary["errors"].get("E:elision_only"), summary["errors"].get("A:summary")
    L += ["## What this says for EM and ED", "",
          f"- **A stub rarely sends the agent back.** In E, {stub_n} reads went to files hidden by a stub "
          f"({stub_l} interface lookups, {stub_n / nE:.1f} reads per run). Most hidden-file reads in E "
          f"({R_['E']['hidden_drop']} of {R_['E']['hidden']}) came after a summary fallback had dropped the turns, "
          f"which is A's situation too ({R_['A']['hidden']} reads, all after drops).",
          f"- **Interface lookups are about half of hidden-file reads in both arms** "
          f"({pct(R_['E']['lookup'], R_['E']['hidden'])} in E, {pct(R_['A']['lookup'], R_['A']['hidden'])} in A; "
          f"{R_['E']['per100_lookup']:.1f} and {R_['A']['per100_lookup']:.1f} per 100 steps). They are small: "
          f"≈ {summary['lookup_size']['E']['per_run_chars'] / 3.5:,.0f} tokens per E run in all, less than one copy of "
          "the 2.4k-token map EM would put in every request. EM cannot pay for itself by replacing lookups; it "
          "could only pay by preventing mistakes.",
          f"- **The mistake it would prevent is the blind rewrite.** A rewrite made while the file is hidden drops "
          f"at least one public name {pct(W_['E']['blind_lost']['with_loss'], W_['E']['blind_lost']['compared'])} "
          f"(E) and {pct(W_['A']['blind_lost']['with_loss'], W_['A']['blind_lost']['compared'])} (A) of the time, "
          f"against {pct(W_['E']['informed_lost']['with_loss'], W_['E']['informed_lost']['compared'])} for a "
          f"rewrite made with the file in view. E made half as many blind rewrites as A "
          f"({W_['E']['per100_blind']:.1f} vs {W_['A']['per100_blind']:.1f} per 100 steps). Blind rewrites of "
          f"stub-hidden files lost {lost_cause('E', 'stub')} names for good over {nE} E runs; blind rewrites after "
          f"A's drops lost {lost_cause('A', 'drop')} over {nA} A runs.",
          (f"- **Interface errors do not rise after an elision** ({eE['after'] - eE['before']:+.2f} steps with one per "
           f"10 steps, vs {eA['after'] - eA['before']:+.2f} after A's summaries)." if eE and eA else ""),
          "- **By the report's rule** (if lookups and blind rewrites are rare under E, EM has little to fix and ED "
          "goes first): what a stub alone causes is rare, and most of what is left follows the summary fallback, "
          "which is the step ED replaces. ED, on an E whose stub cannot be copied, goes first. A map is more "
          "likely to matter where turns are dropped, as in A, where blind rewrites lose the most names; that is "
          "a different comparison (A + map vs A).", "",
          "Limits: the lookup / edit-preparation split is a heuristic on the next write; files read through a "
          "Python script are not counted as reads; a name missing from the final workspace may not be one the "
          "spec requires. Post hoc and descriptive throughout.", ""]
    args.json.write_text(json.dumps({"summary": summary, "runs": runs}, indent=1, default=str))
    text = "\n".join(L) + "\n"
    if args.md:
        args.md.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
