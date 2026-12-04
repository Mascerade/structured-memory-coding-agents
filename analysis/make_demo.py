"""Build the poster demo: a self-contained HTML replay of one task's A, T and TS runs, side by side.

  python3 analysis/make_demo.py results/main/sklearn__A__64k__r1 results/main/sklearn__T__64k__r1 \
      results/ts/sklearn__TS__64k__r1 --out demo/replay.html

Two or three run directories of the same task, one per arm (A, T, TS). A step slider moves through all of them:
the context-size trace (with the trigger line), the command the agent ran at that step, and what each arm carried
forward after its latest compaction (A: the generic summary text; T: the project state's requirements with status,
decisions and open work; TS: both). A summary call that returned a command instead of a summary is flagged
(`analysis/summary_quality.py`). The caption's overall numbers come from analysis/main.json and analysis/ts.json.
Everything comes from traj.json / calls.jsonl / events.jsonl / result.json; works offline.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summary_quality import classify  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SESSION = {"main": "main study", "ts": "follow-up session (TS)", "e": "follow-up session (E)"}


def arm_means(d: Path, arm: str, task: str) -> dict:
    """This arm's mean tests passed on this task (its 3 runs) and over all tasks, in the same phase as the run."""
    frac = lambda p: json.loads(p.read_text()).get("frac") or 0.0  # noqa: E731
    task_runs = sorted(d.parent.glob(f"{task}__{arm}__64k__r*/result.json"))
    all_runs = sorted(d.parent.glob(f"*__{arm}__64k__r*/result.json"))
    overall = sum(frac(p) for p in all_runs) / len(all_runs)
    pj = {"main": "main.json", "ts": "ts.json"}.get(d.parent.name)
    if pj:  # must match the phase's analysis output (docs/FACTS.md)
        ref = json.loads((ROOT / "analysis" / pj).read_text())["overall"][arm]["mean_frac"]
        assert abs(ref - overall) < 1e-9, (pj, arm, ref, overall)
    return {"task_mean": sum(frac(p) for p in task_runs) / len(task_runs), "task_n": len(task_runs),
            "overall": overall, "overall_n": len(all_runs),
            "overall_tasks": len({p.parent.name.split("__")[0] for p in all_runs})}


def load_run(d: Path) -> dict:
    res = json.loads((d / "result.json").read_text())
    calls = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines()]
    calls = [c for c in calls if c["kind"] == "agent"]
    events = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines()] \
        if (d / "events.jsonl").exists() else []
    msgs = json.loads((d / "traj.json").read_text())["messages"]
    steps, step = [], 0
    for m in msgs:
        if m.get("role") == "assistant":
            step += 1
            acts = (m.get("extra") or {}).get("actions", [])
            steps.append({"cmd": "\n".join(a.get("command", "") for a in acts)[:600], "out": ""})
        elif m.get("role") == "tool" and steps:
            out = (m.get("extra") or {}).get("raw_output") or ""
            steps[-1]["out"] = (out if isinstance(out, str) else str(out))[:400]
    ctx = {c["step"]: c["counted_input"] for c in calls}
    means = arm_means(d, res["arm"], res["task"])
    comps = []
    for e in events:
        if e["event"] != "compaction":
            continue
        art: dict = {}
        if "summary" in e:
            art["summary"] = e.get("summary") or "(summary call failed)"
            art["no_summary"] = classify(e.get("summary")) in ("no_summary", "empty")
        if "state_after" in e:
            try:
                st = json.loads(e.get("state_after") or "{}")
            except json.JSONDecodeError:
                st = {}
            art["state"] = {"requirements": st.get("requirements", []), "decisions": st.get("decisions", []),
                            "open_work": st.get("open_work", []), "files": e.get("files"), "last_test": e.get("last_test")}
        comps.append({"step": e["step"], "before": e["counted_before"], "after": e["counted_after"], "art": art})
    return {"arm": res["arm"], "task": res["task"], "passed": res.get("passed"),
            "declared": res.get("declared_tests"), "frac": res.get("frac"), "exit": res.get("exit_status"),
            "session": SESSION.get(d.parent.name, d.parent.name), **means,
            "trigger": res.get("trigger_tokens", 48000), "ctx": [ctx.get(i + 1) for i in range(len(steps))],
            "steps": steps, "comps": comps}


def caption_numbers() -> dict:
    main = json.loads((ROOT / "analysis" / "main.json").read_text())["overall"]
    ts = json.loads((ROOT / "analysis" / "ts.json").read_text())["contrasts"]["TS-A"]
    sq = json.loads((ROOT / "analysis" / "summary_quality.json").read_text())
    rate = lambda k: f"{round(100 * sq[k]['no_summary'] / sq[k]['calls'])}%"  # noqa: E731
    return {"A": f"{100 * main['A']['mean_frac']:.1f}%", "T": f"{100 * main['T']['mean_frac']:.1f}%",
            "TSA": f"{100 * ts['mean']:+.1f}".replace("-", "−"),
            "noSum": f"{rate('main/A')} of A's summary calls in the main study did this, and {rate('ts/TS')} of TS's"}


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Context Replay</title>
<style>
:root{--ink:#1E2126;--muted:#646A72;--hair:#E6E8EC;--crimson:#8C1515;--gray:#3B4147;--blue:#2B6CB0;--warn:#8A5A00;--warnbg:#FFF4DC;--bg:#fff;--panel:#F6F7F9}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--ink:#E8EAED;--muted:#A0A6AE;--hair:#30343A;--crimson:#E0565B;--gray:#B9BEC6;--blue:#7DB4EA;--warn:#F2C46B;--warnbg:#3A2F17;--bg:#16181B;--panel:#1E2125}}
:root[data-theme="dark"]{--ink:#E8EAED;--muted:#A0A6AE;--hair:#30343A;--crimson:#E0565B;--gray:#B9BEC6;--blue:#7DB4EA;--warn:#F2C46B;--warnbg:#3A2F17;--bg:#16181B;--panel:#1E2125}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 "Open Sans","Helvetica Neue",Arial,sans-serif}
main{max-width:1500px;margin:0 auto;padding:16px}
h1{font-size:22px;margin:4px 0 2px}.sub{color:var(--muted);margin-bottom:12px;max-width:1100px}
.ctrl{display:flex;gap:12px;align-items:center;margin:10px 0;flex-wrap:wrap}
input[type=range]{flex:1;min-width:200px;accent-color:var(--crimson)}
button{font:inherit;padding:4px 12px;border:1px solid var(--hair);background:var(--panel);color:var(--ink);border-radius:6px;cursor:pointer}
.grid{display:grid;grid-template-columns:1fr;gap:16px}
@media (min-width:900px){.grid.n2{grid-template-columns:1fr 1fr}.grid.n3{grid-template-columns:1fr 1fr 1fr}}
.col{background:var(--panel);border-radius:10px;padding:12px;min-width:0}
.col h2{font-size:17px;margin:0 0 4px}.A h2{color:var(--gray)}.T h2{color:var(--crimson)}.TS h2{color:var(--blue)}
.meta{color:var(--muted);font-size:13px;margin-bottom:6px}
.scores{display:flex;gap:6px;flex-wrap:wrap;margin:4px 0 8px}
.scores span{background:var(--bg);border:1px solid var(--hair);border-radius:6px;padding:2px 8px;font-size:12px;color:var(--muted)}
.scores b{color:var(--ink);font-size:14px}
.warn{color:var(--warn);background:var(--warnbg);border-radius:6px;padding:4px 8px;font-size:12px;margin:4px 0}
pre{white-space:pre-wrap;word-break:break-word;background:var(--bg);border:1px solid var(--hair);border-radius:6px;padding:8px;font-size:12px;max-height:150px;overflow:auto;margin:4px 0}
.art{font-size:13px;max-height:420px;overflow:auto;border-top:1px solid var(--hair);padding-top:6px;margin-top:6px}
.req{display:flex;gap:6px;margin:2px 0}.st{font-size:11px;padding:0 6px;border-radius:8px;border:1px solid var(--hair);white-space:nowrap;height:fit-content}
.st.verified,.st.done{background:var(--crimson);color:#fff;border-color:var(--crimson)}.st.partial{border-color:var(--crimson);color:var(--crimson)}
svg{width:100%;height:auto;display:block}.lbl{font-size:11px;fill:var(--muted)}
</style></head><body><main>
<h1>What survives a compaction? <span style="color:var(--muted);font-weight:400">— __TASK__</span></h1>
<div class="sub">Same task, model and 64k budget. The harness treats every arm the same way until the first compaction at 48k tokens
(the runs already differ because sampling is random). From then on <b style="color:var(--gray)">A</b> keeps a generic summary,
<b style="color:var(--crimson)">T</b> a structured project state, and <b style="color:var(--blue)">TS</b> both.
One run per arm (run 1 of 3), so one task's scores say little: over 14 tasks × 3 runs, A passed __A__ and T __T__ of the
tests (main study), and TS − A was __TSA__ pp (follow-up, not significant).</div>
<div class="ctrl"><button id="play">▶ play</button><input id="s" type="range" min="1" value="1"><span id="lab"></span></div>
<svg id="chart" viewBox="0 0 1000 230" role="img" aria-label="Request size in tokens per agent step for each run"></svg>
<div class="grid" id="grid"></div>
</main><script>
const R = __DATA__;
const NOSUM = "__NOSUM__";
const ORDER = ["A","T","TS"];
const STY = {A:{v:"--gray",dash:"6 4",w:1.8,name:"A · generic summary"},
             T:{v:"--crimson",dash:"",w:2.5,name:"T · project state"},
             TS:{v:"--blue",dash:"10 3 2 3",w:2.2,name:"TS · state + summary"}};
const runs = {}; for (const r of R) runs[r.arm] = r;
const arms = ORDER.filter(k => runs[k]);
const grid = document.getElementById("grid"); grid.className = `grid n${arms.length}`;
grid.innerHTML = arms.map(k => `<div class="col ${k}" id="c${k}"></div>`).join("");
const maxStep = Math.max(...R.map(r=>r.steps.length)); const trig = R[0].trigger;
const s = document.getElementById("s"); s.max = maxStep;
const pct = v => (100*(v||0)).toFixed(1)+"%";
const esc = t => String(t ?? "").replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
function chart(step){
  const W=1000,H=230,L=50,B=195,T=22, ymax=Math.max(trig*1.25, ...R.flatMap(r=>r.ctx.filter(Boolean)));
  const x=i=>L+(W-L-10)*(i-1)/Math.max(maxStep-1,1), y=v=>B-(B-T)*v/ymax;
  const css = getComputedStyle(document.documentElement), c = v => css.getPropertyValue(v);
  let g=`<line x1="${L}" x2="${W-10}" y1="${y(trig)}" y2="${y(trig)}" stroke="${c('--ink')}" stroke-width="1"/>
         <text class="lbl" x="${L+4}" y="${y(trig)-4}">trigger ${trig/1000}k</text>
         <text class="lbl" x="${L-6}" y="${B}" text-anchor="end">0</text><text class="lbl" x="${L-6}" y="${y(trig)+4}" text-anchor="end">${trig/1000}k</text>
         <text class="lbl" x="${L}" y="12">request size (tokens)</text>
         <text class="lbl" x="${(W+L)/2}" y="${H-4}" text-anchor="middle">agent step</text>`;
  arms.forEach((k,j) => {
    const st=STY[k], lx=W-10-(arms.length-j)*175;
    g+=`<line x1="${lx}" x2="${lx+28}" y1="8" y2="8" stroke="${c(st.v)}" stroke-width="${st.w}" stroke-dasharray="${st.dash}"/>
        <text class="lbl" x="${lx+34}" y="12">${st.name}</text>`;
  });
  for (const k of arms){
    const r=runs[k], st=STY[k], col=c(st.v);
    const pts=r.ctx.map((v,i)=>v?`${x(i+1)},${y(v)}`:null).filter(Boolean).join(" ");
    g+=`<polyline points="${pts}" fill="none" stroke="${col}" stroke-width="${st.w}" stroke-dasharray="${st.dash}"/>`;
    const v=r.ctx[Math.min(step,r.ctx.length)-1]; if(v) g+=`<circle cx="${x(Math.min(step,r.ctx.length))}" cy="${y(v)}" r="5" fill="${col}"/>`;
  }
  g+=`<line x1="${x(step)}" x2="${x(step)}" y1="${T}" y2="${B}" stroke="${c('--muted')}" stroke-dasharray="2 3"/>`;
  document.getElementById("chart").innerHTML=g;
}
function stateHTML(a){
  const reqs=(a.requirements||[]).map(q=>`<div class="req"><span class="st ${esc(q.status)}">${esc(q.status)}</span><span>${esc(q.id)}: ${esc(q.text)}</span></div>`).join("");
  const list=(t,xs)=>xs&&xs.length?`<div class="meta" style="margin-top:6px">${t}</div>`+xs.map(d=>`<div>• ${esc(d)}</div>`).join(""):"";
  return `<div class="meta">Requirements from start.md</div>${reqs}${list("Decisions",a.decisions)}${list("Open work",a.open_work)}
    <div class="meta" style="margin-top:6px">Harness-measured: ${a.files??0} files; last pytest: ${esc(a.last_test||"none yet")}</div>`;
}
function artHTML(c){
  if(!c) return `<div class="art meta">No compaction yet: the full history is still in the request.</div>`;
  const a=c.art, both = a.summary!==undefined && a.state;
  let h=`<div class="meta">Compaction at step ${c.step}: ${(c.before/1000).toFixed(1)}k → ${(c.after/1000).toFixed(1)}k tokens</div>`;
  if(a.summary!==undefined){
    if(both) h+=`<div class="meta">Summary</div>`;
    if(a.no_summary) h+=`<div class="warn">The summary call returned a command instead of a summary, and this text was carried forward as the summary.
      Found after the study: ${NOSUM} (docs/summary_quality.md).</div>`;
    h+=`<pre style="max-height:${both?160:320}px">${esc(a.summary)}</pre>`;
  }
  if(a.state) h+=(both?`<div class="meta" style="margin-top:6px">Project state</div>`:"")+stateHTML(a.state);
  return `<div class="art">${h}</div>`;
}
function col(k, step){
  const r=runs[k];
  const i=Math.min(step, r.steps.length)-1, st=r.steps[i]||{};
  const done = step>r.steps.length ? ` — run ended (${esc(r.exit)})` : "";
  const c=[...r.comps].filter(c=>c.step<=step).pop();
  return `<h2>${STY[k].name}</h2>
   <div class="meta">${esc(r.session)} · ${r.steps.length} steps · ${r.comps.length} compactions${done}</div>
   <div class="scores" title="mean share of the official tests passed">
     <span><b>${pct(r.overall)}</b> all ${r.overall_tasks} tasks (${r.overall_n} runs)</span>
     <span><b>${pct(r.task_mean)}</b> ${esc(r.task)}, ${r.task_n} runs</span>
     <span><b>${pct(r.frac)}</b> this run (${r.passed}/${r.declared} tests)</span></div>
   <div class="meta">step ${i+1} command</div><pre>${esc(st.cmd)}</pre>${artHTML(c)}`;
}
function render(){ const step=+s.value; document.getElementById("lab").textContent=`step ${step} / ${maxStep}`; chart(step);
  for (const k of arms) document.getElementById("c"+k).innerHTML=col(k,step); }
s.oninput=render; let timer=null;
document.getElementById("play").onclick=()=>{ if(timer){clearInterval(timer);timer=null;return;}
  timer=setInterval(()=>{ if(+s.value>=maxStep){clearInterval(timer);timer=null;return;} s.value=+s.value+1; render(); }, 250); };
render();
</script></body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path, help="2 or 3 run dirs of the same task: A, T and optionally TS")
    ap.add_argument("--out", type=Path, default=Path("demo/replay.html"))
    args = ap.parse_args()
    data = [load_run(d) for d in args.runs]
    arms = [r["arm"] for r in data]
    if not 2 <= len(data) <= 3 or len(set(arms)) != len(arms) or not set(arms) <= {"A", "T", "TS"} \
            or len({r["task"] for r in data}) != 1:
        ap.error(f"need 2-3 runs of one task with distinct arms from A/T/TS, got {arms}")
    cap = caption_numbers()
    page = PAGE.replace("__TASK__", html.escape(data[0]["task"])).replace("__A__", cap["A"]).replace(
        "__TSA__", cap["TSA"]).replace("__T__", cap["T"]).replace("__NOSUM__", cap["noSum"])
    page = page.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))  # last: run text is never rewritten
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page)
    print(f"wrote {args.out} ({args.out.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
