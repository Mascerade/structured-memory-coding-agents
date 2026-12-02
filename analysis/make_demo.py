"""Build the poster demo: a self-contained HTML replay of one task's A and T runs, side by side.

  python3 analysis/make_demo.py results/main/jsonlines__A__64k__r1 results/main/jsonlines__T__64k__r1 \
      --out demo/replay.html

A step slider moves through both runs: the context-size trace (with the trigger line), the command
the agent ran at that step, and what each arm carried forward after its latest compaction (A: the
generic summary text; T: the project state's requirements with status, decisions and open work).
Everything comes from traj.json / calls.jsonl / events.jsonl / result.json; works offline.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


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
    comps = []
    for e in events:
        if e["event"] != "compaction":
            continue
        if "summary" in e:
            art = {"kind": "summary", "text": e.get("summary") or "(summary call failed)"}
        else:
            try:
                st = json.loads(e.get("state_after") or "{}")
            except json.JSONDecodeError:
                st = {}
            art = {"kind": "state", "requirements": st.get("requirements", []),
                   "decisions": st.get("decisions", []), "open_work": st.get("open_work", []),
                   "files": e.get("files"), "last_test": e.get("last_test")}
        comps.append({"step": e["step"], "before": e["counted_before"], "after": e["counted_after"], "art": art})
    return {"arm": res["arm"], "task": res["task"], "passed": res.get("passed"),
            "declared": res.get("declared_tests"), "frac": res.get("frac"), "exit": res.get("exit_status"),
            "trigger": res.get("trigger_tokens", 48000), "ctx": [ctx.get(i + 1) for i in range(len(steps))],
            "steps": steps, "comps": comps}


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Context Replay</title>
<style>
:root{--ink:#1E2126;--muted:#646A72;--hair:#E6E8EC;--crimson:#8C1515;--gray:#3B4147;--bg:#fff;--panel:#F6F7F9}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--ink:#E8EAED;--muted:#A0A6AE;--hair:#30343A;--crimson:#E0565B;--gray:#B9BEC6;--bg:#16181B;--panel:#1E2125}}
:root[data-theme="dark"]{--ink:#E8EAED;--muted:#A0A6AE;--hair:#30343A;--crimson:#E0565B;--gray:#B9BEC6;--bg:#16181B;--panel:#1E2125}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 "Open Sans","Helvetica Neue",Arial,sans-serif}
main{max-width:1200px;margin:0 auto;padding:16px}
h1{font-size:22px;margin:4px 0 2px}.sub{color:var(--muted);margin-bottom:12px}
.ctrl{display:flex;gap:12px;align-items:center;margin:10px 0;flex-wrap:wrap}
input[type=range]{flex:1;min-width:200px;accent-color:var(--crimson)}
button{font:inherit;padding:4px 12px;border:1px solid var(--hair);background:var(--panel);color:var(--ink);border-radius:6px;cursor:pointer}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media (max-width:800px){.grid{grid-template-columns:1fr}}
.col{background:var(--panel);border-radius:10px;padding:12px;min-width:0}
.col h2{font-size:17px;margin:0 0 4px}.A h2{color:var(--gray)}.T h2{color:var(--crimson)}
.meta{color:var(--muted);font-size:13px;margin-bottom:6px}
pre{white-space:pre-wrap;word-break:break-word;background:var(--bg);border:1px solid var(--hair);border-radius:6px;padding:8px;font-size:12px;max-height:150px;overflow:auto;margin:4px 0}
.art{font-size:13px;max-height:360px;overflow:auto;border-top:1px solid var(--hair);padding-top:6px;margin-top:6px}
.req{display:flex;gap:6px;margin:2px 0}.st{font-size:11px;padding:0 6px;border-radius:8px;border:1px solid var(--hair);white-space:nowrap;height:fit-content}
.st.verified,.st.done{background:var(--crimson);color:#fff;border-color:var(--crimson)}.st.partial{border-color:var(--crimson);color:var(--crimson)}
svg{width:100%;height:auto;display:block}.lbl{font-size:11px;fill:var(--muted)}
</style></head><body><main>
<h1>What survives a compaction? <span style="color:var(--muted);font-weight:400">— __TASK__</span></h1>
<div class="sub">Same task, model and 64k budget. The harness treats both arms the same way until the first compaction at 48k tokens
(the runs already differ because sampling is random); from then on <b>A</b> keeps a generic summary and
<b style="color:var(--crimson)">T</b> keeps a structured project state.</div>
<div class="ctrl"><button id="play">▶ play</button><input id="s" type="range" min="1" value="1"><span id="lab"></span></div>
<svg id="chart" viewBox="0 0 1000 220" role="img" aria-label="Request size per step for both runs"></svg>
<div class="grid"><div class="col A" id="cA"></div><div class="col T" id="cT"></div></div>
</main><script>
const R = __DATA__;
const runs = {A: R.find(r=>r.arm==="A"), T: R.find(r=>r.arm==="T")};
const maxStep = Math.max(...R.map(r=>r.steps.length)); const trig = R[0].trigger;
const s = document.getElementById("s"); s.max = maxStep;
const esc = t => String(t ?? "").replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
function chart(step){
  const W=1000,H=220,L=50,B=190,T=10, ymax=Math.max(trig*1.25, ...R.flatMap(r=>r.ctx.filter(Boolean)));
  const x=i=>L+(W-L-10)*(i-1)/Math.max(maxStep-1,1), y=v=>B-(B-T)*v/ymax;
  const css = getComputedStyle(document.documentElement);
  let g=`<line x1="${L}" x2="${W-10}" y1="${y(trig)}" y2="${y(trig)}" stroke="${css.getPropertyValue('--ink')}" stroke-width="1"/>
         <text class="lbl" x="${L+4}" y="${y(trig)-4}">trigger ${trig/1000}k</text>
         <text class="lbl" x="${L-6}" y="${B}" text-anchor="end">0</text><text class="lbl" x="${L-6}" y="${y(trig)+4}" text-anchor="end">${trig/1000}k</text>
         <text class="lbl" x="${(W+L)/2}" y="${H-4}" text-anchor="middle">agent step</text>`;
  for (const [k,col,dash] of [["A",css.getPropertyValue('--gray'),"6 4"],["T",css.getPropertyValue('--crimson'),""]]){
    const r=runs[k]; if(!r) continue;
    const pts=r.ctx.map((v,i)=>v?`${x(i+1)},${y(v)}`:null).filter(Boolean).join(" ");
    g+=`<polyline points="${pts}" fill="none" stroke="${col}" stroke-width="${k==='T'?2.5:1.8}" stroke-dasharray="${dash}"/>`;
    const v=r.ctx[Math.min(step,r.ctx.length)-1]; if(v) g+=`<circle cx="${x(Math.min(step,r.ctx.length))}" cy="${y(v)}" r="5" fill="${col}"/>`;
  }
  g+=`<line x1="${x(step)}" x2="${x(step)}" y1="${T}" y2="${B}" stroke="${css.getPropertyValue('--muted')}" stroke-dasharray="2 3"/>`;
  document.getElementById("chart").innerHTML=g;
}
function artHTML(c){
  if(!c) return `<div class="art meta">No compaction yet: the full history is still in the request.</div>`;
  const a=c.art, head=`<div class="meta">Compaction at step ${c.step}: ${(c.before/1000).toFixed(1)}k → ${(c.after/1000).toFixed(1)}k tokens</div>`;
  if(a.kind==="summary") return `<div class="art">${head}<pre style="max-height:320px">${esc(a.text)}</pre></div>`;
  const reqs=(a.requirements||[]).map(q=>`<div class="req"><span class="st ${esc(q.status)}">${esc(q.status)}</span><span>${esc(q.id)}: ${esc(q.text)}</span></div>`).join("");
  const list=(t,xs)=>xs&&xs.length?`<div class="meta" style="margin-top:6px">${t}</div>`+xs.map(d=>`<div>• ${esc(d)}</div>`).join(""):"";
  return `<div class="art">${head}<div class="meta">Requirements from start.md</div>${reqs}${list("Decisions",a.decisions)}${list("Open work",a.open_work)}
    <div class="meta" style="margin-top:6px">Harness-measured: ${a.files??0} files; last pytest: ${esc(a.last_test||"none yet")}</div></div>`;
}
function col(k, step){
  const r=runs[k]; if(!r) return "";
  const i=Math.min(step, r.steps.length)-1, st=r.steps[i]||{};
  const done = step>r.steps.length ? ` — run ended (${esc(r.exit)})` : "";
  const c=[...r.comps].filter(c=>c.step<=step).pop();
  return `<h2>${k==="A"?"A · generic summary":"T · project state"}</h2>
   <div class="meta">final score ${r.passed}/${r.declared} tests (${Math.round(100*(r.frac||0))}%) · ${r.steps.length} steps · ${r.comps.length} compactions${done}</div>
   <div class="meta">step ${i+1} command</div><pre>${esc(st.cmd)}</pre>${artHTML(c)}`;
}
function render(){ const step=+s.value; document.getElementById("lab").textContent=`step ${step} / ${maxStep}`; chart(step);
  document.getElementById("cA").innerHTML=col("A",step); document.getElementById("cT").innerHTML=col("T",step); }
s.oninput=render; let timer=null;
document.getElementById("play").onclick=()=>{ if(timer){clearInterval(timer);timer=null;return;}
  timer=setInterval(()=>{ if(+s.value>=maxStep){clearInterval(timer);timer=null;return;} s.value=+s.value+1; render(); }, 250); };
render();
</script></body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs=2, type=Path, help="the A run dir and the T run dir (same task)")
    ap.add_argument("--out", type=Path, default=Path("demo/replay.html"))
    args = ap.parse_args()
    data = [load_run(d) for d in args.runs]
    page = PAGE.replace("__DATA__", json.dumps(data).replace("</", "<\\/")).replace(
        "__TASK__", html.escape(data[0]["task"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page)
    print(f"wrote {args.out} ({args.out.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
