"""Replay of logged main-phase histories (A, T, B2) under arm E, used to pick E's threshold before any E run.

  python3 analysis/replay_e.py      (needs analysis/msg_tokens.json.gz from analysis/context_composition.py)

At each trigger: stub write bodies older than the ~12k-token tail (placeholder ~40 tokens); if the request is then
<= low x trigger, continue; otherwise summarize as A (tail kept, ~700-token summary). An upper bound: a live agent
would re-read stubbed files. Writes are the heredoc file writes counted by context_composition.py.
"""
import gzip, json, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from context_composition import CACHE, overhead_fit, msg_total
data = json.load(gzip.open(CACHE, "rt"))
oh = overhead_fit(data)["per_message"]
STUB, ART, TRIG, TAIL = 40, 700, 48_000, 12_000

def sim(run, low, mode):
    fixed = run["calls"][0]["counted_input"]
    hist = [m for m in run["msgs"][2:] if m["r"] in ("assistant", "tool")]
    steps = sum(1 for m in hist if m["r"] == "assistant")
    ts, elided, art = 0, set(), 0
    n_el = n_sum = 0; first_sum = None; first_trig = None; sizes = []
    def tok(i):
        m = hist[i]
        if m["r"] == "assistant" and i in elided and m["write"]:
            return msg_total(m) - m["write"] + STUB + oh
        return msg_total(m) + oh
    for k in range(1, steps + 1):
        end = 2 * (k - 1)
        size = lambda: fixed + art + sum(tok(i) for i in range(ts, end))
        s = size()
        if s >= TRIG:
            first_trig = first_trig or k
            # tail boundary: assistant indices, from the end back until > TAIL
            b, tot = end, 0
            for i in range(end - 1, ts - 1, -1):
                tot += tok(i)
                if tot > TAIL: break
                if hist[i]["r"] == "assistant": b = i
            if mode == "E":
                new = {i for i in range(ts, b) if hist[i]["r"] == "assistant" and hist[i]["write"]} - elided
                elided |= new
                s = size()
                if new and s <= low * TRIG:
                    n_el += 1; sizes.append(s); continue
            n_sum += 1; first_sum = first_sum or k
            ts, art = b, ART
            s = size()
        sizes.append(s)
    return dict(n_el=n_el, n_sum=n_sum, first_sum=first_sum, first_trig=first_trig, mean_size=st.fmean(sizes) if sizes else 0, steps=steps)

runs = [r for r in data["runs"].values() if r["phase"] == "main" and r["arm"] in ("A", "T", "B2") and r["calls"]]
for mode, low in [("A", None), ("E", 0.6), ("E", 0.7), ("E", 0.75), ("E", 0.8), ("E", 0.9)]:
    rs = [sim(r, low or 0, mode) for r in runs]
    fs = [x["first_sum"] for x in rs if x["first_sum"]]
    print(f"{mode} low={low}: summaries/run {st.fmean(x['n_sum'] for x in rs):.2f}  elisions/run {st.fmean(x['n_el'] for x in rs):.2f}  "
          f"first summary median step {st.median(fs) if fs else None} (never {sum(1 for x in rs if not x['first_sum'])}/{len(rs)})  mean request {st.fmean(x['mean_size'] for x in rs):,.0f}")
