"""Figures for the poster and the blog, from results/ only (raw data -> figure; no hand-entered numbers).

  .venv/bin/python analysis/figs.py --phase results/main --trace-task jsonlines --out figs/

Writes SVG (blog) and PNG at 200 dpi (poster) for each figure:
  context_trace   counted input tokens per step, one run per arm (the mechanism at work)
  pass_by_task    mean test-pass % per task and arm (dots), arm means
  paired_diffs    paired differences with 95% bootstrap CIs (forest plot)
  pressure        T−B1 and T−A on the low/high context-pressure halves
  cost            input tokens and wall minutes per run, by arm
Grayscale-safe: arms differ by marker shape and line style as well as shade; T is the accent color.
--style course (default, the blog): Open Sans, crimson accent. --style apple (the poster): Inter, blue
accent, neutral grays, transparent background.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
matplotlib.rcParams["svg.hashsalt"] = "cs2680"  # deterministic SVG ids: regenerated figures diff clean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import load, summarize  # noqa: E402

ACCENT, INK, MUTED, HAIR = "#8C1515", "#1E2126", "#646A72", "#E6E8EC"  # course style (blog)
TRANSPARENT = False  # --style apple: no figure background (the poster cards show through)
FS = 1.0  # text scale (set by --font-scale; 1.6 for the poster): figure size is divided by it,
          # so at the same printed width the text comes out FS times larger
ARM_STYLE = {  # color, marker, linestyle, label
    "B1": ("#B9BEC6", "o", ":", "B1 unmodified"),
    "B2": ("#7D838B", "s", "--", "B2 truncate"),
    "A": ("#3B4147", "^", "-.", "A generic summary"),
    "T": (ACCENT, "D", "-", "T project state"),
    "TS": ("#C46A6A", "P", (0, (5, 1)), "TS state + summary"),
    "E": ("#6A8F5A", "X", (0, (1, 1)), "E stub old writes"),
}
plt.rcParams.update({
    "font.family": ["Open Sans", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": HAIR, "grid.linewidth": 0.8, "legend.frameon": False,
})


def _fs(w: float, h: float) -> tuple[float, float]:
    return (w / FS, h / FS)


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    kw = {"bbox_inches": "tight", "transparent": TRANSPARENT}
    fig.savefig(out / f"{name}.svg", metadata={"Date": None}, **kw)
    fig.savefig(out / f"{name}.png", dpi=200, **kw)
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None}, **kw)
    plt.close(fig)


def context_trace(phase: Path, task: str, out: Path, rep: int = 1, budget: str = "64k") -> None:
    fig, ax = plt.subplots(figsize=_fs(7.2, 3.6))
    trigger = None
    for arm, (color, marker, ls, label) in ARM_STYLE.items():
        d = phase / f"{task}__{arm}__{budget}__r{rep}"
        if not (d / "calls.jsonl").exists():
            continue
        rows = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines()]
        rows = [r for r in rows if r["kind"] == "agent"]
        res = json.loads((d / "result.json").read_text())
        trigger = res.get("trigger_tokens", 48_000)
        xs = [r["step"] for r in rows]
        ys = [r["counted_input"] / 1000 for r in rows]
        ax.plot(xs, ys, ls=ls, color=color, lw=2 if arm == "T" else 1.5, label=label)
        if xs:
            ax.plot(xs[-1], ys[-1], marker=marker, color=color, ms=6)
        if arm == "T":
            full = [r["full_history_tokens_est"] / 1000 for r in rows]
            ax.plot(xs, full, color=ACCENT, lw=0.8, alpha=0.5, ls=(0, (1, 2)),
                    label="T uncompressed history (est.)")
            t_full_end = (xs[-1], full[-1]) if xs else None
    if trigger:
        top = 1.5 * trigger / 1000
        ax.set_ylim(0, top)
        if "t_full_end" in locals() and t_full_end and t_full_end[1] > top:
            ax.annotate(f"uncompressed: {t_full_end[1]:.0f}k by step {t_full_end[0]}",
                        xy=(t_full_end[0], top), xytext=(t_full_end[0], top * 0.93), fontsize=8.5,
                        color=ACCENT, ha="right", va="top")
        ax.axhline(trigger / 1000, color=INK, lw=0.8)
        ax.text(1, trigger / 1000 + 1, f"compaction trigger {trigger // 1000}k", fontsize=9, color=INK)
    ax.set_xlabel("agent step")
    ax.set_ylabel("request size (k tokens)")
    ax.set_title(f"Context per request on {task} (64k budget, rep {rep})", fontsize=12, color=INK, loc="left")
    ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3)
    save(fig, out, "context_trace")


def pass_by_task(s: dict, out: Path) -> None:
    tasks = sorted(s["tasks"], key=lambda t: (["Easy", "Medium", "Hard"].index(s["per_task"][t]["tier"])
                                              if s["per_task"][t]["tier"] in ("Easy", "Medium", "Hard") else 9, t))
    fig, ax = plt.subplots(figsize=_fs(7.2, 0.38 * len(tasks) + 1.4))
    for i, arm in enumerate(s["arms"]):
        color, marker, _, label = ARM_STYLE[arm]
        ys = [len(tasks) - 1 - j + (i - 1.5) * 0.12 for j in range(len(tasks))]
        xs = [100 * (s["per_task"][t][arm]["frac"] if arm in s["per_task"][t] else float("nan")) for t in tasks]
        ax.scatter(xs, ys, marker=marker, color=color, s=34, label=label, zorder=3,
                   edgecolors=INK if arm == "B1" else "none", linewidths=0.4)
    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels([f"{t} ({s['per_task'][t]['tier'][0]})" for t in reversed(tasks)], fontsize=9)
    ax.set_xlabel("official tests passed (%; mean over runs)")
    ax.set_xlim(-2, 102)
    ax.legend(fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, out, "pass_by_task")


def paired_diffs(s: dict, out: Path) -> None:
    items = [(k, v) for k, v in s["pairs"].items() if v["tasks"]]
    fig, ax = plt.subplots(figsize=_fs(6.4, 0.5 * len(items) + 1.0))
    for i, (k, v) in enumerate(reversed(items)):
        color = ACCENT if k.startswith("T-") else MUTED
        ax.plot([100 * v["ci95"][0], 100 * v["ci95"][1]], [i, i], color=color, lw=2)
        ax.plot(100 * v["mean"], i, "o", color=color, ms=7)
        ax.text(100 * v["ci95"][1] + 0.6, i, f"{100 * v['mean']:+.1f} pp", va="center", fontsize=9, color=INK)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([k.replace("-", " − ") for k, _ in reversed(items)])
    ax.set_xlabel("difference in mean test-pass % (paired by task; 95% bootstrap CI)")
    save(fig, out, "paired_diffs")


def pressure(s: dict, out: Path) -> None:
    p = s.get("pressure") or {}
    comps = [c for c in ("T-B1", "T-A", "T-B2") if f"{c}:high" in p]
    if not comps:
        return
    fig, ax = plt.subplots(figsize=_fs(6.0, 3.0))
    for i, c in enumerate(comps):
        for j, grp in enumerate(("low", "high")):
            v = p[f"{c}:{grp}"]
            y = i + (0.18 if grp == "high" else -0.18)
            color = ACCENT if grp == "high" else MUTED
            ax.plot([100 * v["ci95"][0], 100 * v["ci95"][1]], [y, y], color=color, lw=2)
            ax.plot(100 * v["mean"], y, "D" if grp == "high" else "o", color=color, ms=6,
                    label=f"{grp} pressure" if i == 0 else None)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(comps)))
    ax.set_yticklabels([c.replace("-", " − ") for c in comps])
    ax.set_xlabel("difference in mean test-pass % (95% bootstrap CI)")
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    save(fig, out, "pressure")


def cost(rows: list[dict], out: Path) -> None:
    arms = [a for a in ARM_STYLE if any(r["arm"] == a for r in rows)]
    fig, axes = plt.subplots(1, 2, figsize=_fs(7.2, 2.8))
    for ax, key, scale, label in ((axes[0], "input_tokens", 1e6, "input tokens per run (M)"),
                                  (axes[1], "wall_seconds", 60, "wall time per run (min)")):
        for i, a in enumerate(arms):
            vals = [(r.get(key) or 0) / scale for r in rows if r["arm"] == a]
            color, marker, _, _ = ARM_STYLE[a]
            ax.bar(i, sum(vals) / len(vals), color=color, edgecolor=INK, linewidth=0.4,
                   hatch={"B1": "", "B2": "//", "A": "..", "T": ""}.get(a, "xx"))
            ax.scatter([i] * len(vals), vals, marker=marker, color=INK, s=8, zorder=3, alpha=0.6)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(arms)
        ax.set_ylabel(label)
    fig.subplots_adjust(wspace=0.2 * FS ** 2)  # default 0.2 at FS=1; more room for scaled-up labels
    save(fig, out, "cost")


def use_apple_style() -> None:
    """Inter (from the TeX Live inter package if present), blue accent, neutral grays, no background."""
    import subprocess
    from matplotlib import font_manager
    global ACCENT, INK, MUTED, HAIR, TRANSPARENT
    ACCENT, INK, MUTED, HAIR, TRANSPARENT = "#0071E3", "#1D1D1F", "#6E6E73", "#D2D2D7", True
    ARM_STYLE.update({"B1": ("#C7C7CC", "o", ":", "B1 unmodified"), "B2": ("#8E8E93", "s", "--", "B2 truncate"),
                      "A": ("#3A3A3C", "^", "-.", "A generic summary"), "T": (ACCENT, "D", "-", "T project state"),
                      "TS": ("#5856D6", "P", (0, (5, 1)), "TS state + summary"),
                      "E": ("#34C759", "X", (0, (1, 1)), "E stub old writes")})
    try:
        reg = subprocess.run(["kpsewhich", "Inter-Regular.otf"], capture_output=True, text=True).stdout.strip()
    except OSError:
        reg = ""
    if reg:
        for f in Path(reg).parent.glob("Inter-*.otf"):
            font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "font.family": ["Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "grid.color": HAIR, "axes.facecolor": "none", "figure.facecolor": "none", "text.color": INK,
    })


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=Path, required=True)
    ap.add_argument("--trace-task", default=None)
    ap.add_argument("--trace-rep", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("figs"))
    ap.add_argument("--font-scale", type=float, default=1.0)
    ap.add_argument("--style", choices=("course", "apple"), default="course")
    args = ap.parse_args()
    if args.style == "apple":
        use_apple_style()
    global FS
    FS = args.font_scale
    plt.rcParams.update({"font.size": 11})
    rows = load(args.phase)
    if args.trace_task:
        context_trace(args.phase, args.trace_task, args.out, args.trace_rep)
    if rows:
        s = summarize(rows)
        pass_by_task(s, args.out)
        paired_diffs(s, args.out)
        pressure(s, args.out)
        cost(rows, args.out)
    print(f"figures in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
