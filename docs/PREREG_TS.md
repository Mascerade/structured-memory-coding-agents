# Pre-registration addendum: TS (project state + summary), exploratory

**Status: frozen** by the commit that made this line (Dec 2, before any TS run; `git log -1 -- docs/PREREG_TS.md`).
Scope confirmed by Kojo: TS + same-session A and T controls, 126 runs, run on the night of Dec 2.

This is an **exploratory** follow-up, decided on Dec 2 after the pre-registered study (`docs/PREREG.md`)
was finished and analysed. It is reported separately from the pre-registered results and labelled as
exploratory everywhere (blog, poster, README).

## Why

In the main study T (structured state) did not beat A (generic summary): T−A = −1.7 pp [−6.8, +2.5].
T *replaces* the summary: its compaction call returns only the JSON state (requirements, decisions, open
work) plus the harness fields (files, last pytest result), with no free-text account of what was tried or
what is half-done. T ≈ A could therefore mean that the structure helped about as much as losing the
narrative hurt. TS keeps both.

## Arm

**TS (`state_summary`)**: at each compaction, A's summary call (`prompts.SUMMARY_REQUEST`, unchanged) and
T's state call (`prompts.STATE_REQUEST`, unchanged) are sent **concurrently from the same view**, so the
wall time per compaction is about T's. The artifact is `STATE_SUMMARY_HEADER`, the summary, then the
rendered state (same renderer and caps as T). Everything else is identical to A and T: trigger 48k, reply
16k, tail 12k tokens, compaction calls with thinking off and max_tokens 4096, same model, prompts, tools,
caps (150 steps, 60 min, 180 s per command), sandbox and grader. Below the trigger TS runs the same code as
every other arm (`tests/test_arms.py::test_state_and_summary_identical_before_first_compaction`).

TS costs one more compaction call than A or T (two in parallel), so it spends more output tokens per
compaction (expected ≈ A's + T's).

## Runs

- Phase `results/ts`: the same 14 held-out tasks (`tasks.json`), 64k budget, 3 runs per task and arm.
- Arms: **TS, plus A and T re-run in the same session** as controls (identical code and config to the main
  phase), so all three share the same server, day and load. 14 × 3 × 3 = **126 runs**.
- Order shuffled with seed **2681** (the main phase used 2680); 16 concurrent runs, as in the main phase.
- Same server: Qwen3.6-35B-A3B NVFP4 @ 1355db6a, SGLang v0.5.20, `serving/flags.txt` unchanged.
- Rerun rule unchanged: infrastructure failures only (`harness/run_matrix.py --rerun-infra`); a grader
  timeout scores 0.

## Analysis (fixed now)

`analysis/summarize.py results/ts` (paired by task, 10k bootstrap resamples over the 14 tasks, seed 2680):

1. **Primary: TS − A.** Prediction: **> 0** (adding the state to a summary helps).
2. **Secondary: TS − T.** Prediction: **> 0** (adding a summary to the state helps).
3. **Replication: T − A** in this session, against the main study's −1.7 pp.
4. Consistency check: this session's A and T means against the main phase's (49.0% and 47.3%).

A difference counts as supported only if its 95% CI excludes 0. With 14 tasks, the main study's CIs were
about ±5 to ±7 pp wide, so effects smaller than that are likely to come out inconclusive; that will be
reported as such, not as evidence of no effect.

Mechanism measures (`analysis/probes.py`, per run, by arm): compactions, steps, runs ending at the step or
time cap, output tokens and seconds per compaction, spec re-reads and file rewrites after compaction,
pytest runs, early submissions.

## What would change the post

- TS > A with a CI above 0: the null for T was about losing the narrative, not about structure being
  useless; the post says structure helps **on top of** a summary.
- TS ≈ A: neither form of structure added anything over a summary in this setting.
- TS < A: the extra state text costs more than it gives (e.g. by crowding the window).
