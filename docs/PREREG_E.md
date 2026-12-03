# Pre-registration addendum: E (stub old file writes), exploratory

**Status: frozen** by the commit that made this line (Dec 3, ~06:40 UTC, before any held-out E run; `git log -1 -- docs/PREREG_E.md`).
*Erratum (added after the freeze; nothing else changed): the freeze commit c5df0af is at 06:34:25 UTC, not
"~06:40"; the first held-out E run started at 06:34:27 UTC (`results/e.out`).*
Scope confirmed by Kojo on Dec 3 ("build E and run it tonight"): E + a same-session A control, 84 runs,
run on the night of Dec 3.

Like TS (`docs/PREREG_TS.md`), this is an **exploratory** follow-up decided after the pre-registered study
(`docs/PREREG.md`) was finished and analysed. It is reported separately and labelled exploratory.

## Why

What fills the context (`docs/context_composition.md`, `docs/log_mining.md`, main phase):

- At the 48k trigger, file-write commands (the code the agent writes, inside its own tool calls) are 53.5% of
  the request; tool outputs are 7.7%. About half of those write tokens (46–51% by arm) are stale: the same
  path is written again later in the same context.
- The compacting arms already re-read files they wrote after a compaction (re-reads per 100 steps jump from
  4–7 in the 10 steps before the first compaction to 16–21 in the 10 steps after).
- So the largest block of the context is a copy of what is already on disk, and the agent already knows to
  read files back. E removes that copy at the trigger and keeps the rest of the history verbatim, where
  A replaces the whole older history with a summary.

Prior work: CliffCompaction (arXiv 2609.26779) strips write bodies from old tool calls; observation masking
(Lindenbauer et al., "The Complexity Trap") targets tool outputs, which are small here. What is new is the
measurement in spec-to-repo generation against a summary arm.

## Arm

**E (`elide`, `harness/elide.py`)**, acting only at the trigger (counted input ≥ 48k), as A does:

1. In assistant messages older than the tail (the same tail as A: the newest ~12k tokens of turns), every
   heredoc whose body goes to a file through `cat > path` / `cat >> path` or `tee [-a] path` and is at least
   300 characters long has its body replaced by one line:
   `[omitted by the harness to save context: N lines written to PATH; the file is on disk, read it for its current contents]`.
   The command's other lines (the `cat` line, the terminator, anything after) are kept. Heredocs that feed
   an interpreter (`python - <<EOF`), short bodies and unterminated heredocs are left alone. A stubbed
   message stays stubbed for the rest of the run; the full log (`traj.json`) keeps every body.
2. If the view is then at most **0.75 × trigger (36k)**, the run continues with **no model call**.
3. Otherwise A's compaction follows unchanged (same summary prompt, thinking off, max_tokens 4096, same
   tail), on the elided view.

Everything else is identical to A: trigger 48k, reply 16k, same model, prompts, tools, caps (150 steps,
60 min, 180 s per command), sandbox and grader. Below the first trigger E runs the same code as every
other arm (`tests/test_arms.py::test_state_and_summary_identical_before_first_compaction`).

**The 0.75 threshold** was chosen before any E run from a replay of the logged main-phase A/T/B2
histories (126 runs; `analysis/replay_e.py`): summaries per run 3.38 as run vs 2.87 / 2.41 / 2.18 / 2.08 /
1.78 at thresholds 0.6 / 0.7 / 0.75 / 0.8 / 0.9. A higher threshold saves more summaries but re-triggers
sooner, and each elision rewrites an old message, which breaks the server's prefix cache from that point.
At 0.75 an elision must free at least a quarter of the trigger, so cache breaks stay about as rare as A's
compactions. The replay is an upper bound (a live agent would re-read stubbed files).

## Runs

- Calibration check (not held out; before freezing): E on the 3 calibration tasks (cherry, plac, bleach),
  1 run each, phase `results/calib_e`, to check live that elision fires, stubs render, and runs complete.
- Phase `results/e`: the 14 held-out tasks (`tasks.json`), 64k budget, 3 runs per task and arm.
- Arms: **E, plus A re-run in the same session** (identical code path and config to the main phase).
  14 × 2 × 3 = **84 runs**.
- Order shuffled with seed **2682** (main 2680, TS 2681); 16 concurrent runs.
- Same server: Qwen3.6-35B-A3B NVFP4 @ 1355db6a, SGLang v0.5.20, `serving/flags.txt` unchanged.
- Rerun rule unchanged: infrastructure failures only (`harness/run_matrix.py --rerun-infra`); a grader
  timeout scores 0.

## Calibration check (seen before freezing)

The 3 calibration runs (`results/calib_e`, started 06:26 UTC) were still running at the freeze; what they
showed by then:

- Elision fired once in each run and was enough every time (no summary call): 49,754 → 26,699 tokens
  (bleach, 13 writes stubbed), 48,551 → 28,484 (cherry, 23), 53,220 → 22,165 (plac, 8).
- The server's prompt tokens for the next call equal the counted view + 11 (the template offset seen in every
  earlier phase), so the elided view is what the server received. That call misses the prefix cache, as
  expected; the cache is warm again from the next call.
- After elision the agents continued normally (tests, edits; cherry rewrote two stubbed files in full). No
  command contained the placeholder text.

The calibration runs finish alongside the start of the held-out phase (3 extra concurrent runs for their
first ~30 min, equal for both arms since the order is shuffled). If they reveal a harness bug, the phase is
stopped and that is logged in `docs/DEVIATIONS.md`.

## Analysis (fixed now)

`analysis/elide_phase.py` (paired by task, 10k bootstrap resamples over the 14 tasks, seed 2680):

1. **Primary: E − A**, mean tests passed. Prediction: **> 0** (keeping the recent history verbatim and
   summarizing later helps). With 14 tasks, differences under about 5 pp are unlikely to resolve; an
   inconclusive result is reported as such, not as evidence of no effect.
2. **Mechanism, with predicted directions** (per run, E vs A; paired by task where a mean is compared):
   - summary (compaction) calls per run: **E < A**;
   - agent steps before the first summary (runs with no summary counted separately): **E > A**;
   - seconds spent in compaction calls per run: **E < A**;
   - placeholder copied into a new command (the agent writes the stub text into a file): **≈ 0**; any case
     is reported as a failure mode.
3. **Descriptive, no direction predicted:** elisions per run, writes stubbed and characters removed per
   elision, share of triggers handled by elision alone; re-reads of the agent's own files per 100 steps
   (and of stubbed paths after an elision); agent input tokens and cached share per run; steps, wall time,
   exits at the step or time cap.
4. **Consistency:** this session's A against the main phase's A (49.0%) and the TS session's A (46.8%).

## What would change the post

- E > A with a CI above 0: in write-heavy repo generation, dropping the agent's own copies of files it has
  written beats summarizing its history.
- E ≈ A in pass rate with fewer summaries: the same result for less compaction work (a cost result).
- E < A: the file bodies carried information the agent needed (for example interfaces between its own
  modules); signature-level stubs would be the next test.
