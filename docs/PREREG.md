# Pre-registration

**Frozen by commit a467ea7 at 2026-12-02 00:27:23 UTC**, after calibration; the first held-out run
started at 00:27:33 UTC.

_Errata (the only changes after the freeze; no protocol content changed):_
1. _The heading first said "~00:45 UTC"; corrected to the commit's timestamp._
2. _(Dec 2, after all runs) H2 and the arm list below call B2 "the NL2Repo/OpenHands truncation policy".
   B2's algorithm is unchanged, but the label is wrong. NL2Repo's released config pins OpenHands 0.56 with
   `condenser = "noop"` and `enable_history_truncation = true`; in that version an overflow only emits a
   condensation request, which the no-op condenser ignores, so nothing is truncated (source read, not run).
   B2 matches OpenHands' conversation-window condenser, which keeps the system prompt and task plus the most
   recent events (about half of them); B2 cuts by tokens, to half the trigger. Read "B2" as
   "conversation-window truncation"._

Changes from the draft, all decided on the 3 calibration tasks (`results/calib/`, `docs/results_calib.md`)
before any held-out run: the pressure measure (H3), the grader timeout and its classification, the
rerun rule's outage clause, and the concurrency (16). Nothing below changes after this commit.

## Hypotheses

- **H1 (primary).** Under a 64k-token per-call budget (input trigger 48k + 16k reply allowance),
  mini-swe-agent with the structured project state (**T**) reaches a higher mean official
  test-pass fraction on the held-out NL2Repo-Bench tasks than the unmodified harness (**B1**).
  *Falsified if* the paired mean difference T−B1 is ≤ 0.
- **H2 (mechanism).** T beats the generic-summary ablation (**A**) and the NL2Repo/OpenHands truncation
  policy (**B2**): structure and measured facts help beyond summarizing or truncating. *Falsified if*
  T−A ≤ 0 (and separately T−B2 ≤ 0).
- **H3 (pressure).** T−B1 is larger on the high-pressure half of the tasks than on the low-pressure half
  Pressure = how fast a task's context fills: B1's mean step at which the 48k trigger was reached
  (calibration: every B1 run reaches the trigger, at steps 30–37, so B1's max context cannot separate
  tasks). Tasks sorted by it and split in half; the faster-filling half is "high". *Falsified if* the
  mean T−B1 on the high half ≤ the low half.
- **H4 (boundary).** At 128k (trigger 96k), T−B1 is smaller than at 64k on the 6 boundary tasks.

Reported regardless of sign; CIs are 95% percentile bootstrap over tasks (10,000 resamples, seed 2680).
With 14 tasks the study is powered only for large effects; a CI that spans 0 is reported as inconclusive.

## Fixed setup

- **Model:** nvidia/Qwen3.6-35B-A3B-NVFP4 @ 1355db6a, SGLang v0.5.20, flags
  `assignment5/starter_code/engine/flags.txt` (served as `cs2680-model`), one RTX PRO 4500 32 GB.
  Sampling = the server's generation_config defaults (no sampling parameters sent). Thinking on for
  agent calls; off for compaction calls (A and T alike).
- **Scaffold:** mini-swe-agent 2.4.6, `LitellmModel` (native tool calls), `DockerEnvironment`;
  `harness/agents.py` `ContextAgent`; prompts `harness/prompts.py` (NL2Repo instruction verbatim +
  full start.md in the task message). Token counter: the model's tokenizer + chat template; on live calls
  it reads 11 tokens below the server's prompt_tokens, constantly (0.04–0.1%); no correction applied.
- **Sandbox:** `fp-sandbox/<task>:1` (the task's grading image with /workspace emptied), `--network none`,
  2 CPUs, 6 GB.
- **Grader:** NL2RepoBench @ 781a1da `post_process_task`, unchanged (`harness/grade.py` adds a timeout of
  600 s, a copy of the workspace, and mtime reset for zip). A grading that times out means the
  submission's own tests hang (calibration: plac/A); it scores 0 — the official grader, which has no
  timeout, would never report a pass count either — and is **not** an infrastructure failure.
- **Caps (all arms):** 150 agent steps (compaction calls not counted), 60 min wall clock, 180 s per command,
  observation truncated above 10,000 chars, 10 consecutive format errors end the run.
- **Arms:** B1 unmodified (ends at trigger) · B2 truncate to 50% of trigger · A generic summary, keep
  25% of trigger as raw tail · T project state, same trigger/tail/extra call as A. Compaction output
  cap 4,096 tokens (A and T).
- **Budgets:** 64k = 48,000 trigger + 16,000 reply; 128k = 96,000 + 32,000.

## Tasks

Selected by `harness/select_tasks.py` (seed 2680) from `docs/task_catalog.csv` after the filters in that
file and grader validation (`docs/grader_validation.md`). Recorded in `tasks.json`:
calibration (1E/1M/1H), held-out (8E/4M/2H), boundary (2E/2M/2H of the held-out).

- **Calibration** (tuning and debugging only; never in the held-out results): cherry (E), plac (M), bleach (H).
- **Held-out (14):** Easy — jsonlines, pandarallel, coverage_shield, fuzzywuzzy, decouple, python-slugify,
  ipytest, sklearn; Medium — voluptuous, typing_extensions, funcy, tinydb; Hard — dbutils, xlrd.
- **Boundary (128k):** jsonlines, pandarallel, voluptuous, typing_extensions, dbutils, xlrd.
- Excluded by validation (in seeded order): autorccar (empty submission 46%), docopt-ng, tenacity
  (upstream package installed in the image). Validated as spares but not reached by the draw:
  freezegun (upstream installed — would be excluded), pathlib2 (reference 0% — would be excluded).

## Protocol

- Main: held-out × {B1, B2, A, T} × 3 reps at 64k = 168 runs. Boundary: boundary × {B1, T} × 3 reps at 128k.
- Order shuffled with seed 2680 per phase (`results/<phase>/schedule.json`); 16 concurrent runs
  (calibration at 12: 150 steps took 28–36 min; the 60-min cap never bound).
- **Rerun rule:** only infrastructure failures are rerun: agent exit `error:*` (e.g. the endpoint stayed
  down past mini-swe-agent's ~6 min of retries), grader `error`, or no workspace copied; and a run that
  ended `TimeExceeded` while `results/relay.log` shows an outage during it. A run that rode out an outage
  through retries is kept. Never rerun for a low score. All reruns logged in `results/<phase>/reruns.log`.
- **Compute fallback order:** drop the 128k boundary; then 3 → 2 reps. Never drop tasks or arms.

## Analysis

`analysis/summarize.py`: per-task means over reps, arm means over tasks, paired differences (T−B1, T−B2,
T−A, A−B1, B2−B1) with bootstrap CIs, pressure split. Secondary: full-suite passes, install success,
tokens in/out, wall time, steps, compactions, trigger rate. Mechanism probes: post-compaction test
regressions, start.md re-reads after compaction, early submission rate.
