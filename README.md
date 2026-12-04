# Structured project state vs. compaction for long-horizon repository generation

CS2680 final project (research track, agent-side). Does a persistent, structured **project state**
(requirements with status, decisions, open work, plus harness-measured files and test results) help a
coding agent build a whole repository from a natural-language spec under a fixed per-call context
budget, compared with the unmodified harness, OpenHands-style conversation-window truncation, and a
generic summary?

- Benchmark: [NL2Repo-Bench](https://github.com/multimodal-art-projection/NL2RepoBench) @ `781a1da`,
  official grader unchanged.
- Model: `nvidia/Qwen3.6-35B-A3B-NVFP4` @ `1355db6a`, self-hosted with SGLang v0.5.20 on one RTX PRO 4500 (32 GB).
- Scaffold: [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) 2.4.6; the four arms are one
  subclass (`harness/agents.py`) that differs only in what is sent to the model once the budget is reached.

Protocol: `docs/PREREG.md` (frozen before any held-out run; deviations in `docs/DEVIATIONS.md`).
Every number below is in `docs/FACTS.md`, generated from `results/` by `analysis/facts.py`.

Demo: [one task's A, T and TS runs replayed side by side](https://mascerade.github.io/structured-memory-coding-agents/demo/replay.html) (`demo/replay.html`, a single offline file).

## Result

![Paired differences between arms, 95% bootstrap CIs over 14 tasks](figs/paired_diffs.svg)

168 runs (14 held-out tasks × 4 arms × 3 runs) under a 64k-token per-call budget:

| | B1 unmodified | B2 truncate | A generic summary | T project state |
|---|---|---|---|---|
| mean official tests passed | 38.7% | 43.4% | **49.0%** | 47.3% |
| runs passing every test | 1/42 | 3/42 | 4/42 | 4/42 |

- **T − B1 = +8.5 pp [+1.5, +15.6]**: keeping a project state beats stopping at the budget (primary hypothesis, supported).
- **T − A = −1.7 pp [−6.8, +2.5]**: the structured state did not beat a generic free-text summary (mechanism hypothesis, not supported).
  Found after the study: 38% of A's summary calls (49 of 130) returned a command instead of a summary, and that
  text was carried forward; T's JSON state calls all parsed. This works against A, not T (`docs/summary_quality.md`).
- **T − B2 = +3.8 pp [−2.1, +9.7]**: ahead of conversation-window truncation on average, inconclusive.
  (B2 is not NL2Repo's own policy: NL2Repo's released config, OpenHands 0.56 with `condenser = "noop"` and
  `enable_history_truncation = true`, appears not to truncate at all in that version; see `docs/PREREG.md`.)
- **128k boundary** (B1 vs T, 6 tasks): T − B1 = +14.3 pp at 64k vs +10.7 pp at 128k, change −3.6 pp
  [−12.1, +1.9] (`docs/results_boundary.md`; ran 8 concurrent instead of 16, see `docs/DEVIATIONS.md`).
- **Exploratory follow-up, TS = state + summary** (decided after the study; `docs/PREREG_TS.md`), 126 runs
  with A and T re-run in the same session: TS − A = −0.6 pp [−9.8, +9.8], TS − T = −1.5 pp [−6.3, +2.9];
  T − A came out at +0.9 pp [−5.7, +10.6] (main study −1.7). Adding the summary back did not help (`docs/results_ts.md`),
  but TS's summary call returned a command instead of a summary in 58% of its compactions (post hoc), so TS often had none.
- **Exploratory follow-up, E = stub old file writes** (`docs/PREREG_E.md`), 84 runs with A re-run in the same
  session: at the trigger, old heredoc file bodies become a one-line placeholder; A's summary only if still
  above 36k. Fewer summary calls (2.02 vs 2.83 per run) but E − A = −6.0 pp [−14.2, +1.9]; in 13 of 42 E runs
  the agent copied the placeholder over project files (post hoc; `docs/results_e.md`). Re-reads and blind
  rewrites after an elision: `docs/reread_e.md` (post hoc).

## Hardware and software

- Model server: one NVIDIA RTX PRO 4500 Blackwell (32 GB), SGLang v0.5.20, `nvidia/Qwen3.6-35B-A3B-NVFP4`
  @ `1355db6a`, flags in `serving/flags.txt` (FP8 KV cache,
  HiCache 10 GB write-back, `qwen3` reasoning parser, `qwen3_coder` tool parser, 262,144-token context).
- Agent host: AWS m6i.8xlarge (32 vCPU, 123 GB), Ubuntu, Linux 7.0, Docker 29.9, Python 3.12.16;
  mini-swe-agent 2.4.6, litellm 1.112.0, transformers 5.25.0 (tokenizer only), python-on-whales 0.81.0
  (full list: `requirements.lock`).
- Benchmark: NL2RepoBench @ `781a1da`, task images `ghcr.io/multimodal-art-projection/nl2repobench/<task>:1.0`
  (linux/amd64).

## Layout

| Path | What |
|---|---|
| `harness/agents.py` | `ContextAgent`: policies `unmodified` (B1), `truncate` (B2), `summary` (A), `state` (T); exploratory `state_summary` (TS), `elide` (E) |
| `harness/elide.py` | arm E: stubbing heredoc file-write bodies |
| `harness/state.py` | the project-state schema, harness-measured fields, rendering |
| `harness/tokens.py` | request token counting with the served model's tokenizer + chat template |
| `harness/prompts.py` | agent prompt (NL2Repo instruction verbatim + start.md), summary / state prompts |
| `harness/run_task.py` | one run: sandbox → agent → official grade → `result.json` |
| `harness/run_matrix.py` | a seeded, shuffled, resumable batch of runs |
| `harness/grade.py` | wrapper around NL2Repo's `post_process_task` (timeout, copy, slot limit) |
| `harness/task_catalog.py`, `select_tasks.py`, `validate_grader.py` | task metadata, seeded selection, grader/sandbox validation |
| `analysis/summarize.py` | per-task tables, paired differences with bootstrap CIs, pressure split |
| `analysis/ts.py`, `analysis/elide_phase.py`, `analysis/replay_e.py`, `analysis/reread_e.py` | exploratory TS and E phases (E's threshold from a replay; re-reads and blind rewrites after an elision, post hoc) |
| `analysis/summary_quality.py` | post hoc: summary calls that returned a command instead of a summary |
| `analysis/make_demo.py` | the demo page (`demo/replay.html`) |
| `docs/` | plan, pre-registration, task catalog, grader validation, results |
| `results/<phase>/<run>/` | `result.json`, `calls.jsonl`, `events.jsonl`, `grade.json` (raw data behind every number) |
| `tests/test_arms.py` | offline tests of every policy (fake model) |

## Reproduce

Requirements: an x86_64 Linux host with Docker (the NL2Repo images are linux/amd64), Python 3.12, `uv`,
and an OpenAI-compatible endpoint serving the model (any server; we used SGLang with the flags in
`serving/flags.txt`, see `serving/README.md`).

```bash
git clone https://github.com/multimodal-art-projection/NL2RepoBench third_party/NL2RepoBench
git -C third_party/NL2RepoBench checkout 781a1da1ee41fb8edb0bed22f586d69111610edf
uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python -r requirements.lock

# tasks: catalog -> validate the grader per candidate -> seeded selection (writes tasks.json)
.venv/bin/python harness/task_catalog.py
.venv/bin/python harness/validate_grader.py cherry jsonlines ...     # pulls images, builds fp-sandbox/<task>:1
.venv/bin/python harness/select_tasks.py

# one run
export FP_API_BASE=http://<server>:30000/v1 FP_API_KEY=<key>
.venv/bin/python harness/run_task.py --task cherry --arm T --budget 64k --rep 1 --out results/smoke/cherry__T__64k__r1

# the main experiment (14 tasks x 4 arms x 3 reps)
.venv/bin/python harness/run_matrix.py --phase main --tasks $(jq -r '.heldout[]' tasks.json) \
    --arms B1 B2 A T --budget 64k --reps 3 --workers 16
python3 analysis/summarize.py results/main --md docs/results_main.md
```

Figures and tables from the raw results (no GPU needed). The full message logs (`traj.json`) are
shipped compressed; the probes, the fact sheet and the demo read them, so extract them first:

```bash
for p in calib main boundary ts e calib_e smoke; do tar -xJf results/trajectories/$p.tar.xz -C results; done
python3 analysis/summarize.py results/main --md docs/results_main.md
python3 analysis/probes.py results/main --md docs/probes_main.md
.venv/bin/python analysis/figs.py --phase results/main --trace-task sklearn --out figs        # blog
.venv/bin/python analysis/figs.py --phase results/main --trace-task sklearn --out figs_poster --font-scale 1.6 --style apple
(cd analysis && python3 facts.py)                                                             # docs/FACTS.md
python3 analysis/ts.py --md docs/results_ts.md                                               # exploratory TS
python3 analysis/elide_phase.py --md docs/results_e.md                                       # exploratory E
(cd analysis && python3 reread_e.py --md ../docs/reread_e.md)                                 # E re-reads (post hoc)
python3 analysis/summary_quality.py --md docs/summary_quality.md                             # summary calls (post hoc)
python3 analysis/make_demo.py results/main/sklearn__A__64k__r1 results/main/sklearn__T__64k__r1 \
    results/ts/sklearn__TS__64k__r1 --out demo/replay.html
```

Full message logs for every run are in `results/trajectories/<phase>.tar.xz` (API keys redacted).

Offline tests: `.venv/bin/python -m pytest -q tests/test_arms.py`.
