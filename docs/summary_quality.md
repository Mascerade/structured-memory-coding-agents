# Summary calls that returned no summary (post hoc)

`analysis/summary_quality.py`. Found on Dec 4 while adding TS to the demo, after every study was done. The summary call (A, TS, and E's fallback) asked for "the summary only; do not call any tool" with `tool_choice="none"`, but the model often wrote a bash tool call instead. The server returned it as raw `<tool_call>` text and the harness's check (non-empty reply) counted it as a summary, so `docs/results_ts.md` reports "summary parsed 100%". That text replaced the previous summary in the request.

**No summary** = the reply had a tool call and fewer than 500 characters of prose besides it (chosen after seeing the bimodal distribution; sensitivity below).

| phase | arm | summary calls | no summary | summary + a stray command | runs with ≥ 1 no-summary / runs that compacted | first compaction had no summary |
|---|---|---|---|---|---|---|
| main | A | 130 | 49 (38%) | 6 (5%) | 26/39 | 12/39 |
| ts | A | 125 | 46 (37%) | 7 (6%) | 23/40 | 10/40 |
| ts | TS | 134 | 78 (58%) | 6 (4%) | 29/39 | 18/39 |
| e | A | 119 | 46 (39%) | 1 (1%) | 28/37 | 15/37 |
| e | E | 85 | 45 (53%) | 3 (4%) | 26/35 | 20/35 |

Sensitivity (no-summary calls at a 300 / 1,000-character cut): main/A 48 / 52 (at 500: 49); ts/A 45 / 49 (at 500: 46); ts/TS 76 / 80 (at 500: 78); e/A 44 / 46 (at 500: 46); e/E 45 / 47 (at 500: 45).

## Does it go with lower scores? (correlational)

Mean tests passed, on tasks that have both kinds of run in that arm (runs with at least one no-summary compaction vs runs with none). Runs that compact more often have more chances to hit one, so this is not an effect estimate.

| phase/arm | tasks | runs with a missing summary | runs without |
|---|---|---|---|
| main/A | 7 | 48.7% | 44.7% |
| ts/A | 5 | 32.2% | 32.2% |
| ts/TS | 4 | 57.9% | 55.6% |
| e/A | 4 | 52.8% | 58.5% |
| e/E | 5 | 36.7% | 53.1% |

## What A's summaries say (main study)

| over | n | median words | mention "test" | mention "fail" |
|---|---|---|---|---|
| all calls | 130 | 238 | 81% | 30% |
| real summaries | 75 | 262 | 92% | 41% |

The blog draft's "median 239 words; 81% mention tests, 30% failures" was computed over all calls, commands included; the real-summary row replaces it.

## What it means for the results

- In the main study, 49 of 130 of A's summary calls (38%) carried no summary forward, in 26 of 39 runs that compacted. A therefore often ran as "newest 12k tokens + spec" with no summary at all.
- T's state call did not fail this way: it must parse as JSON, is retried once, and the old state is kept on failure; in the main study all 140 state calls parsed on the first try (TS phase: 2 retries in 136 T compactions). Asked for a JSON object, the model complied; asked for free text, it often kept working on the task.
- So the defect works against A, not T: it cannot be what kept T from beating A. Whether a working summary would have raised A is not measured. T − A compares T with A as it ran. The primary contrast T − B1 is unaffected (B1 makes no compaction call).
- It is consistent with the ED replay (`docs/replay_ed.md`): what fills the request is the spec and the newest turns, and the carried-forward artifact may matter less than either arm assumed.
- Fix for a next version: treat a reply containing a tool call as a failed summary, retry once (as T does), and keep the previous summary on failure; or send the summary request without the tool schema.

