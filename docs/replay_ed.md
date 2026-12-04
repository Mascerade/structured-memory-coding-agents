# ED replay: does dependency-selected dropping avoid E's summary fallbacks? (offline, no GPU)

`analysis/replay_ed.py` over the 126 logged main-phase A/T/B2 histories (as `analysis/replay_e.py`, which set E's threshold; E replayed at 2.18 summaries per run and ran live at 2.02). Trigger 48k, tail 12k, threshold 0.75 × trigger. Exact token counts per message from `analysis/msg_tokens.json.gz`. An upper bound on what is freed: a live agent re-runs commands whose output it lost.

| policy | summaries per run | triggers handled by stubbing alone | by ED's drop | triggers per run | first summary, median step (runs with none) | mean request |
|---|---|---|---|---|---|---|
| A as run (summary at every trigger) | 3.38 | 0.00 | 0.00 | 3.38 | 32.0 (10/126) | 31,458 |
| E (stub writes; summary if > 36k) | 2.18 | 1.60 | 0.00 | 3.79 | 55 (15/126) | 32,469 |
| ED, dependency-selected ancestors (K = 5) | 1.42 | 1.48 | 1.28 | 4.18 | 74 (31/126) | 33,336 |
| ED bound: no ancestors kept (most freed) | 1.29 | 1.48 | 1.45 | 4.23 | 76 (33/126) | 33,386 |
| ED bound: 5 largest outputs kept (least freed) | 1.84 | 1.49 | 0.74 | 4.07 | 61 (17/126) | 32,953 |

## What fills a view that stubbing could not get under 36k (275 such triggers in the E replay)

| part | mean tokens | share |
|---|---|---|
| system + spec + tool schema | 11,395 | 27% |
| earlier summary | 417 | 1% |
| newest turns (tail) | 11,017 | 26% |
| old writes left after stubbing (short bodies, stubs) | 447 | 1% |
| old other commands | 7,065 | 17% |
| old tool outputs | 7,426 | 17% |
| old reasoning | 3,426 | 8% |
| old assistant text | 150 | 0% |
| chat template | 1,427 | 3% |
| **total** | 42,770 | |

To get under 36k these views must lose 6,770 tokens on average; ED can only take from old tool outputs and old reasoning/text.

## Gate (fixed in the plan before running this)

Go only if ED's summaries per run ≤ half of E's: ED 1.42 vs E 2.18 (half = 1.09). **NO-GO.**

