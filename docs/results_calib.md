# Results: calib

12 runs, 3 tasks, arms B1, B2, A, T.

## Mean test-pass % per task (mean over reps; ± = SD over reps)

| task | tier | B1 | B2 | A | T | B1 max ctx | trigger hit (B1) |
|---|---|---|---|---|---|---|---|
| bleach | Hard | 18.5 ± 0.0 | 17.9 ± 0.0 | 4.7 ± 0.0 | 16.5 ± 0.0 | 46,835 | 100.0 |
| cherry | Easy | 11.8 ± 0.0 | 14.7 ± 0.0 | 23.5 ± 0.0 | 17.6 ± 0.0 | 47,773 | 100.0 |
| plac | Medium | 7.1 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 14.3 ± 0.0 | 47,962 | 100.0 |

## Overall

| arm | mean pass % | full-pass runs | trigger rate | input tok/run | output tok/run | wall min/run |
|---|---|---|---|---|---|---|
| B1 | 12.5 | 0/3 | 100.0 | 1,059,238 | 34,643 | 12.0 |
| B2 | 10.9 | 0/3 | 100.0 | 4,495,482 | 91,320 | 28.5 |
| A | 9.4 | 0/3 | 100.0 | 2,829,938 | 62,465 | 30.8 |
| T | 16.2 | 0/3 | 100.0 | 5,194,849 | 107,454 | 33.1 |

## Paired differences (percentage points; 95% bootstrap CI over tasks)

| comparison | tasks | mean | 95% CI | wins/losses/ties |
|---|---|---|---|---|
| T-B1 | 3 | +3.7 | [-2.0, +7.1] | 2/1/0 |
| T-B2 | 3 | +5.3 | [-1.3, +14.3] | 2/1/0 |
| T-A | 3 | +6.7 | [-5.9, +14.3] | 2/1/0 |
| A-B1 | 3 | -3.1 | [-13.8, +11.8] | 1/2/0 |
| B2-B1 | 3 | -1.6 | [-7.1, +2.9] | 1/2/0 |

## Context-pressure split (B1 steps to trigger; median 32.0; high = faster-filling half)

| comparison | group | tasks | mean | 95% CI |
|---|---|---|---|---|
| T-B1 | high | 1 | +7.1 | [+7.1, +7.1] |
| T-B1 | low | 2 | +1.9 | [-2.0, +5.9] |
| T-A | high | 1 | +14.3 | [+14.3, +14.3] |
| T-A | low | 2 | +3.0 | [-5.9, +11.8] |
| T-B2 | high | 1 | +14.3 | [+14.3, +14.3] |
| T-B2 | low | 2 | +0.8 | [-1.3, +2.9] |
