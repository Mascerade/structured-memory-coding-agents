# Boundary condition: 64k vs 128k budget (B1 vs T, 6 tasks)

Source: `results/main` (64k, same tasks) and `results/boundary` (128k), 3 runs per task and arm.

| | B1 @64k | T @64k | B1 @128k | T @128k |
|---|---|---|---|---|
| mean tests passed | 12.6% | 26.9% | 20.7% | 31.4% |
| steps per run | 25 | 118 | 76 | 120 |
| runs reaching the trigger | 100% | 100% | 78% | 94% |
| compactions per run | 0.0 | 3.9 | 0.0 | 1.2 |
| input tokens per run | 0.68 M | 4.02 M | 4.14 M | 6.82 M |
| wall minutes per run | 18.5 | 55.1 | 27.1 | 36.2 |

| task | B1 @64k | T @64k | B1 @128k | T @128k | T−B1 @64k | T−B1 @128k |
|---|---|---|---|---|---|---|
| jsonlines | 43.2 | 75.3 | 58.0 | 66.7 | +32.1 | +8.6 |
| pandarallel | 24.4 | 50.7 | 56.7 | 83.3 | +26.3 | +26.6 |
| voluptuous | 0.0 | 22.6 | 0.0 | 27.0 | +22.6 | +27.0 |
| typing_extensions | 0.0 | 0.0 | 0.0 | 0.0 | +0.0 | +0.0 |
| dbutils | 5.0 | 5.2 | 1.9 | 3.3 | +0.2 | +1.4 |
| xlrd | 3.2 | 7.5 | 7.5 | 7.9 | +4.4 | +0.4 |

- **T-B1@64k**: +14.3 pp [+4.5, +24.8]
- **T-B1@128k**: +10.7 pp [+1.9, +19.6]
- **change**: -3.6 pp [-12.1, +1.9]
- H4 predicted the change to be negative (the gap shrinks when the budget doubles).
