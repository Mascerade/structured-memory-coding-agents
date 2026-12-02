# Mechanism probes

| arm | runs | steps | compactions | steps_to_trigger | spec_rereads_before_per100 | spec_rereads_after_per100 | rewrites_after_per100 | regression_rate | pytest_runs | early_submit |
|---|---|---|---|---|---|---|---|---|---|---|
| B1 | 42 | 31.64 | 0.00 | 33.89 | 0.41 | — | — | — | 0.36 | 0.10 |
| B2 | 42 | 115.17 | 3.48 | 46.64 | 0.95 | 0.05 | 20.07 | 0.03 | 3.05 | 0.19 |
| A | 42 | 110.24 | 3.10 | 50.77 | 0.10 | 0.02 | 15.53 | 0.05 | 2.29 | 0.14 |
| T | 42 | 110.76 | 3.33 | 47.28 | 1.32 | 0.14 | 17.59 | 0.04 | 3.76 | 0.14 |
