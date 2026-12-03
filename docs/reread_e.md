# What the agent goes back for after E stubs its writes (post hoc, exploratory)

`analysis/reread_e.py` on `results/e` (84 runs). Definitions are in the script's docstring and were fixed before looking at the numbers; this is a descriptive look at logs already analysed in `docs/results_e.md`, not a pre-registered test. It is the first offline step the graph report names before running EM or ED.

## 1. Reads of the agent's own files after the first trigger

| | A | E |
|---|---|---|
| runs reaching the trigger | 37/42 | 39/42 |
| agent steps after the first trigger | 2963 | 3017 |
| reads of own files after it (per 100 steps) | 807 (27.2) | 768 (25.5) |
| … of a hidden file (per 100 steps) | 195 (6.6) | 207 (6.9) |
| … hidden by stub / by drop | 0 / 195 | 52 / 155 |
| &nbsp;&nbsp;interface lookup (next write is another file) | 105 (54%) | 108 (52%) |
| &nbsp;&nbsp;edit preparation (next write is that file) | 70 (36%) | 75 (36%) |
| &nbsp;&nbsp;no write follows | 20 (10%) | 24 (12%) |
| interface lookups per 100 steps | 3.5 | 3.6 |
| lookups that print the whole file (cat/nl) | 78 (74%) | 57 (53%) |
| output characters of lookups (≈ tokens ÷ 3.5) | 270,595 | 290,078 |
| median steps from a lookup to the next write | 4 | 4.0 |

Hidden-file interface lookups per run: A median 2.0 (max 10), E median 1.5 (max 14); runs with none: A 10/42, E 14/42.

| E reads of hidden files, by cause | lookup | edit prep | no write | all |
|---|---|---|---|---|
| hidden by stub (write in view, body stubbed) | 21 | 28 | 3 | 52 |
| hidden by drop (after a summary fallback) | 87 | 47 | 21 | 155 |

One lookup prints a median 2,026 characters in E (1,729 in A), about 579 tokens; all hidden-file lookups together come to 6,907 characters per E run (≈ 1,973 tokens). For scale, the interface map EM would add is 2.4k tokens (median) and stays in every request; E had 141 triggers over 42 runs.

## 2. Rewrites of files written earlier

| | A | E |
|---|---|---|
| full rewrites after the first trigger | 639 | 592 |
| … blind (file hidden at that moment) | 148 (23%) | 78 (13%) |
| … blind, per 100 steps | 5.0 | 2.6 |
| … blind, hidden by stub / by drop | 0 / 148 | 35 / 43 |
| runs with at least one blind rewrite | 24/42 | 24/42 |
| placeholder copies (counted apart) | 0 | 15 |
| blind .py rewrites compared / dropping ≥1 public name | 86 / 31 (36%) | 49 / 13 (27%) |
| &nbsp;&nbsp;names dropped / not defined anywhere in the final workspace | 83 / 67 | 42 / 20 |
| informed (file visible) .py rewrites compared / dropping ≥1 public name | 244 / 22 (9%) | 289 / 25 (9%) |
| &nbsp;&nbsp;names dropped / not defined anywhere in the final workspace | 77 / 36 | 47 / 29 |

## 3. Steps with an interface error, 10 steps before vs after each trigger

| trigger | n | before (mean of 10) | after (mean of 10) | after − before |
|---|---|---|---|---|
| A summary | 112 | 1.05 | 1.21 | +0.15 |
| E elision alone | 54 | 1.20 | 1.20 | +0.00 |
| E elision + summary | 73 | 1.01 | 0.97 | -0.04 |

Only triggers with 10 later steps in the run are counted.

## What this says for EM and ED

- **A stub rarely sends the agent back.** In E, 52 reads went to files hidden by a stub (21 interface lookups, 1.2 reads per run). Most hidden-file reads in E (155 of 207) came after a summary fallback had dropped the turns, which is A's situation too (195 reads, all after drops).
- **Interface lookups are about half of hidden-file reads in both arms** (52% in E, 54% in A; 3.6 and 3.5 per 100 steps). They are small: ≈ 1,973 tokens per E run in all, less than one copy of the 2.4k-token map EM would put in every request. EM cannot pay for itself by replacing lookups; it could only pay by preventing mistakes.
- **The mistake it would prevent is the blind rewrite.** A rewrite made while the file is hidden drops at least one public name 27% (E) and 36% (A) of the time, against 9% for a rewrite made with the file in view. E made half as many blind rewrites as A (2.6 vs 5.0 per 100 steps). Blind rewrites of stub-hidden files lost 13 names for good over 42 E runs; blind rewrites after A's drops lost 67 over 42 A runs.
- **Interface errors do not rise after an elision** (+0.00 steps with one per 10 steps, vs +0.15 after A's summaries).
- **By the report's rule** (if lookups and blind rewrites are rare under E, EM has little to fix and ED goes first): what a stub alone causes is rare, and most of what is left follows the summary fallback, which is the step ED replaces. ED, on an E whose stub cannot be copied, goes first. A map is more likely to matter where turns are dropped, as in A, where blind rewrites lose the most names; that is a different comparison (A + map vs A).

Limits: the lookup / edit-preparation split is a heuristic on the next write; files read through a Python script are not counted as reads; a name missing from the final workspace may not be one the spec requires. Post hoc and descriptive throughout.

