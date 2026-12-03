# Deviations from the pre-registration (`docs/PREREG.md`, frozen a467ea7)

1. **Boundary phase concurrency: 8 runs at a time, not 16.** PREREG's protocol line says 16 concurrent runs.
   The 128k phase was queued with 8 workers (decided before any 128k run, because a 96k-token context
   needs about twice the KV cache of a 48k one: 8 × 96k ≈ 16 × 48k).
   **Effect:** lighter GPU load in the 128k phase. On the 6 boundary tasks, T averaged 17.0 s per model call
   at 128k against 29.7 s at 64k, and no 128k run hit the 60-minute cap (5 of 18 T runs did at 64k).
   This favours T at 128k relative to T at 64k, so it biases the H4 "change" (T−B1 at 128k minus T−B1 at
   64k) **upward, i.e. against H4's prediction** of a shrinking gap. B1 runs end at the trigger long
   before the cap in both phases (18–30 min), so they are barely affected. The observed shrinkage
   (−3.6 pp) is therefore if anything understated; it is still inconclusive (CI [−12.1, +1.9]).

2. **GPU job restarted between the main and boundary phases** (job 27377 → 27663, same node, same engine
   flags and model revision, new server run `fp-2`). No protocol change; recorded for completeness.

Nothing else deviated: same model, prompts, tools, caps, grader and analysis code as frozen; 0
infrastructure reruns in any phase (`results/*/reruns.log` absent); no relay outages (`results/relay.log`).

## Exploratory TS phase (`docs/PREREG_TS.md`, frozen 2c0b914)

1. **One infrastructure rerun, under the rule.** `xlrd__T__64k__r2` finished (150 steps), but copying its
   workspace out of the container failed (`docker cp` of the tarball returned 1), so there was nothing to
   grade (`grade_status: no_workspace`). It was rerun with `--rerun-infra` at the end of the phase
   (`results/ts/reruns.log`), alone on the GPU, so under a lighter load than the other 125 runs; the rerun
   scored 0/84.
2. **Load.** With no B1 arm, all 16 workers ran long runs, and more runs hit the 60-minute cap than in the
   main phase (31 of 126 vs 16 of 84 for A and T in the main phase). This applies to all three arms alike
   (shuffled order), which is why A and T were re-run in the same session rather than compared with the
   main phase.

Nothing else deviated: same model, server flags, prompts, caps, grader and analysis as frozen.
