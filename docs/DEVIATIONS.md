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
