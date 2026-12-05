# Errata to PREREGISTRATION_final.md

Written 5 December 2026, 04:10 PST. The pre-registration file is left unchanged so that its SHA-256 fingerprint still matches. These corrections were found by our own audit.

1. **E4 had an interim analysis.** The E4 header says the data was "collected 20 Nov 2026, not yet analysed". That is wrong. On 20 November, `results/hypothesis_tests.md` already held an interim analysis of the first 41 flawed items:
   - true pointer vs bare INCORRECT: 65.9% → 87.8%, p = 0.002, tokens ×0.70;
   - decoy pointer: 67.5% → 72.5%, n.s.

   Predictions H9 and H10 were therefore informed by that look. The full E4 analysis covers all 160 items, about 65 paired flawed items per comparison. It is a confirmation of an effect already seen, not a blind test, and the report says so.

2. **Eight priced runs predate the pre-registration.** For E2, 8 of the 240 priced runs on hard math (3 items) were collected on 20 November, before the earlier queue was stopped. They were not analysed before the pre-registration was written.

3. **Effort predictions for E3 were informed by earlier data.** The earlier 6,144-token DeepSeek-R1-8B runs, which were mostly truncated on hard items, were known when H8 was written.

4. **E3 ran with a lower token limit.** At the pre-registered 16,384-token limit and 20,480 context, DeepSeek-R1-8B did not fit on our 8 GB GPU (28 of 37 layers on the GPU, about 24 hours for 120 runs). We stopped it before any run finished and reran it with a 10,240-token limit and a 12,288 context (`results/llm_dsr1_8b_hard_10k.jsonl`). The report gives the share of runs that hit the limit.

5. **The paired H7 test was coded after seeing the unpaired numbers.** The pre-registration says E2 tests are "paired between the priced and unpriced versions", but the first analysis computed the disagreement tax separately for each condition. We added the paired per-item test after seeing those unpaired values. Both versions point the same way: the tax rose when priced.

6. **The code-review anticipation run is an extension.** It was in the run schedule (`llm_exp/queue12.sh`, written 26 seconds after this file and before any data), but the E1 section of the pre-registration lists only hard math. The report labels it as a planned extension.
