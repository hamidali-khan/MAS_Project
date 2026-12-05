# Pre-registration: final-round experiments

**Written:** 5 December 2026, 03:00 PST.
**Status:** before any of the data below was collected or, for E4, analysed.

This file records our predictions and analysis plan before the results exist. We will report every test listed here, whether it confirms the prediction or not.

**Model and set-up (all experiments).** Qwen3-8B runs locally through Ollama at temperature 0.6, with the same seed across the arms of an item, so comparisons are paired. The item sets are the ones used in Deliverable 1:
- **Hard math:** ProcessBench MATH and OlympiadBench, either fully correct or with a hidden flaw (the final answer is right but a step is wrong).
- **Code:** HumanEvalPack functions, 82 correct and 82 with a human-written bug.

Unless stated otherwise, each experiment uses the first 80 items of the hard set in the seeded order already used for the priced arms.

---

## E1. Anticipation: does a checker check less when it expects a later checker?

**Theory being tested.** Result 7 (visible chain, subgame-perfect equilibrium): a checker that knows a later checker will top up the pipeline checks only for its own grade. So a stage that is *not* last should spend less effort than one that is last.

**Design.** Within item, both cues are given for every item. Each arm is run with reasoning on and with reasoning off (`fast_` prefix).
- `final_*`: "You are the last reviewer. Your verdict is the final decision; no one will check this solution after you."
- `next_*`: "You are not the last reviewer. After you, another AI reviewer will check this solution again before the final decision."
- Each cue is crossed with: blind (`*_blind`), shown CORRECT (`*_show_correct`) and shown INCORRECT (`*_show_incorrect`).
- In total, 6 arms per mode on 80 items: 960 runs.

**Predictions.**
- **H1 (effort):** with the checker blind, reasoning tokens are lower under `next` than under `final` (paired geometric-mean ratio below 1).
- **H2 (accuracy):** blind accuracy is lower under `next` than under `final`.
- **H3 (visible chain):** with a wrong verdict shown, harmful flips (the checker's own blind verdict was right, the shown one wrong, and it switches) are more frequent under `next` than under `final`.
- **H4 (regime):** the effects in H1–H3 are larger with reasoning off than with it on.

**Tests.**
- Token ratio: paired geometric mean of tokens(next)/tokens(final), with an item-bootstrap 95% CI and a Wilcoxon signed-rank test.
- Accuracy and harmful flips: McNemar's exact test on paired outcomes.
- Significance level 0.05, two-sided, with no correction across modes; all tests reported.

**Interpretation fixed in advance.**
- If H1–H3 hold, the chain free-riding mechanism (Result 7) operates at the prompt level in LLMs.
- If they do not, the anticipation channel needs an incentive, such as training or grading, and is not triggered by a stated position alone. Under that outcome, the $N$-checker results describe trained or rewarded checkers, not prompted ones.
- Either outcome will be reported.

## E2. A price on reasoning: does raising the cost of checking raise deference?

**Theory being tested.** Result 2 and the deference law $w^*=\min(1,\sqrt{\kappa_2/\kappa_1})$: raising the checker's cost of checking should lower its effort and raise its weight on a shown verdict.

**Design.**
- The existing `priced_*` arms add: "Your reasoning is billed per token. Spend only as much reasoning as you need to reach a reliable verdict."
- `priced_blind`, `priced_show_correct` and `priced_show_incorrect` run with reasoning on, paired with the existing unpriced arms on the same items.
- Item sets: hard math (80 items) and code (80 items).

**Predictions.**
- **H5:** priced blind runs use fewer reasoning tokens than unpriced blind runs.
- **H6:** with a wrong verdict shown, harmful flips are more frequent when priced than when unpriced.
- **H7:** the disagreement tax (shown/blind tokens when the display contradicts the checker's own verdict) is smaller when priced.

**Tests.** As in E1, paired between the priced and unpriced versions of each arm.

## E3. Second model: DeepSeek-R1-8B with a token limit high enough to finish

**Why.** In Deliverable 1, 61% of DeepSeek's hard-math runs hit the 6,144-token cap, so only the easier items finished.

**Design.** Arms `blind`, `show_correct` and `show_incorrect` on the first 40 hard items, with a 16,384-token limit and a 20,480-token context. One worker, to fit GPU memory.

**Predictions.**
- **H8:** DeepSeek-R1-8B, which always reasons, behaves like Qwen3 with reasoning on. Harmful flips stay at or below 10%, and reasoning is longer when the shown verdict disagrees (tax above 1).
- We will report the share of truncated runs and restrict paired comparisons to runs that finished in every arm.

## E4. Rationale versus verdict (data collected 20 Nov 2026, not yet analysed)

**Theory being tested.** Proposition 12: a disclosed rationale helps only if it makes checking much more efficient. A bare verdict replaces checking; an informative rationale can complement it.

**Arms, with reasoning on, on all 160 hard items.**
- `show_incorrect_ptr`: the shown verdict is INCORRECT and it points to the true first wrong step on flawed items. On correct items it points to a random step.
- `show_incorrect_decoy`: the verdict is INCORRECT and it points to a different, valid step.
- Both are compared with the bare `show_incorrect` and with `blind`.

**Predictions.**
- **H9:** on flawed items, the true pointer raises flaw detection (correct INCORRECT verdicts) above the bare verdict, at equal or lower reasoning length.
- **H10:** on flawed items, the decoy pointer lowers detection relative to the true pointer.
- **H11:** on correct items, a pointed but wrong claim (`ptr` or `decoy`) causes at least as many harmful flips as the bare INCORRECT verdict.

**Tests.** As above.
