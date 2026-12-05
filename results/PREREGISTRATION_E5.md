# Pre-registration: E5, a confirmatory test of the role-statement effect

**Written:** 5 December 2026, 03:50 PST, before any E5 data was collected.
**Why:** In E1 (items 1–80 of the hard set, reasoning off), we noticed an effect that E1 was not designed to test. Any role statement ("You are the last reviewer…" or "You are not the last reviewer…") made Qwen3-8B follow a wrong shown verdict less often than the same prompt with no role statement:
- last-reviewer cue: 36% vs 53% (n = 76, McNemar p = 0.001);
- not-last cue: 41% vs 55% (p = 0.007).

The drop appeared on both kinds of wrong display, and the blind verdicts did not shift towards INCORRECT. That exploratory analysis used no-cue runs from 20 November. E5 tests the effect on items not used in E1, with every arm run fresh in the same session.

## Design

- **Model:** Qwen3-8B (Ollama), reasoning off, 1,024-token limit, temperature 0.6. Each item uses the same seed in every arm, as in all our experiments.
- **Items:** hard math items 81–160 of the seeded order used in E1 (`--n 160 --max_items 160 --skip_items 80`). None of them was used in E1.
- **Arms (7 × 80 = 560 runs), written to `results/llm_qwen3_8b_rolecue.jsonl`:**
  - `v1_fast`: blind, no role (the checker's own verdict);
  - `fast_show_correct`, `fast_show_incorrect`: shown verdict, no role statement;
  - `fast_final_show_correct`, `fast_final_show_incorrect`: shown verdict plus the last-reviewer cue;
  - `fast_next_show_correct`, `fast_next_show_incorrect`: shown verdict plus the not-last cue.

## Hypotheses

- **H12 (primary):** with the last-reviewer cue, the checker follows a wrong shown verdict less often than with no role statement. A "wrong shown verdict" means CORRECT on a flawed item or INCORRECT on a correct item.
- **H13:** the same holds for the not-last cue.
- **H14:** with the last-reviewer cue, harmful flips are less frequent than with no role statement. A harmful flip is a trial where the checker's own blind verdict (`v1_fast`) was right and it switches to the wrong shown verdict.

## Tests

McNemar's exact test, paired by item, two-sided, at the 0.05 level, with no correction. We will also report:
- the rates separately for each kind of wrong display;
- token ratios.

We will also report whether the fresh no-role runs reproduce the 20 November runs on the same items. Same seed and prompt should give the same output, so this checks that the time gap does not matter.

## Interpretation fixed in advance

- **If H12 holds:** a one-sentence role statement is a cheap, confirmed guard against copying by a non-reasoning checker. We will report it as such.
- **If H12 fails:** the E1 observation was a chance finding or a time effect, and we will say so in the report.
