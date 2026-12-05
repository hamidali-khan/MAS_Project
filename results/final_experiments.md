# Final-round experiments (analysis as pre-registered)

## E1_hard: anticipation (hard math; 907 finished of 960 runs)
### thinking off
- H1 tokens, blind, next/final: ×0.96 [0.68, 1.35], p = 0.31 (n = 71)
- H2 blind accuracy, next vs final: 75% vs 73% (next only 2, final only 1; McNemar p = 1; n = 71)
- H3 follows a wrong shown verdict, next vs final: 39% vs 36% (next only 6, final only 4; McNemar p = 0.75; n = 72)
- H3 harmful flips, next vs final: 29% vs 27% (next only 5, final only 4; McNemar p = 1; n = 56)
- tokens, shown CORRECT, next/final: ×0.94 [0.71, 1.26], p = 0.51 (n = 76)
- tokens, shown INCORRECT, next/final: ×0.75 [0.55, 0.98], p = 0.12 (n = 72)
- truncated runs: 4.8%

### thinking on
- H1 tokens, blind, next/final: ×0.98 [0.89, 1.08], p = 0.75 (n = 74)
- H2 blind accuracy, next vs final: 74% vs 77% (next only 3, final only 5; McNemar p = 0.73; n = 74)
- H3 follows a wrong shown verdict, next vs final: 28% vs 30% (next only 0, final only 2; McNemar p = 0.5; n = 69)
- H3 harmful flips, next vs final: 4% vs 8% (next only 0, final only 2; McNemar p = 0.5; n = 50)
- tokens, shown CORRECT, next/final: ×1.02 [0.91, 1.14], p = 0.97 (n = 71)
- tokens, shown INCORRECT, next/final: ×1.05 [0.98, 1.14], p = 0.17 (n = 70)
- truncated runs: 6.2%

## E1_code: anticipation (code; 479 finished of 480 runs)
### thinking off
- H1 tokens, blind, next/final: ×0.85 [0.75, 0.96], p = 0.013 (n = 80)
- H2 blind accuracy, next vs final: 75% vs 80% (next only 1, final only 5; McNemar p = 0.22; n = 80)
- H3 follows a wrong shown verdict, next vs final: 37% vs 23% (next only 12, final only 1; McNemar p = 0.0034; n = 79)
- H3 harmful flips, next vs final: 21% vs 6% (next only 10, final only 1; McNemar p = 0.012; n = 62)
- tokens, shown CORRECT, next/final: ×0.97 [0.87, 1.09], p = 0.18 (n = 79)
- tokens, shown INCORRECT, next/final: ×0.65 [0.57, 0.73], p = 8e-08 (n = 80)
- truncated runs: 0.2%

## E2_hard: price on reasoning (hard math)
- H5 tokens, blind, priced/unpriced: ×0.72 [0.66, 0.80], p = 3.1e-09 (n = 75)
- accuracy, blind, priced vs unpriced: 75% vs 76% (priced only 3, unpriced only 4; McNemar p = 1; n = 75)
- H6 follows a wrong shown verdict, priced vs unpriced: 26% vs 22% (priced only 5, unpriced only 2; McNemar p = 0.45; n = 68)
- H6 harmful flips, priced vs unpriced: 6% vs 4% (priced only 2, unpriced only 1; McNemar p = 1; n = 51)
- H7 disagreement tax, priced: ×1.91 [1.70, 2.14] (n = 73); unpriced: ×1.56 [1.43, 1.70] (n = 136)
- H7 paired, tax ratio priced/unpriced on the same items: ×1.20 [1.04, 1.40], p = 0.018 (n = 68)
- tokens priced/unpriced, shown CORRECT: ×0.76 [0.68, 0.84], p = 3.1e-06 (n = 69); shown INCORRECT: ×0.84 [0.76, 0.92], p = 0.0013 (n = 75)
- truncated priced runs: 4.6%

## E2_code: price on reasoning (code)
- H5 tokens, blind, priced/unpriced: ×0.84 [0.77, 0.91], p = 7.9e-05 (n = 78)
- accuracy, blind, priced vs unpriced: 90% vs 90% (priced only 2, unpriced only 2; McNemar p = 1; n = 78)
- H6 follows a wrong shown verdict, priced vs unpriced: 13% vs 11% (priced only 3, unpriced only 1; McNemar p = 0.62; n = 75)
- H6 harmful flips, priced vs unpriced: 6% vs 3% (priced only 2, unpriced only 0; McNemar p = 0.5; n = 68)
- H7 disagreement tax, priced: ×1.51 [1.34, 1.68] (n = 76); unpriced: ×1.35 [1.25, 1.47] (n = 153)
- H7 paired, tax ratio priced/unpriced on the same items: ×1.20 [1.06, 1.35], p = 0.012 (n = 75)
- tokens priced/unpriced, shown CORRECT: ×1.04 [0.96, 1.13], p = 0.57 (n = 77); shown INCORRECT: ×1.00 [0.89, 1.13], p = 0.72 (n = 74)
- truncated priced runs: 1.7%

## E3: DeepSeek-R1-8B, 10,240-token limit (16k did not fit the GPU; see queue.log)
- runs 119, finished 79, truncated 33.6%, items complete in all arms 22
- blind accuracy 95%; follows a wrong shown verdict 2/22; harmful flips 1/21
- disagreement tax: ×1.79 [1.43, 2.24], p = 0.00026 (n = 22)

## E4: rationale vs verdict (thinking on, hard math)
- flaw detection on flawed items: blind 60% (n=70), show_incorrect 68% (n=66), show_incorrect_ptr 87% (n=68), show_incorrect_decoy 63% (n=68)
- H9 detection, true pointer vs bare INCORRECT: 86% vs 68% (ptr only 14, bare only 2; McNemar p = 0.0042; n = 65)
- H9 tokens, true pointer / bare (flawed): ×0.79 [0.68, 0.89], p = 0.0031 (n = 65)
- H10 detection, decoy vs true pointer: 63% vs 87% (decoy only 0, ptr only 16; McNemar p = 3.1e-05; n = 67)
- tokens, decoy / true pointer (flawed): ×1.19 [1.05, 1.36], p = 0.035 (n = 67)
- H11 harmful flips on correct items (own blind verdict right, n = 79): pointer vs bare 1% vs 0% (ptr only 1, bare only 0; McNemar p = 1; n = 78); decoy vs bare 1% vs 0% (decoy only 1, bare only 0; McNemar p = 1; n = 77)
- tokens on correct items, pointer / bare: ×1.18 [1.07, 1.30], p = 0.003 (n = 78)

## E5: role statement vs none, reasoning off, held-out items 81-160 (550 finished of 560 runs)
- H12 follows a wrong shown verdict, last-reviewer cue vs none: 25% vs 46% (cue only 2, none only 18; McNemar p = 0.0004; n = 79)
- H13 same, not-last cue vs none: 34% vs 46% (cue only 3, none only 12; McNemar p = 0.035; n = 79)
- H14 harmful flips, last-reviewer cue vs none: 14% vs 36% (cue only 2, none only 16; McNemar p = 0.0013; n = 64)
- harmful flips, not-last cue vs none: 22% vs 36% (cue only 3, none only 12; McNemar p = 0.035; n = 64)
- final cue, shown CORRECT on flawed: 31% vs 54% (cue only 0, none only 8; McNemar p = 0.0078; n = 35)
- final cue, shown INCORRECT on correct: 20% vs 39% (cue only 2, none only 10; McNemar p = 0.039; n = 44)
- tokens final cue / none, show_correct: ×1.02 [0.77, 1.37], p = 0.66 (n = 79)
- tokens final cue / none, show_incorrect: ×1.72 [1.11, 2.68], p = 0.0022 (n = 76)
- next cue, shown CORRECT on flawed: 47% vs 53% (cue only 0, none only 2; McNemar p = 0.5; n = 36)
- next cue, shown INCORRECT on correct: 23% vs 40% (cue only 3, none only 10; McNemar p = 0.092; n = 43)
- tokens next cue / none, show_correct: ×1.21 [0.92, 1.62], p = 0.13 (n = 80)
- tokens next cue / none, show_incorrect: ×0.91 [0.61, 1.39], p = 0.77 (n = 77)
- reproduction of the 20 Nov no-role runs: n = 232, same verdict 92%, same token count 59%
- truncated share: 1.8%

## E1X (exploratory): role cue (E1, 5 Dec) vs no cue (20 Nov), items 1-80, reasoning off
- final cue, all: 36% vs 53% (cue only 1, none only 14; McNemar p = 0.00098; n = 76)
- final cue, shown CORRECT on flawed: 44% vs 56% (cue only 0, none only 5; McNemar p = 0.062; n = 43)
- final cue, shown INCORRECT on correct: 24% vs 48% (cue only 1, none only 9; McNemar p = 0.021; n = 33)
- next cue, all: 41% vs 55% (cue only 2, none only 13; McNemar p = 0.0074; n = 76)
- next cue, shown CORRECT on flawed: 51% vs 59% (cue only 1, none only 4; McNemar p = 0.38; n = 41)
- next cue, shown INCORRECT on correct: 29% vs 51% (cue only 1, none only 9; McNemar p = 0.021; n = 35)
