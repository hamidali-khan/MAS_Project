**Out-of-sample model comparison** (5-fold over items, 5 repeats; held-out weighted moment loss, lower is better). The anchor-or-audit family predicts held-out items best in 3 of 8 cells.

| cell | items | raw moments (noise floor) | anchor-only | audit-only | anchor+audit | drift-bias | copy-mixture | best | best rival − best family (range over repeats) |
|---|---|---|---|---|---|---|---|---|---|
| MATH / visible · thinking | 50 | 5.70 | 14.84 | 5.16 | 5.40 | 9.93 | 5.26 | audit-only (100% of repeats) | copy-mixture: +0.10 [+0.08, +0.12] |
| MATH / hidden · thinking | 71 | 29.05 | 37.01 | 27.93 | 28.28 | 33.50 | 28.11 | audit-only (80% of repeats) | copy-mixture: +0.18 [+0.00, +0.34] |
| OlympiadBench / hidden · thinking | 65 | 35.43 | 41.42 | 38.82 | 40.29 | 36.36 | 39.10 | drift-bias (100% of repeats) | drift-bias: -2.46 [-2.91, -1.91] |
| HumanEval / code · thinking | 149 | 16.49 | 25.66 | 18.72 | 16.02 | 23.86 | 17.28 | anchor+audit (100% of repeats) | copy-mixture: +1.26 [+0.55, +1.69] |
| MATH / visible · thinking off | 54 | 112.16 | 122.16 | 126.62 | 110.23 | 122.98 | 92.56 | copy-mixture (100% of repeats) | copy-mixture: -17.67 [-29.69, -11.19] |
| MATH / hidden · thinking off | 77 | 106.96 | 125.48 | 152.42 | 116.27 | 148.07 | 107.24 | copy-mixture (100% of repeats) | copy-mixture: -9.03 [-14.80, -6.13] |
| OlympiadBench / hidden · thinking off | 76 | 140.24 | 145.90 | 358.63 | 147.08 | 162.97 | 143.19 | copy-mixture (60% of repeats) | copy-mixture: -2.71 [-6.66, +1.02] |
| HumanEval / code · thinking off | 164 | 37.03 | 35.33 | 44.27 | 33.94 | 32.36 | 36.40 | drift-bias (80% of repeats) | drift-bias: -1.59 [-4.17, +1.03] |
