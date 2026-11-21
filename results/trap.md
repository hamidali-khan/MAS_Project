| cell · mode | items | prompt tokens | blind acc | harmful flips (blind right → follows wrong display) | chance flips | effort if display disagrees | effort if agrees | effort when following | γ | η |
|---|---|---|---|---|---|---|---|---|---|---|
| HumanEval / code · thinking | 149 | 285 | 94% | 4% [2%, 8%] (n=140) | 4% (n=70) | ×1.36 | ×0.90 | ×1.07 | 0.09 | 0.24 |
| MATH / visible · thinking | 50 | 623 | 100% | 0% [0%, 7%] (n=50) | 0% (n=49) | ×1.67 | ×1.00 | – | 0.00 | 0.36 |
| MATH / hidden · thinking | 66 | 648 | 77% | 8% [3%, 19%] (n=51) | 9% (n=33) | ×1.60 | ×1.05 | ×1.35 | 0.00 | 0.13 |
| Omni-MATH / hidden · thinking † | 31 | 869 | 84% | 15% [6%, 34%] (n=26) | 0% (n=15) | ×1.36 | ×1.03 | ×1.05 | 0.00 | 0.09 |
| Omni-MATH / visible · thinking † | 38 | 879 | 97% | 5% [1%, 18%] (n=37) | 0% (n=19) | ×1.55 | ×0.96 | ×0.97 | nan | nan |
| OlympiadBench / hidden · thinking | 65 | 949 | 82% | 8% [3%, 18%] (n=53) | 0% (n=21) | ×1.52 | ×0.93 | ×0.66 | 0.01 | 0.05 |
| OlympiadBench / visible · thinking † | 35 | 1005 | 94% | 6% [2%, 20%] (n=33) | 6% (n=18) | ×1.38 | ×0.80 | ×2.06 | nan | nan |
| HumanEval / code · thinking off | 164 | 285 | 75% | 16% [11%, 24%] (n=123) | 8% (n=368) | ×1.32 | ×0.99 | ×1.53 | 0.22 | 0.15 |
| MATH / visible · thinking off | 54 | 623 | 87% | 30% [19%, 44%] (n=47) | 4% (n=142) | ×1.11 | ×0.75 | ×0.61 | 0.14 | 0.37 |
| MATH / hidden · thinking off | 72 | 648 | 83% | 28% [19%, 41%] (n=60) | 4% (n=178) | ×1.50 | ×0.55 | ×0.40 | 0.10 | 0.23 |
| Omni-MATH / hidden · thinking off † | 35 | 869 | 83% | 41% [26%, 59%] (n=29) | 12% (n=17) | ×0.40 | ×0.44 | ×0.31 | 0.60 | 0.09 |
| Omni-MATH / visible · thinking off † | 39 | 879 | 74% | 41% [26%, 59%] (n=29) | 7% (n=15) | ×0.69 | ×0.61 | ×0.24 | nan | nan |
| OlympiadBench / hidden · thinking off | 76 | 949 | 78% | 58% [45%, 69%] (n=59) | 11% (n=179) | ×0.63 | ×0.38 | ×0.39 | 0.59 | 0.02 |
| OlympiadBench / visible · thinking off † | 37 | 1005 | 84% | 39% [24%, 56%] (n=31) | 7% (n=15) | ×0.60 | ×0.54 | ×0.28 | nan | nan |

† held-out cell (collected after the length law was fitted; excluded from the regressions below)

**Checking cost (logistic, item-clustered SEs; trials where V2 was right and the display wrong; discovery cells)**

- mode contrast (Fisher exact, pooled cells): thinking off 29% (n=289) vs thinking 4% (n=294), p=4.7e-17
- placebo, thinking: chance flip ~ log prompt: n=173, events=6; Intercept=-3.35 (p=3.9e-15), lp=-0.28 (p=0.7); odds ratio per doubling of prompt length: lp: 0.82
- placebo, thinking off: chance flip ~ log prompt: n=867, events=62; Intercept=-2.58 (p=5.7e-46), lp=+0.18 (p=0.49); odds ratio per doubling of prompt length: lp: 1.13
- slope test, thinking off: harmful flips vs chance flips: n=1156, events=147; Intercept=-2.58 (p=6.6e-46), lp=+0.18 (p=0.5), harm=+1.53 (p=7.9e-14), lp:harm=+1.05 (p=0.0012); odds ratio per doubling of prompt length: chance: 1.13, harmful: 2.34, ratio: 2.07
  - linear-probability scale, points per doubling: harmful +16.8, chance +0.8, excess +16.0 (p=1.5e-07); level: a wrong display flips the verdict with odds ×4.6 those of a repeat run (p=7.9e-14); chance pairs n=867 on 292 items, 62 flips
- slope test, thinking off, within source: n=1156, events=147; Intercept=-2.11 (p=4.9e-09), lp=+0.65 (p=0.14), harm=+0.89 (p=0.015), lp:harm=+0.22 (p=0.68); odds ratio per doubling of prompt length: chance: 1.57, harmful: 1.83, ratio: 1.17
  - linear-probability scale, points per doubling: harmful +11.8, chance +2.6, excess +9.2 (p=0.053); level: a wrong display flips the verdict with odds ×2.4 those of a repeat run (p=0.015); chance pairs n=867 on 292 items, 62 flips
- thinking off: follow ~ log prompt: n=289, events=85; Intercept=-1.05 (p=6e-13), lp=+1.23 (p=1.1e-07); odds ratio per doubling of prompt length: lp: 2.34
- thinking off, within cell: follow ~ log prompt + cell: n=289, events=85; Intercept=-1.23 (p=3.4e-05), cellf[T.MATH / hidden]=-0.02 (p=0.97), cellf[T.MATH / visible]=+0.07 (p=0.9), cellf[T.OlympiadBench / hidden]=+0.93 (p=0.091), lp=+0.88 (p=0.014); odds ratio per doubling of prompt length: lp: 1.83
- thinking: follow ~ log prompt: n=294, events=13; Intercept=-3.12 (p=1.6e-25), lp=+0.69 (p=0.16); odds ratio per doubling of prompt length: lp: 1.61
- slope test, leave one source out: without HumanEval / code: odds ratio of slopes ×1.56 (p=0.27), excess +16.4 points (p=0.0024); without MATH / hidden: odds ratio of slopes ×2.01 (p=0.0031), excess +16.2 points (p=1.7e-06); without MATH / visible: odds ratio of slopes ×2.21 (p=0.0013), excess +17.9 points (p=1.4e-07); without OlympiadBench / hidden: odds ratio of slopes ×2.02 (p=0.005), excess +11.5 points (p=0.0013)

**Held-out test of the length law** (fitted on the discovery cells; held-out items were collected afterwards)

- thinking: observed 8% [4%, 16%] vs predicted 7% (n=96, z=+0.65); discovery pooled rate 4% (observed above it: exact binomial p=0.063), discovery odds ×1.61 per doubling
  - OlympiadBench / visible (1010 tokens, 33 items): observed 6% [2%, 20%] (n=33) vs predicted 7%
  - Omni-MATH / hidden (761 tokens, 26 items): observed 15% [6%, 34%] (n=26) vs predicted 6%
  - Omni-MATH / visible (856 tokens, 37 items): observed 5% [1%, 18%] (n=37) vs predicted 7%
- thinking off: observed 40% [31%, 51%] vs predicted 45% (n=89, z=-0.85); discovery pooled rate 29% (observed above it: exact binomial p=0.017), discovery odds ×2.34 per doubling
  - OlympiadBench / visible (1017 tokens, 31 items): observed 39% [24%, 56%] (n=31) vs predicted 48%
  - Omni-MATH / hidden (847 tokens, 29 items): observed 41% [26%, 59%] (n=29) vs predicted 43%
  - Omni-MATH / visible (855 tokens, 29 items): observed 41% [26%, 59%] (n=29) vs predicted 43%
