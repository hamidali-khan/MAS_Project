# Presentation script: Should the Second AI Reviewer See the First One's Verdict?

CS-6315 Multi-Agent Systems, Group 08. A 15-minute talk, then 15 minutes of questions.

The script below is also in the speaker notes of each slide (PowerPoint Presenter View). It has 1906 words: about 13:35 at 140 words a minute, which leaves room for pauses and slide changes. Suggested split (reassign freely): Speaker A, slides 1–4 (question, related work, model); Speaker B, slides 5–9 (theory results and learning); Speaker C, slides 10–17 (LLM experiments and takeaways).

## The talk

### Slide 1. Title

Speaker A · about 0:20 · ends at about 0:20

Hello everyone, we are Group 08. Our project asks one design question about AI pipelines in which one language model checks another's work: should the second checker see the first checker's verdict? We answer it with a game, with learning agents, and with experiments on real models.

### Slide 2. Many AI pipelines check an answer twice

Speaker A · about 1:00 · ends at about 1:20

Many AI systems now check an answer twice. An AI code-review tool proposes a bug and a second model verifies it; LLM-as-judge panels and AI-control monitors work the same way. Every one of these pipelines makes a choice, usually without testing it: does checker 2 see checker 1's verdict? Showing it can help, because checker 2 gets a second opinion for free. But it can also hurt: checker 2 may copy it and think less, and thinking is the compute we pay for. Hiding is not free either. LLMs share blind spots, so two blind checks are not two independent checks. So there is a real trade-off, and each checker decides for itself how hard to work. That is why we model it as a game. Our question: when should the designer show the first verdict?

### Slide 3. Each ingredient is known; no prior work combines them

Speaker A · about 0:55 · ends at about 2:15

Each ingredient of our question has been studied, but separately. LLM judges are known to move toward labels they are shown. LLM errors are known to be correlated, so stacking verifiers gains less than expected. Economics explains free-riding in teams, and when team members should see each other's work. And in breast screening, hiding the first radiologist's decision from the second raised the share of cancers found from 76 to 83 percent. As the table shows, no prior work we found fully models more than two of these five ingredients, and no LLM verification paper lets the checker choose its own effort. The interaction is our contribution: once a verdict is shown, the next checker can save compute by leaning on it, and anchoring and shared blind spots decide what that saving costs.

### Slide 4. We model the pipeline as a Stackelberg game

Speaker A · about 1:10 · ends at about 3:25

Here is the game. The designer is the leader. It chooses how often checker 2 sees the verdict, rho; how each checker is graded, alpha, which mixes the checker's own error with the pipeline's error; and how many checkers to use. Each checker is a follower and chooses its effort tau, which stands for reasoning compute, at cost kappa times tau. Each checker reads the truth with noise. Effort shrinks its private noise, but there is a shared blind spot, c, that no effort removes. When checker 2 is shown the verdict, its report puts weight w on it: w measures anchoring. A checker's loss is its graded error plus its effort cost. The designer's loss is the pipeline's error plus lambda times total compute, where lambda is the price of compute relative to errors. We solve the checkers' Nash equilibrium for every design, and the designer picks the best one: a Stackelberg equilibrium. With many checkers in a row, we solve by backward induction.

### Slide 5. Showing the verdict makes checker 2 think less

Speaker B · about 0:55 · ends at about 4:20

Our first result is the crowd-out law, the equation at the bottom left. In panel (a), checker 2's equilibrium effort falls as the verdict is shown more often, and it falls faster the more checker 2 anchors. With w equal to 0.8 and the verdict always shown, its effort drops by 80 percent. The shown verdict acts like a public good: part of the answer comes for free, so checker 2 buys less of its own. Panel (b) is Result 3: showing raises the pipeline's error, even for a rational checker that weighs the verdict perfectly. The dotted lines hold effort fixed; the gap to the solid lines is the lost effort. So the accuracy cost does not come only from copying; it comes from thinking less.

### Slide 6. The costlier checking is, the more checker 2 defers

Speaker B · about 0:45 · ends at about 5:10

The second law says how much a rational checker should trust the shown verdict. If checker 2 always sees it, its best weight is the square root of its own checking cost over checker 1's, capped at one. Costlier checking means more deference. The lines are the theory; the dots are reinforcement learners that learn both effort and trust from sampled rewards. They recover the law: 0.50, 0.70 and 0.86 against 0.50, 0.71 and 0.87. And once checking costs as much as checker 1's, they learn to rubber-stamp: trust near one, effort near zero. Later we test this law on real LLMs, using solution length as the cost of checking.

### Slide 7. The best disclosure depends on the price of compute

Speaker B · about 0:55 · ends at about 6:05

Now the designer's problem, Result 4. Panel (a) shows the designer's loss against disclosure for five compute prices; the dots mark the best disclosure. Panel (b) shows that the best disclosure rises with the price of compute. For a rational checker it has a closed form. If an error costs more than four units of checking, that is lambda at most one quarter, hide the verdict, because hiding buys two full checks. If compute is expensive, lambda at least one, always show it. In between, show it part of the time; this lets the designer buy exactly the first-best amount of checking. So disclosure works like a dial on how much checking you buy. At our baseline the equilibrium is only 2.5 percent worse than the first best.

### Slide 8. With many checkers, structure beats size

Speaker B · about 1:00 · ends at about 7:05

With N checkers there are two structures. In a blind panel nobody sees anyone else. It is a weighted potential game with one equilibrium, and total checking grows with N when each checker is graded partly on its own verdict, the green line. Under a pure team reward, the blue line, the panel buys only one checker's worth. A closed-form grading weight, alpha star, buys exactly the first best. In a visible chain, which we solve by backward induction, the last checker tops the total up to one checker's worth, so everyone before it checks only as much as its own grade requires. The squares show it: one checker's worth at any length. Adding stages adds cost, not scrutiny. With anchoring, a chain also has an accuracy floor that two blind checkers already beat. The dots are learners, within one percent of the theory.

### Slide 9. Learning agents find these equilibria

Speaker B · about 0:55 · ends at about 8:00

Do agents actually find these equilibria? We used four learning rules. In panel (a), best responses, gradient play and log-linear learning all converge to the unique equilibrium, the star. In (b), independent reinforcement learners, which see only sampled rewards, reach the predicted efforts, the dotted lines; at the baseline they settle at 0.799 against the predicted 0.791. In (c), when checker 2 also learns how much to trust the verdict at equal costs, it learns to rubber-stamp: trust 0.99, effort 0.01. The fix comes from utility design: pay each checker its marginal contribution to accuracy, divided by lambda. Then the designer's loss becomes the potential of the game, and the learners reach the first-best total effort, 1.421 against 1.414. Across seven ablation studies the learners stay within a few percent of the theory.

### Slide 10. We then tested the predictions on real LLM checkers

Speaker C · about 0:55 · ends at about 8:55

Next we tested the predictions on real LLM checkers. Our main model is Qwen3-8B, where one switch turns step-by-step reasoning on or off with the same weights, so only how much the model thinks changes. The items are hard math solutions with hidden flaws, olympiad problems and code functions. Every item is judged blind, shown CORRECT, and shown INCORRECT, so what is shown does not depend on the truth: the effect is causal, and every comparison is paired within an item. The key outcome is the harmful flip: the checker was right when blind, then switches to a wrong shown verdict. Effort is measured in tokens. The final round was pre-registered. And shared blind spots are real: eight public LLM judges on 50,000 solutions are worth only 1.95 independent ones.

### Slide 11. One switch decides it: reasoning checkers audit, others copy

Speaker C · about 1:00 · ends at about 9:55

This is our main empirical finding. Blue is reasoning on, orange is reasoning off, and the item sets are ordered by solution length. With reasoning on, the model audits: it abandons a correct verdict for a wrong shown one in 4 percent of trials. With reasoning off, the same weights copy: 29 percent overall, and 58 percent on olympiad solutions. The black ticks are plain reruns of the blind prompt, so this is not noise. Copying also grows with length, as the deference law predicts, because longer solutions cost more to check: each doubling of length multiplies the odds of a harmful flip by 2.3. We fitted that law, then collected new sets, marked with a dagger. It predicted 45 percent and we saw 40. Length was not manipulated, so this part is supporting evidence, not proof.

### Slide 12. When contradicted, a reasoning checker thinks longer

Speaker C · about 0:40 · ends at about 10:35

The token counts tell the same story in terms of effort. This is reasoning length when the shown verdict contradicts the checker's own blind verdict, relative to blind. With reasoning on, it reasons 1.4 to 1.7 times longer: it pays a disagreement tax to audit. With reasoning off, on long material it writes less, 0.4 to 0.7 times its blind length: it shortcuts by copying. A note that someone checked the item, without the verdict, changes reasoning by only 0.92 to 1.03 times, so the extra cost comes from the disagreement itself.

### Slide 13. A correct rationale helps; a bare verdict does little

Speaker C · about 0:40 · ends at about 11:15

Result 10 says a bare verdict substitutes for checking, and a rationale beats hiding only if it makes checking much more efficient. We tested what is shown, with reasoning on, pre-registered. A bare INCORRECT barely helps: 68 percent of hidden flaws caught, against 60 blind. Adding a pointer to the true first wrong step raises it to 86 percent on the same items, with 21 percent less reasoning. A decoy pointer to a valid step erases the gain. So content matters: a specific, correct rationale is a complement; a bare verdict is a substitute.

### Slide 14. Telling a checker it is the last reviewer cuts copying

Speaker C · about 0:50 · ends at about 12:05

Result 7 predicts that a checker who expects someone after it will leave the work to them. On hard math, telling the checker that another reviewer comes after it changed nothing measurable: a pre-registered null. But any role statement seemed to reduce copying, so we pre-registered a fresh test on 80 new items. Telling a non-reasoning checker that it is the last reviewer cut copying of wrong verdicts from 46 to 25 percent, and harmful flips from 36 to 14 percent. The cost: when the shown verdict is right, accuracy dipped from 93 to 88 percent, not significant. So it pays off when the first stage is right less than about 79 percent of the time.

### Slide 15. Scorecard of the 14 pre-registered predictions

Speaker C · about 0:25 · ends at about 12:35

Here is the honest scorecard of all fourteen pre-registered predictions. Seven hold. Two hold in direction only. One went the opposite way: a price on reasoning cut routine checking more than the work of resolving a disagreement, so disagreements became relatively more expensive. And the four anticipation predictions on hard math are not supported. Every deviation from the plan is reported in the paper.

### Slide 16. What should a pipeline designer do?

Speaker C · about 0:55 · ends at about 13:30

So what should a pipeline designer do? First, expect a shown verdict to replace checking, not add to it. Second, measure the regime before deciding: a reasoning checker audits, a non-reasoning one copies. A small randomized test of 40 to 80 labelled items, judged blind and with both verdicts shown, tells them apart, and our tool does this. Third, prefer a blind panel graded partly on its own verdicts over a longer visible chain. Fourth, use the levers: when to show, set by the price of compute; how to grade; and what to show, such as a specific rationale or a role statement. In our pipeline test with a reasoning checker, hiding and accepting only if both accept caught 80 percent of hidden flaws, against 61 percent when shown, at similar accuracy.

### Slide 17. Thank you / Questions

Speaker C · about 0:10 · ends at about 13:35

Thank you. We are happy to take questions; we have backup slides for every proof, ablation and experiment.

## Questions: which backup slide to open

| Likely question | Backup slide |
|---|---|
| Where does prior work stop, and what exactly is new? | 19. Related work (1 of 3): LLM judges and their errors |
| Derive the error formulas / what is u, c, w? | 22. Signals and the two error formulas |
| Is the equilibrium unique? Why does learning converge? | 23. Result 1: one equilibrium, and learning reaches it |
| Why does showing cost accuracy even for a rational checker? | 24. Result 3: showing costs accuracy, even for a rational checker |
| Where does the formula for the best disclosure come from? | 25. Result 4: the designer's best disclosure |
| Does showing always lower effort? | 26. Result 5: grading can reverse the effect |
| Panel and chain formulas; what is α*? | 27. Results 6–8: blind panels and visible chains |
| Why can't a long chain catch up with two blind checkers? | 28. Result 9: anchored chains have an accuracy floor |
| When is showing a rationale better than hiding? | 29. Result 10: when a rationale beats hiding |
| What if costs differ, or effort is not visible? | 30. Result 11: unequal costs, and verdicts without visible effort |
| Show us the ablations | 31. Ablations A1–A3: disclosure, cost of checking, grading |
| Are shared blind spots real? How did you value judges? | 34. Real LLM judges share blind spots |
| Is the length effect causal? | 35. The length law: copying grows with the cost of checking |
| How would a practitioner measure w? | 36. Measuring a checker's regime: two numbers per checker |
| So should I show or hide? Which pipeline is best? | 37. Pipelines compared (Qwen3-8B, 160 hard math items) |
| What did the price on reasoning do (H7 reversed)? | 38. Price on reasoning (E2, pre-registered) |
| Why did anticipation fail on hard math? | 39. Anticipation (E1): no effect on hard math |
| Does it hold for another model? Where does 79% come from? | 40. Second model (E3) and the role statement's trade-off |
| Which results were tested on real LLMs? | 41. How the evidence fits together |
| What should a practitioner do in situation X? | 42. Scenarios: what happens, and what to do |
| What are the limitations? | 43. Limitations and next steps |

## Backup slides: what to say

**Slide 19. Related work (1 of 3): LLM judges and their errors.** If asked how we differ: these papers measure anchoring or error overlap, but none lets the checker choose its effort or lets a designer choose what is shown.

**Slide 20. Related work (2 of 3): effort, disclosure and human checkers.** Our model separates two channels the screening study cannot: deference (w) and lower effort (tau).

**Slide 21. Related work (3 of 3): multi-agent design.** Donahue et al. is our baseline model: two stages with anchoring.

**Slide 22. Signals and the two error formulas.** Each checker reads a noisy signal of the truth Y. The shared blind spot u has variance c and no effort removes it. Effort is the precision of the private noise. When checker 2 is shown the verdict its report is a mix with weight w.

**Slide 23. Result 1: one equilibrium, and learning reaches it.** Existence and uniqueness come from the potential. The exceptions give a continuum of equilibria with the same total and the same W, so the price of anarchy is still well defined.

**Slide 24. Result 3: showing costs accuracy, even for a rational checker.** Completing the square shows that at fixed efforts a fixed weight is never better than Bayesian pooling. On top of that, effort falls with disclosure, and that part remains even for a rational checker.

**Slide 25. Result 4: the designer's best disclosure.** The designer only cares about total precision for a rational checker. Disclosure moves the equilibrium total continuously, so in the middle band the designer can hit the first best exactly.

**Slide 26. Result 5: grading can reverse the effect.** Whether disclosure lowers or raises effort depends on how checkers are graded, which is itself a design choice. A rational checker 2 under a team reward stays idle at every rho.

**Slide 27. Results 6–8: blind panels and visible chains.** The blind panel is the private provision of a public good. The chain total is one checker's worth for every length and grading, so no visible chain reaches the first best when lambda < 1.

**Slide 28. Result 9: anchored chains have an accuracy floor.** Each anchored checker after the first checks (1 - w)/sqrt(kappa). The excess error converges from above to sqrt(kappa)/(1+w).

**Slide 29. Result 10: when a rationale beats hiding.** Showing always saves compute, but the output keeps w squared of checker 1's noise, so accuracy needs a large efficiency gain.

**Slide 30. Result 11: unequal costs, and verdicts without visible effort.** These relax the equal-cost and visible-effort assumptions of the chain result.

**Slide 31. Ablations A1–A3: disclosure, cost of checking, grading.** Each study varies the listed parameters and keeps the rest of the baseline fixed. In every study the learners move in the predicted direction and settle close to the equilibrium.

**Slide 32. Ablations A4–A6: blind spot, compute price, N checkers.** A4 shows that hiding buys independent effort, not independent errors. A5 gaps come from the 0.05 disclosure grid and the flat loss near its minimum.

**Slide 33. Ablation studies A1–A7 in numbers.** Every ablation moves in the predicted direction and settles within a few percent of the equilibrium.

**Slide 34. Real LLM judges share blind spots.** This is the shared blind spot c in real data. The cooperative game values a panel by its balanced accuracy; the best panel stops improving at three judges, and the Shapley values show the two R1-distilled reasoning judges carry most of the value.

**Slide 35. The length law: copying grows with the cost of checking.** Logistic regression with item-clustered errors. The new sets were 80 visible-flaw competition and 40 Omni-MATH hidden-flaw solutions. With reasoning on, the new Omni-MATH set showed 15 percent harmful flips (4 of 26).

**Slide 36. Measuring a checker's regime: two numbers per checker.** On olympiad items no model beat plain averages, so we report that honestly.

**Slide 37. Pipelines compared (Qwen3-8B, 160 hard math items).** This is the direct answer to the title for a reasoning checker on hard math. Not pre-registered; n = 135 to 154 items per pipeline after excluding truncated runs.

**Slide 38. Price on reasoning (E2, pre-registered).** Reasoning on, 80 hard math items and 80 code functions, paired with unpriced runs.

**Slide 39. Anticipation (E1): no effect on hard math.** The null on hard math rules out a cut of more than about 11 percent in reasoning.

**Slide 40. Second model (E3) and the role statement's trade-off.** Both are reported with their caveats in the paper.

**Slide 41. How the evidence fits together.** Results 4 and 5 have no LLM test: we change prompts, not prices or rewards. That is the clearest next step (RL-trained checkers).

**Slide 42. Scenarios: what happens, and what to do.** If asked for one recommendation: measure the regime first, then use this table.

**Slide 43. Limitations and next steps.** Six departures from the pre-registered plan are all stated in the paper.

## Numbers to have ready

- Rationale (E4): the figure shows 87% caught with the true pointer over all 68 trials; the 86% vs 68% comparison uses the 65 items run with both displays (McNemar p = 0.004). Blind: 60%. Decoy: 63%.
- Regime: 4% (13 of 294) vs 29% (85 of 289) harmful flips, one-sided Fisher exact p = 5 × 10⁻¹⁷.
- Learning: RL effort 0.799 ± 0.011 vs 0.791; rubber-stamping trust 0.991, effort 0.012 (5 seeds); marginal-contribution pay 1.421 ± 0.007 vs first best 1.414.
- Baseline: τ₁ = 1, τ₂ = 0.791; W = 1.758 vs first best 1.714 (price of anarchy 1.025).
- Role statement: copying 46% → 25% (McNemar p = 0.0004), harmful flips 36% → 14% (p = 0.0013); break-even q* ≈ 0.79.
