# Should the Second AI Reviewer See the First One's Verdict?

**A game-theoretic model of multi-step LLM verification**
CS-6315 Multi-Agent Systems, Group 08: Muhammad Farooq, Muhammad Usman Zahid, Hamid Ali Khan

AI systems now use large language models (LLMs) to check the work of other LLMs, often with two or more checkers in a row. The designer of such a pipeline must decide whether a later checker sees the earlier checker's verdict. Showing it saves work, but the later checker may copy the verdict instead of checking. Hiding it does not make the checks fully independent either, because LLMs share blind spots.

We model this as a Stackelberg game. A designer chooses what each checker sees, how many checkers to use and how each is graded. Each checker then chooses how much reasoning effort to spend. We solve the game for two and for N checkers, compute the equilibria with four learning rules (including multi-agent reinforcement learning), run ablation studies over every parameter, and test the predictions with pre-registered randomized experiments on real LLMs.

**Final report:** [`report/Final_Report_Group08.pdf`](report/Final_Report_Group08.pdf) &nbsp;·&nbsp; **Final slides:** [`slides/Final_Slides_Group08.pdf`](slides/Final_Slides_Group08.pdf) ([PowerPoint with speaker notes](slides/Final_Slides_Group08.pptx)) and [speaker script](slides/Presentation_Script_Group08.pdf) &nbsp;·&nbsp; **Interactive simulator:** [`demo/verification_game_simulator.html`](demo/verification_game_simulator.html) (download and open in a browser; works offline)
Deliverable 1 versions: [`report/Deliverable1_Report_Group08.pdf`](report/Deliverable1_Report_Group08.pdf), [`slides/Deliverable1_Slides_Group08.pdf`](slides/Deliverable1_Slides_Group08.pdf)

## Main results

**Theory (eleven results, all proved in the report's appendix).**
- **Showing the verdict makes the second checker think less.** With own-verdict grading, its equilibrium effort is √((1 − ρw(2 − w))/κ₂). It falls with the disclosure rate ρ and the anchoring weight w. This costs accuracy even for a fully rational checker. When it always sees the verdict, such a checker puts weight min(1, √(κ₂/κ₁)) on it, so deference rises with the cost of checking.
- **The best disclosure depends on the price of compute.** Hide the verdict when errors are expensive, show it when compute is expensive, and show it part of the time in between. The best disclosure rate has a closed form.
- **N checkers: structure matters more than size.** A blind panel is a potential game, and grading lets the designer buy exactly the checking it wants. A visible chain of any length buys only one checker's worth. Anchored chains have an accuracy floor that no number of visible checkers can beat, and chains with unequal costs or unseen effort do no better.
- **A rationale beats a bare verdict only if it makes checking much more efficient** (about 2.9 times at best).

**Learning and simulation.** Independent learners reach the equilibria of Results 1–8. A checker trained on its own verdict learns to rubber-stamp, and rewarding the pipeline outcome fixes it. Seven ablation studies agree with the analysis within a few percent.

**Real LLMs (randomized, paired; final round pre-registered).**
- **One switch decides the regime.** With reasoning on, Qwen3-8B audits a shown verdict: when its own blind verdict was right, it switched to a wrong shown one in 4% of trials, and it reasoned 1.4–1.7× longer when contradicted. With reasoning off it copies: 29% of trials, rising with the length of what has to be checked.
- **Rationale versus verdict.** A shown INCORRECT verdict that points to the true wrong step raises the share of hidden flaws caught from 68% to 86% (p = 0.004) with 21% less reasoning than a bare verdict. A pointer to the wrong step lowers it to 63%.
- **Anticipation.** On hard math (pre-registered), telling a checker that another reviewer comes after it changed nothing: same reasoning length (×0.98, 95% CI 0.89–1.08 with reasoning on), accuracy and deference. On code review (a planned extension), a non-reasoning checker told this copied wrong verdicts more often than one told it was the last reviewer (37% vs 23%, p = 0.003).
- **A one-sentence guard (pre-registered, held-out items).** Telling a non-reasoning checker "You are the last reviewer. Your verdict is the final decision" cut how often it copied a wrong shown verdict from 46% to 25% (p = 0.0004) and harmful flips from 36% to 14%. On right verdicts its accuracy dipped from 93% to 88% (not significant), so the sentence pays most when the first stage is often wrong.
- **A price on reasoning (pre-registered).** Telling a reasoning checker that its reasoning is billed per token cut its blind reasoning by 28% (hard math) and 16% (code) with unchanged accuracy. Copying did not rise significantly, and disagreements became relatively more expensive (tax ×1.20).
- **A second model (pre-registered; run with a lower token limit).** DeepSeek-R1-8B also audits: 1 of 21 harmful flips and 1.79× more reasoning when contradicted, on the 22 of 40 hard items that finished within 10,240 tokens.
- **Shared blind spots.** Eight real LLM judges on MATH-500 are worth only 1.95 independent judges.

## Repository structure

```
report/        Final report (PDF) and its LaTeX source in final_latex/ (IEEEtran); Deliverable 1 report and source
slides/        Final slides (PPTX with speaker notes, and PDF), the speaker script, and the scripts that build them; Deliverable 1 slides
demo/          Interactive simulator (single offline HTML file) and its source and tests
src/           Game model, equilibrium solvers, learning dynamics, ablations and analyses
experiments/   Randomized-display experiments on local LLMs (via Ollama)
tools/         regime_test.py: test whether your own verifier audits or free-rides
data/          download_data.py fetches the public datasets (not stored in the repo)
results/       Numerical results, the pre-registration, and the raw LLM experiment outputs
figures/       All figures produced by the code
```

Key files in `src/`:

| File | What it does |
|---|---|
| `vegame.py` | Two-checker game: losses, Nash equilibrium, designer's problem, first best, chains |
| `npanel.py` | N-checker game: blind panel and visible chain, closed forms, N-agent RL |
| `learning.py` | Best response, gradient play, log-linear learning, multi-agent REINFORCE |
| `ablations.py`, `figures_compact.py` | Ablation studies of the baseline simulation, and the six-panel ablation figure of the report |
| `figures_report.py` | Redraws the seven report figures at full text width from saved results |
| `verify_theory.py`, `verify_theory_edges.py` | Numerical checks of every theoretical result |
| `binary_game.py`, `ddm.py`, `robustness.py` | Binary-verdict game, sequential-sampling checker, robustness checks |
| `analysis_weaver.py`, `coop_shapley.py`, `weaver_visibility.py` | Real-judge error overlap and the cooperative panel game (Shapley values) |
| `analysis_llm2.py`, `analysis_trap.py`, `analysis_controls.py`, `structural*.py` | Analyses of the randomized LLM experiment |
| `analysis_final.py`, `figures_final.py` | Pre-registered tests of the final round (E1–E5) and their figures |

## Getting started

Python 3.11 or newer.

```bash
pip install -r requirements.txt
python data/download_data.py        # ProcessBench, Weaver MATH-500 verdicts, HumanEvalPack (~55 MB)
```

## Reproducing the results

| Result | Command | Time |
|---|---|---|
| Numerical checks of the theory | `python src/verify_theory.py` | ~6 min |
| N-checker game and multi-agent RL | `python src/npanel.py 5` | ~5 min |
| Ablation studies | `python src/ablations.py`, then `python src/figures_compact.py` | ~4 min |
| Theory figures | `python src/figures_theory.py`, `python src/figures_extra.py` | ~1 min |
| Report figures (full width) | `python src/figures_report.py marl` (learning runs, once), then `python src/figures_report.py` | ~2 min |
| Real-judge overlap and cooperative panel game | `python src/analysis_weaver.py`, `python src/coop_shapley.py` | < 1 min |
| LLM experiment analysis (uses `results/*.jsonl`) | `python src/analysis_llm2.py`, `python src/analysis_trap.py`, `python src/analysis_controls.py` | < 1 min each |
| Final-round pre-registered tests and figures | `python src/analysis_final.py`, `python src/figures_final.py` | ~2 min |

Running the LLM experiments themselves needs [Ollama](https://ollama.com) with `qwen3:8b` (and `deepseek-r1:8b` for the second model):

```bash
cd experiments
python run_anchoring.py --data ../data/math.json,../data/olympiadbench.json --subset hard --seed 0 --n 160 \
    --out ../results/llm_qwen3_8b_hard.jsonl --arms blind,show_correct,show_incorrect,v1_fast,fast_show_correct,fast_show_incorrect
bash run_final_experiments.sh       # the final, pre-registered round (E1–E5)
```

Runs can be resumed: finished (item, arm) jobs are skipped.

**Pre-registration.** `results/PREREGISTRATION_final.md` lists the final round's hypotheses and tests (E1–E4). It was written on 5 December 2026 at 03:00 PST, before any data for E1–E3 was collected. `results/PREREGISTRATION_E5.md` (03:50 PST, before any E5 data) covers the follow-up on role statements. Their SHA-256 fingerprints are in the matching `.sha256` files. `results/PREREGISTRATION_final_ERRATA.md` lists every departure from the plan, including an interim look at the E4 data on 20 November and the lower token limit used for E3.

**Simulator.** Open `demo/verification_game_simulator.html` in a browser. To rebuild it after editing `demo/src/`, run `python demo/build_sim.py`. To check its engine against the closed forms, run `node demo/src/test_engine.js` and `node demo/src/test_rl.js`.

**Test your own verifier.** `python tools/regime_test.py --csv my_verifier.csv` turns blind and shown runs on labelled items into an anchoring score, an auditing score and a disclosure recommendation (see the script's docstring for the CSV format).

## Data

All datasets are public and are downloaded by `data/download_data.py`:
[ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench) (math items with expert step labels),
[Weaver MATH-500 judge verdicts](https://huggingface.co/datasets/hazyresearch/MATH500_with_Llama_3.1_70B_Instruct_v1), and
[HumanEvalPack](https://huggingface.co/datasets/bigcode/humanevalpack) (Python functions with human-written bugs).
The raw outputs of our LLM experiments are in `results/llm_*.jsonl`.
