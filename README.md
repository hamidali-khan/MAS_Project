# Should the Second AI Reviewer See the First One's Verdict?

**A game-theoretic model of multi-step LLM verification**
CS-6315 Multi-Agent Systems, Group 08: Muhammad Farooq, Muhammad Usman Zahid, Hamid Ali Khan

AI systems now use large language models (LLMs) to check the work of other LLMs, often with two or more checkers in a row. The designer of such a pipeline must decide whether a later checker sees the earlier checker's verdict. Showing it saves work, but the later checker may copy the verdict instead of checking, and LLMs share blind spots, so hiding it does not make the checks fully independent either.

We model this as a Stackelberg game. A designer chooses what each checker sees, how many checkers to use and how each is graded. Each checker then chooses how much reasoning effort to spend. We solve the game for two and for N checkers, compute the equilibria with four learning rules (including multi-agent reinforcement learning), run ablation studies over every parameter, and calibrate the model with randomized experiments on real LLMs.

**Report:** [`report/Deliverable1_Report_Group08.pdf`](report/Deliverable1_Report_Group08.pdf) &nbsp;·&nbsp; **Slides:** [`slides/Deliverable1_Slides_Group08.pdf`](slides/Deliverable1_Slides_Group08.pdf) &nbsp;·&nbsp; **Interactive simulator:** [`demo/verification_game_simulator.html`](demo/verification_game_simulator.html) (download and open in a browser; works offline)

## Main results (Deliverable 1)

- **Showing the verdict makes the second checker think less.** With own-verdict grading, its equilibrium effort is √((1 − ρw(2 − w))/κ₂). It falls with the disclosure rate ρ and the anchoring weight w, and this costs accuracy even for a fully rational checker.
- **The designer's best disclosure depends on the price of compute.** Hide the verdict when errors are expensive, show it when compute is expensive, and show it part of the time in between. In that middle band, disclosure alone reaches the first best.
- **N checkers.** In a blind panel, efforts are strategic substitutes. In a visible chain, every checker before the last checks only for its own grade, so a chain of any length does one checker's worth of checking.
- **Learning.** Independent RL learners reach these equilibria. A checker trained on its own verdict learns to rubber-stamp, and rewarding the pipeline outcome fixes it.
- **Ablations.** Learned outcomes stay within a few percent of the equilibrium across disclosure, anchoring, cost, grading, shared blind spots, compute price, the number of checkers and the learning settings.
- **Real LLMs (Qwen3-8B).** With reasoning on, the model audits a shown verdict: 4% harmful flips and 1.4–1.7× longer reasoning when contradicted. With reasoning off it copies: 29% harmful flips, rising with the length of what has to be checked, as the model predicts. Eight real LLM judges on MATH-500 are worth only 1.95 independent judges.

## Repository structure

```
report/        Deliverable 1 report (PDF) and its LaTeX source (IEEEtran)
slides/        Presentation slides (PDF)
demo/          Interactive simulator (single offline HTML file) and its source and tests
src/           Game model, equilibrium solvers, learning dynamics, ablations and analyses
experiments/   Randomized-display experiment on local LLMs (via Ollama)
tools/         regime_test.py: test whether your own verifier audits or free-rides
data/          download_data.py fetches the public datasets (not stored in the repo)
results/       Numerical results, certificates and the raw LLM experiment outputs
figures/       All figures produced by the code
```

Key files in `src/`:

| File | What it does |
|---|---|
| `vegame.py` | Two-checker game: losses, Nash equilibrium, designer's problem, first best, chains |
| `npanel.py` | N-checker game: blind panel and visible chain, closed forms, N-agent RL |
| `learning.py` | Best response, gradient play, log-linear learning, multi-agent REINFORCE |
| `ablations.py` | Ablation studies of the baseline simulation (report Section III) |
| `verify_theory.py` | Numerical checks of every theoretical result |
| `binary_game.py`, `ddm.py`, `robustness.py` | Binary-verdict game, sequential-sampling checker, robustness checks |
| `analysis_weaver.py`, `coop_shapley.py`, `weaver_visibility.py` | Real-judge error overlap and the cooperative panel game (Shapley values) |
| `analysis_llm2.py`, `analysis_trap.py`, `analysis_controls.py`, `structural*.py` | Analyses of the randomized LLM experiment |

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
| Ablation studies (report Section III) | `python src/ablations.py` | ~4 min |
| Theory figures | `python src/figures_theory.py`, `python src/figures_extra.py` | ~1 min |
| Real-judge overlap and cooperative panel game | `python src/analysis_weaver.py`, `python src/coop_shapley.py` | < 1 min |
| LLM experiment analysis (uses `results/*.jsonl`) | `python src/analysis_llm2.py`, `python src/analysis_trap.py`, `python src/analysis_controls.py` | < 1 min each |

Running the LLM experiment itself needs [Ollama](https://ollama.com) with `qwen3:8b`:

```bash
cd experiments
python run_anchoring.py --data ../data/math.json --subset hard --n 160 --out ../results/llm_qwen3_8b_hard.jsonl \
    --arms blind,show_correct,show_incorrect,v1_fast,fast_show_correct,fast_show_incorrect
```

The run can be resumed: finished (item, arm) jobs are skipped.

**Simulator.** Open `demo/verification_game_simulator.html` in a browser. To rebuild it after editing `demo/src/`, run `python demo/build_sim.py`. To check its engine against the closed forms, run `node demo/src/test_engine.js` and `node demo/src/test_rl.js`.

**Test your own verifier.** `python tools/regime_test.py --csv my_verifier.csv` turns blind and shown runs on labeled items into an anchoring score, an auditing score and a disclosure recommendation (see the script's docstring for the CSV format).

## Data

All datasets are public and are downloaded by `data/download_data.py`:
[ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench) (math items with expert step labels),
[Weaver MATH-500 judge verdicts](https://huggingface.co/datasets/hazyresearch/MATH500_with_Llama_3.1_70B_Instruct_v1), and
[HumanEvalPack](https://huggingface.co/datasets/bigcode/humanevalpack) (Python functions with human-written bugs).
The raw outputs of our LLM experiments are in `results/llm_*.jsonl`.
