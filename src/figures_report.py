"""Redraw the seven figures of the final report in one consistent, full-width style.

Every figure is 6.5 in wide (the report's text width), so it is placed at width=\\textwidth with
fonts at their true size. Panels are spaced evenly by constrained layout, axis limits cover all
data, and labels never overlap marks. Wording follows the report: checker 1/2, reasoning on/off.

Reads saved results only (no new experiments):
  results/fig_data_theory.json, results/ablations.json, results/npanel.json, results/shapley.json,
  results/trap.json, results/final_experiments.json.
F6 needs the learning runs of figures_theory.py (same configurations and seeds). They are cached in
results/fig_report_marl.npz; build the cache once with  python src/figures_report.py marl

Usage: python src/figures_report.py [marl] [F1 F2 F6 F9 F14 F22 F26]
Writes <name>.png into the report's figures folder (report/final/figures or report/final_latex/figures).
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results")
OUT = next((d for d in (os.path.join(HERE, "..", "report", "final", "figures"),  # working copy
                         os.path.join(HERE, "..", "report", "final_latex", "figures"))  # public repository
            if os.path.isdir(d)), os.path.join(HERE, "..", "figures"))
CACHE = os.path.join(RES, "fig_report_marl.npz")

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
W = 6.5  # text width of the report, inches

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "font.size": 8.5, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2, "legend.frameon": False, "legend.handlelength": 1.8,
    "savefig.dpi": 300, "figure.dpi": 100,
})
DOT = dict(ms=4.5, mec="white", mew=0.8, zorder=3)


def new(rows, cols, h, **kw):
    fig, ax = plt.subplots(rows, cols, figsize=(W, h), layout="constrained", **kw)
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.06, wspace=0.06, hspace=0.08)
    return fig, ax


def below(ax, ncol=1, dy=-0.30):
    return ax.legend(loc="upper center", bbox_to_anchor=(0.5, dy), ncol=ncol, handlelength=1.6, columnspacing=1.0)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), pad_inches=0.03, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ---------------------------------------------------------------- F1: crowd-out and its accuracy cost
def f1():
    from vegame import Params, nash
    D = json.load(open(os.path.join(RES, "fig_data_theory.json")))
    rhos = np.linspace(0, 1, 101)
    fig, ax = new(1, 2, 2.55)
    for j, w in enumerate([0.2, 0.4, 0.618, 0.8]):
        ax[0].plot(rhos, np.sqrt(1 - rhos * w * (2 - w)), color=C[j], label=f"anchoring w = {w}")
    rb = np.linspace(0, 1, 201)
    ax[0].plot(rb, [nash(Params(rho=r, closure="bayes"))[1] for r in rb], color=C[6], ls="--", label="rational checker 2")
    ax[0].axhline(1.0, color=INK2, lw=0.9, ls=":")
    ax[0].text(0.02, 1.035, "checker 1: effort 1 at every ρ", color=INK2, fontsize=7)
    ax[0].set(xlabel="disclosure probability ρ", ylabel="checker 2's effort τ₂*", xlim=(0, 1.0), ylim=(-0.04, 1.12))
    ax[0].set_title("(a) Showing the verdict crowds out effort")
    ax[0].legend(loc="lower left")
    for clos, col, lab in [("behavioral", C[0], "anchoring w = 0.5"), ("bayes", C[6], "rational checker 2")]:
        d = D[f"F1b_{clos}"]
        ax[1].plot(d["rho"], d["endo"], color=col, label=f"{lab}, efforts re-optimised")
        ax[1].plot(d["rho"], d["fixed"], color=col, ls=":", lw=1.8, label=f"{lab}, efforts held fixed")
    d = D["F1b_bayes"]
    ax[1].fill_between(d["rho"], d["fixed"], d["endo"], color=C[6], alpha=0.10, lw=0)
    ax[1].text(0.60, 0.64, "lost-effort\npart", color=C[6], fontsize=7.5, ha="center")
    ax[1].set(xlabel="disclosure probability ρ", ylabel="pipeline excess error e − c", xlim=(0, 1.0), ylim=(0.45, 1.05))
    ax[1].set_title("(b) The accuracy cost comes from lost effort")
    ax[1].legend(loc="upper left")
    save(fig, "F1_free_riding.png")


# ---------------------------------------------------------------- F2: the designer's problem
def f2():
    from vegame import Params, eq_outcome
    D = json.load(open(os.path.join(RES, "fig_data_theory.json")))["F2_rstar"]
    rhos = np.linspace(0, 1, 101)
    fig, ax = new(1, 2, 2.55)
    top = 0
    for j, lam in enumerate([0.2, 0.3, 0.4, 0.6, 1.0]):
        p = Params(closure="bayes", lam=lam)
        Ws = np.array([eq_outcome(p.copy(rho=r))["W"] for r in rhos]); Ws -= Ws.min()
        top = max(top, Ws.max())
        ax[0].plot(rhos, Ws, color=C[j], label=f"λ = {lam}")
        k = int(np.argmin(Ws)); ax[0].plot(rhos[k], 0, "o", color=C[j], ms=5, mec="white", mew=1, zorder=4, clip_on=False)
    ax[0].set(xlabel="disclosure probability ρ", ylabel="designer's loss W(ρ) − min W", xlim=(0, 1.0), ylim=(-0.01, top * 1.05))
    ax[0].set_title("(a) Designer's loss; dots mark the best ρ")
    ax[0].legend(loc="upper right", title="compute price", title_fontsize=7.2)
    lam = D["lam"]
    for lab, key, col in [("rational checker 2", "Bayes-optimal V2", C[6]), ("anchoring w = 0.5", "anchoring w=0.5", C[0]),
                          ("anchoring w = 0.8", "anchoring w=0.8", C[3])]:
        ax[1].plot(lam, D[key], color=col, label=lab)
    ax[1].axvline(0.25, color=INK2, lw=0.9, ls=":")
    ax[1].annotate("hide whenever λ ≤ 1/4", xy=(0.255, 0.30), xytext=(0.50, 0.30), fontsize=7, color=INK2, va="center",
                   arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    ax[1].set(xlabel="compute price λ", ylabel="best disclosure ρ*", xlim=(0, 1.55), ylim=(-0.04, 1.06))
    ax[1].set_title("(b) Best disclosure rises with the price of compute")
    ax[1].legend(loc="lower right")
    save(fig, "F2_designer.png")


# ---------------------------------------------------------------- F6: learning
RUNS = [("own grade, ρ = 1, w = 0.5", dict(rho=1.0, w=0.5), 0.5),
        ("own grade, ρ = 1, checker 2 learns w", dict(rho=1.0, learn_w=True), 0.0),
        ("team reward, hidden, κ₂ = 1.5", dict(rho=0.0, alpha=(0, 0), kappa=(1, 1.5)), 0.0)]


def build_marl_cache():
    from learning import marl
    hs = {}
    for j, (_, cfg, _) in enumerate(RUNS):  # same configurations and seeds as figures_theory.py
        hs[f"h{j}"] = marl(iters=2500, seed=j, **cfg)
        print("run", j, "done", flush=True)
    np.savez(CACHE, **hs)


def f6():
    from vegame import Params, nash
    from learning import log_linear, gradient_play
    hs = np.load(CACHE)
    p = Params(rho=0.5, w=0.5, c=0.3)
    ne = nash(p)
    _, _, path = nash(p, t0=(0.1, 1.9), return_path=True); path = np.array(path)
    gp = gradient_play(p, t0=(0.2, 1.9), eta=0.02, steps=3000)
    ll = log_linear(p, beta=150, steps=8000, seed=1)
    fig, ax = new(1, 3, 3.05)
    ax[0].plot(gp[:, 0], gp[:, 1], color=C[0], label="gradient play")
    ax[0].plot(path[:, 0], path[:, 1], "o-", color=C[1], ms=3.5, lw=1.0, label="best responses")
    ax[0].plot(ll[::40, 0], ll[::40, 1], ".", color=C[2], ms=2.2, alpha=0.5, label="log-linear (samples)")
    ax[0].plot(*ne, "*", color=INK, ms=10, label=f"equilibrium ({ne[0]:.2f}, {ne[1]:.2f})", zorder=5)
    ax[0].set(xlabel="checker 1's effort τ₁", ylabel="checker 2's effort τ₂", xlim=(0, 1.3), ylim=(0.6, 2.0))
    ax[0].set_title("(a) Learning rules")
    below(ax[0])
    for j, (lab, cfg, th) in enumerate(RUNS):
        h = hs[f"h{j}"]; col = [C[0], C[6], C[1]][j]
        t2 = h[:, 2] if cfg.get("rho", 0) > 0 else h[:, 1]
        ax[1].plot(t2, color=col, lw=1.0, label=lab.replace(", checker 2 learns w", ", learns w"))
        ax[1].axhline(th, color=col, ls=":", lw=0.9)
    ax[1].set(xlabel="update (4,096 rounds each)", ylabel="checker 2's learned effort", xlim=(0, 2500), ylim=(-0.03, 1.05))
    ax[1].set_title("(b) Reinforcement learners")
    below(ax[1])
    h = hs["h1"]
    ax[2].plot(h[:, 0], color=C[0], lw=0.8, label="checker 1's effort τ₁")
    ax[2].plot(h[:, 3], color=C[6], lw=1.4, label="checker 2's trust w")
    ax[2].plot(h[:, 2], color=C[1], lw=1.4, label="checker 2's effort τ₂")
    ax[2].set(xlabel="update (4,096 rounds each)", ylabel="learned value", xlim=(0, 2500), ylim=(-0.03, 1.12))
    ax[2].set_title("(c) Learning to rubber-stamp")
    below(ax[2])
    save(fig, "F6_learning.png")


# ---------------------------------------------------------------- F26: ablations A1-A6
def f26():
    from ablations import theory, acc_theory, BASE
    R = json.load(open(os.path.join(RES, "ablations.json")))
    NP = json.load(open(os.path.join(RES, "npanel.json")))
    fig, ax = new(2, 3, 4.7)
    ax = ax.ravel()
    rr = np.linspace(0, 1, 101)
    for i, w in enumerate([0.2, 0.5, 0.8]):
        rows = [r for r in R["disclosure"] if r["w"] == w]
        ax[0].plot(rr, np.sqrt(1 - rr * w * (2 - w)), color=C[i], label=f"w = {w}")
        ax[0].errorbar([r["rho"] for r in rows], [r["learned_t2"] for r in rows], yerr=[r["sd_t2"] for r in rows], fmt="o", color=C[i], **DOT)
    ax[0].set(xlabel="disclosure probability ρ", ylabel="checker 2's effort τ₂", xlim=(-0.03, 1.03), ylim=(0, 1.1))
    ax[0].set_title("(a) A1: disclosure")
    ax[0].legend(loc="lower left", title="anchoring", title_fontsize=7.2)

    kk = np.linspace(0.25, 1.6, 136)
    A = R["cost"]
    ax[1].plot(kk, np.minimum(1, np.sqrt(kk)), color=C[0], label="trust w (theory)")
    ax[1].errorbar([r["k2"] for r in A], [r["learned_w"] for r in A], yerr=[r["sd_w"] for r in A], fmt="o", color=C[0], **DOT)
    ax[1].plot(kk, np.maximum(0, 1 / np.sqrt(kk) - 1), color=C[1], label="effort τ₂ (theory)")
    ax[1].errorbar([r["k2"] for r in A], [r["learned_t2"] for r in A], yerr=[r.get("sd_t2", 0) for r in A], fmt="o", color=C[1], **DOT)
    ax[1].set(xlabel="relative cost of checking κ₂/κ₁", ylabel="learned value", xlim=(0.18, 1.65), ylim=(-0.03, 1.1))
    ax[1].set_title("(b) A2: cost of checking")
    ax[1].legend(loc="center right")

    fine = np.linspace(0, 1, 41)
    for i, a in enumerate([1.0, 0.5, 0.0]):
        rows = [r for r in R["grading"] if r["alpha"] == a]
        lab = {1.0: "own verdict (α = 1)", 0.5: "mixed (α = 0.5)", 0.0: "team reward (α = 0)"}[a]
        th = [theory({**BASE, "rho": float(x), "a1": a, "a2": a, "k2": 1.5})[1] for x in fine]
        ax[2].plot(fine, th, color=C[i], label=lab)
        ax[2].errorbar([r["rho"] for r in rows], [r["learned_t2"] for r in rows], yerr=[r["sd_t2"] for r in rows], fmt="o", color=C[i], **DOT)
    ax[2].set(xlabel="disclosure probability ρ", ylabel="checker 2's effort τ₂", xlim=(-0.03, 1.03), ylim=(-0.03, 1.1))
    ax[2].set_title("(c) A3: grading")
    ax[2].legend(loc="upper center", ncol=1)

    B = R["blindspot"]; cc = np.linspace(0, 1, 101)
    t1, t2 = B[0]["theory_t1"], B[0]["theory_t2"]
    ax[3].plot(cc, 100 * (acc_theory(cc + 1 / (t1 + t2)) - acc_theory(cc + 1 / t1)), color=C[2], label="theory")
    ax[3].plot([r["c"] for r in B], [100 * (r["acc_pooled_mc"] - r["acc_single_mc"]) for r in B], "o", color=C[2], label="simulation", **DOT)
    ax[3].set(xlabel="shared blind spot c", ylabel="accuracy a second blind\nchecker adds (points)", xlim=(-0.03, 1.03), ylim=(0, 5.5))
    ax[3].set_title("(d) A4: blind spot")
    ax[3].legend(loc="upper right")

    Dd = R["designer"]; ll = np.linspace(0.1, 1.6, 300)
    cf = [0 if l <= 0.25 else 1 if l >= 1 else (1 - (1 / np.sqrt(l) - 1) ** 2) / (1 - l * (1 / np.sqrt(l) - 1) ** 2) for l in ll]
    ax[4].plot(ll, cf, color=C[0], label="Result 4")
    ax[4].plot([r["lam"] for r in Dd["by_lambda"]], [r["sim_rho_star"] for r in Dd["by_lambda"]], "o", color=C[1], label="simulation", **DOT)
    ax[4].set(xlabel="compute price λ", ylabel="best disclosure ρ*", xlim=(0.08, 1.62), ylim=(-0.05, 1.08))
    ax[4].set_title("(e) A5: compute price")
    ax[4].legend(loc="lower right")

    Ns = np.arange(1, 6)
    for i, (a, lab) in enumerate([(0.0, "panel, team reward"), (0.25, "panel, α = 0.25"), (1.0, "panel, own verdict")]):
        ax[5].plot(Ns, np.sqrt(Ns ** 2 * a + 1 - a), color=C[i], label=lab)
        pts = [r for r in NP["rl"] if r["case"] == "equal costs" and r["alpha"] == a]
        ax[5].errorbar([r["N"] - 0.08 for r in pts], [r["learned_total_mean"] for r in pts], yerr=[r["learned_total_sd"] for r in pts], fmt="o", color=C[i], **DOT)
    ch = [r for r in NP["rl"] if r["case"] == "visible chain"]
    ax[5].plot(Ns, np.ones(len(Ns)), color=INK2, ls="--", lw=1.3, label="visible chain")
    ax[5].plot([r["N"] + 0.08 for r in ch], [r["learned_total_mean"] for r in ch], "s", color=INK2, mfc="white", ms=4.5, mew=1.1, zorder=4)
    ax[5].set(xlabel="number of checkers N", ylabel="total checking T", xlim=(0.7, 5.35), ylim=(0, 6.6), xticks=[1, 2, 3, 4, 5], yticks=[0, 1, 2, 3, 4, 5, 6])
    ax[5].set_title("(f) A6: panel vs chain")
    ax[5].legend(loc="upper left")
    save(fig, "F26_ablations.png")


# ---------------------------------------------------------------- F9: cooperative panel game
def f9():
    R = json.load(open(os.path.join(RES, "shapley.json")))
    fig, ax = new(1, 2, 2.6, gridspec_kw={"width_ratios": [1, 1.1]})
    ks = list(range(1, 9))
    br = [R["best_by_size_real"][str(k)] for k in ks]; bi = [R["best_by_size_indep"][str(k)] for k in ks]
    ax[0].plot(ks, bi, "o-", color=C[2], ms=4, label="if errors were independent")
    ax[0].plot(ks, br, "o-", color=C[0], ms=4, label="real judges")
    ax[0].annotate(f"{bi[-1]:.3f}", (8, bi[-1]), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7, color=INK2)
    ax[0].annotate(f"{br[-1]:.3f}", (8, br[-1]), xytext=(0, -10), textcoords="offset points", ha="center", fontsize=7, color=INK2)
    ax[0].set(xlabel="panel size (best panel of that size)", ylabel="panel value v(S)\n(balanced accuracy)", xlim=(0.6, 8.6),
              ylim=(min(br + bi) - 0.006, max(br + bi) + 0.008), xticks=ks)
    ax[0].set_title("(a) The best panel stops improving at three")
    ax[0].legend(loc="lower right")
    names = R["names"]; sr = np.array(R["shapley_real"]); si = np.array(R["shapley_indep"])
    y = np.arange(len(names)); h = 0.38
    ax[1].barh(y - h / 2, si, height=h, color=C[2], label="if errors were independent")
    ax[1].barh(y + h / 2, sr, height=h, color=C[0], label="real judges")
    ax[1].set_yticks(y); ax[1].set_yticklabels(names, fontsize=7.2); ax[1].invert_yaxis()
    ax[1].set(xlabel="Shapley value", xlim=(0, max(sr.max(), si.max()) * 1.08))
    ax[1].grid(axis="y", visible=False)
    ax[1].set_title("(b) Shapley shares of the panel value")
    ax[1].legend(loc="center right")
    save(fig, "F9_cooperative_shapley.png")


# ---------------------------------------------------------------- F14: the regime, ordered by length
def f14():
    res = json.load(open(os.path.join(RES, "trap.json")))["cells"]
    cells = sorted({v["cell"] for v in res.values()},
                   key=lambda c: np.mean([v["mean_prompt_tokens"] for v in res.values() if v["cell"] == c]))
    held = {v["cell"] for v in res.values() if v.get("heldout")}
    SHORT = {"HumanEval / code": "code", "MATH / visible": "MATH\nvisible flaw", "MATH / hidden": "MATH\nhidden flaw",
             "Omni-MATH / hidden": "Omni-MATH\nhidden flaw", "Omni-MATH / visible": "Omni-MATH\nvisible flaw",
             "OlympiadBench / hidden": "Olympiad\nhidden flaw", "OlympiadBench / visible": "Olympiad\nvisible flaw"}
    labs = [SHORT.get(c, c) + (" †" if c in held else "") for c in cells]
    MODES = [("thinking", "reasoning on", C[0]), ("thinking off", "reasoning off", C[1])]
    x = np.arange(len(cells)); bw = 0.36
    fig, ax = new(2, 1, 4.7, sharex=True)
    for j, (mode, lab, col) in enumerate(MODES):
        hv = [res.get(f"{c} · {mode}", {}) for c in cells]
        xs = x + (j - 0.5) * bw
        hr = np.array([v.get("harmful", np.nan) for v in hv]) * 100
        lo = np.array([v.get("harmful_ci", (np.nan, np.nan))[0] for v in hv]) * 100
        hi = np.array([v.get("harmful_ci", (np.nan, np.nan))[1] for v in hv]) * 100
        ax[0].bar(xs, hr, bw * 0.9, color=col, label=lab)
        ax[0].errorbar(xs, hr, yerr=[np.nan_to_num(hr - lo), np.nan_to_num(hi - hr)], fmt="none", ecolor=INK2, capsize=2, lw=0.8)
        ch = np.array([v.get("chance", np.nan) if v.get("chance_n", 0) >= 10 else np.nan for v in hv]) * 100
        ax[0].scatter(xs, ch, marker="_", s=110, lw=1.8, color=INK, zorder=4, label="plain rerun of the blind prompt" if j == 0 else None)
        for xi, v, t in zip(xs, hv, np.nan_to_num(hi)):
            if v.get("harmful_n"):
                ax[0].text(xi, t + 1.5, f"{100 * v['harmful']:.0f}%", ha="center", va="bottom", fontsize=6.8, color=INK2)
        e = np.array([v.get("effort_disagree", np.nan) for v in hv])
        ax[1].bar(xs, np.log2(e), bw * 0.9, color=col, label=lab)
        for xi, ev in zip(xs, e):
            if ev == ev:
                ax[1].text(xi, np.log2(ev) + (0.05 if ev >= 1 else -0.05), f"{ev:.2f}", ha="center",
                           va="bottom" if ev >= 1 else "top", fontsize=6.8, color=INK2)
    ax[0].set(ylabel="% of trials", ylim=(0, 80))
    ax[0].set_title("(a) Abandons its own correct verdict for a wrong shown one")
    ax[0].legend(loc="upper left", ncol=3)
    ax[1].axhline(0, color=INK2, lw=0.9)
    t = [-2, -1, 0, 1]
    ax[1].set(ylabel="tokens when contradicted,\nrelative to blind (log scale)", ylim=(-1.75, 1.25), yticks=t)
    ax[1].set_yticklabels([f"×{2 ** v:g}" for v in t])
    ax[1].set_title("(b) Reasoning length when contradicted (above ×1: audits)")
    ax[1].legend(loc="lower left", ncol=2)
    ax[1].set_xticks(x); ax[1].set_xticklabels(labs, fontsize=7.3)
    ax[1].set_xlabel("item sets, ordered by solution length (the cost of checking); † collected after the length law was fitted")
    for a in ax:
        a.grid(axis="x", visible=False)
    save(fig, "F14_difficulty_trap.png")


# ---------------------------------------------------------------- F22: rationale versus verdict
def f22():
    m = json.load(open(os.path.join(RES, "final_experiments.json")))["E4"]
    fr, fn = m["flawed_detection_rates"], m["flawed_n"]
    arms = ["blind", "show_incorrect", "show_incorrect_ptr", "show_incorrect_decoy"]
    labs = ["blind", "bare\nverdict", "+ true\nstep", "+ decoy\nstep"]
    cols = [INK2, C[0], C[2], C[1]]
    fig, ax = new(1, 2, 2.5, gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(4)
    for i, a in enumerate(arms):
        r, n = fr[a], fn[a]; lo, hi = wilson(round(r * n), n)
        ax[0].bar(x[i], 100 * r, 0.55, color=cols[i])
        ax[0].errorbar(x[i], 100 * r, yerr=[[100 * (r - lo)], [100 * (hi - r)]], color=INK2, capsize=2.5, lw=0.9)
        ax[0].text(x[i], 100 * hi + 2, f"{100 * r:.0f}%", ha="center", va="bottom", fontsize=7.2, color=INK2)
    ax[0].set_xticks(x); ax[0].set_xticklabels(labs, fontsize=7.3)
    ax[0].set(ylabel="flawed solutions caught (%)", ylim=(0, 105))
    ax[0].grid(axis="x", visible=False)
    ax[0].set_title("(a) Catching a hidden flaw")
    rows = [("true step vs bare verdict\n(flawed solutions)", m["H9_tokens_ptr_vs_bare_flawed"], C[2]),
            ("decoy step vs true step\n(flawed solutions)", m["tokens_decoy_vs_ptr_flawed"], C[1]),
            ("pointed vs bare verdict\n(correct solutions)", m["tokens_ptr_vs_bare_correct"], C[6])]
    for j, (lab, r, col) in enumerate(rows):
        ax[1].errorbar(r["ratio"], j, xerr=[[r["ratio"] - r["lo"]], [r["hi"] - r["ratio"]]], fmt="o", color=col, ms=5,
                       mec="white", mew=0.8, capsize=2.5, lw=1.2)
        ax[1].text(r["hi"] * 1.07, j, f"×{r['ratio']:.2f}  (p = {r['p']:.2g})", va="center", fontsize=7.2, color=INK2)
    ax[1].axvline(1, color=INK2, lw=0.9)
    ax[1].set_yticks(range(3)); ax[1].set_yticklabels([r[0] for r in rows], fontsize=7.3)
    ax[1].set_xscale("log"); ax[1].set_xticks([0.5, 0.7, 1, 1.4, 2]); ax[1].set_xticklabels(["0.5", "0.7", "1", "1.4", "2"])
    ax[1].xaxis.set_minor_formatter(NullFormatter())
    ax[1].set(xlim=(0.5, 2.6), ylim=(-0.6, 2.6), xlabel="token ratio (log scale)")
    ax[1].invert_yaxis(); ax[1].grid(axis="y", visible=False)
    ax[1].set_title("(b) Reasoning length")
    save(fig, "F22_rationale.png")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "marl" in args:
        build_marl_cache(); args.remove("marl")
    todo = args or ["F1", "F2", "F6", "F9", "F14", "F22", "F26"]
    fns = {"F1": f1, "F2": f2, "F6": f6, "F9": f9, "F14": f14, "F22": f22, "F26": f26}
    for k in todo:
        if k == "F6" and not os.path.exists(CACHE):
            print("skip F6: run with 'marl' first to build", CACHE); continue
        fns[k]()
