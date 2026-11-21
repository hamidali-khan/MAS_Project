"""Ablation studies for the baseline simulation (Deliverable 1, IEEEtran report, Section III).

Baseline: two checkers, own-verdict grading (alpha = 1), disclosure rho = 0.5, anchoring w = 0.5,
costs kappa1 = kappa2 = 1, shared blind spot c = 0.3, compute price lambda = 0.5.
Checkers are independent REINFORCE learners that only see sampled rewards. Effort is chosen BEFORE the
visibility coin (ex-ante timing, as in Theorem 2), so one policy per checker.
Each ablation varies one or two parameters and compares the learned outcome with the equilibrium.

Usage: python ablations.py            (all ablations; about 10 minutes)
Writes results/ablations.json, results/ablations.md, figures/F17-F21.
"""
import json, os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vegame import Params, nash, pipeline_mse

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "..", "results"), os.path.join(HERE, "..", "figures")
BASE = dict(rho=0.5, w=0.5, k1=1.0, k2=1.0, c=0.3, a1=1.0, a2=1.0, lam=0.5)
SEEDS = (0, 1, 2)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4"]
INK, INK2, GRID = "#141413", "#52514e", "#e7e6e0"
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9a9890",
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "savefig.dpi": 200})


# ------------------------------------------------------------------ learning engine
def reinforce(episode, init, iters=3000, batch=8192, seed=0, lr=0.03, sig0=0.35, sig1=0.08, lr_end=0.08):
    """Independent Gaussian-policy learners. episode(theta[B,P], rng) -> reward[B,P] for the owner of each
    parameter. Baseline-corrected score-function gradient, Adam, exploration and step size annealed."""
    rng = np.random.default_rng(seed)
    mu = np.array(init, float); P = len(mu); m = np.zeros(P); v = np.zeros(P); hist = []
    for it in range(iters):
        frac = it / max(1, iters - 1)
        sig, step = sig0 * (sig1 / sig0) ** frac, lr * lr_end ** frac
        z = rng.standard_normal((batch, P))
        R = episode(mu + sig * z, rng)
        g = ((R - R.mean(0)) * z).mean(0) / sig
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        mu = mu + step * (m / (1 - 0.9 ** (it + 1))) / (np.sqrt(v / (1 - 0.999 ** (it + 1))) + 1e-8)
        if it % 10 == 0 or it == iters - 1:
            hist.append(mu.copy())
    return mu, np.array(hist)


def two_checker_episode(p, learn_w=False, bayes=False):
    """One round of the two-checker game. Y = 0 (errors only). Params: log tau1, log tau2 [, logit w]."""
    def ep(th, rng):
        B = th.shape[0]
        t1, t2 = np.clip(np.exp(th[:, 0]), 1e-4, 50), np.clip(np.exp(th[:, 1]), 1e-4, 50)
        w = t1 / (t1 + t2) if bayes else (1 / (1 + np.exp(-th[:, 2])) if learn_w else p["w"])
        u = np.sqrt(p["c"]) * rng.standard_normal(B)
        x1 = u + rng.standard_normal(B) / np.sqrt(t1); x2 = u + rng.standard_normal(B) / np.sqrt(t2)
        shown = rng.random(B) < p["rho"]
        m2 = np.where(shown, (1 - w) * x2 + w * x1, x2)
        out = np.where(shown, m2, (t1 * x1 + t2 * x2) / (t1 + t2))
        r1 = -(p["a1"] * x1 ** 2 + (1 - p["a1"]) * out ** 2) - p["k1"] * t1
        r2 = -(p["a2"] * m2 ** 2 + (1 - p["a2"]) * out ** 2) - p["k2"] * t2
        return np.stack([r1, r2, r2] if learn_w else [r1, r2], 1)
    return ep


def learn(p, learn_w=False, bayes=False, seeds=SEEDS, **kw):
    """Run the learners for several seeds; return mean and s.d. of (tau1, tau2[, w])."""
    out = []
    for s in seeds:
        init = [np.log(0.5), np.log(0.5)] + ([0.0] if learn_w else [])
        mu, _ = reinforce(two_checker_episode(p, learn_w, bayes), init, seed=s, **kw)
        r = [float(np.exp(mu[0])), float(np.exp(mu[1]))] + ([float(1 / (1 + np.exp(-mu[2])))] if learn_w else [])
        out.append(r)
    a = np.array(out)
    return a.mean(0).tolist(), a.std(0).tolist()


def theory(p, bayes=False):
    q = Params(rho=p["rho"], w=p["w"], c=p["c"], k1=p["k1"], k2=p["k2"], a1=p["a1"], a2=p["a2"], lam=p["lam"],
               closure="bayes" if bayes else "behavioral")
    t1, t2 = nash(q)
    return t1, t2, pipeline_mse(t1, t2, q)


def mc_outcome(p, t1, t2, n=400_000, seed=99, bayes=False):
    """Monte Carlo of the pipeline at fixed efforts: mean squared error and accuracy of the pass/flag verdict
    (true quality Y ~ N(0,1); the verdict is correct when the output has the same sign as Y)."""
    rng = np.random.default_rng(seed)
    Y = rng.standard_normal(n); u = np.sqrt(p["c"]) * rng.standard_normal(n)
    x1 = Y + u + rng.standard_normal(n) / np.sqrt(t1); x2 = Y + u + rng.standard_normal(n) / np.sqrt(max(t2, 1e-6))
    w = t1 / (t1 + t2) if bayes else p["w"]
    shown = rng.random(n) < p["rho"]
    out = np.where(shown, (1 - w) * x2 + w * x1, (t1 * x1 + t2 * x2) / (t1 + t2))
    return float(np.mean((out - Y) ** 2)), float(np.mean((out > 0) == (Y > 0)))


def acc_theory(var):
    """P(sign(Y + e) = sign(Y)) for Y ~ N(0,1), e ~ N(0, var)."""
    return 1 - np.arctan(np.sqrt(var)) / np.pi


# ------------------------------------------------------------------ A1: disclosure x anchoring
def ablation_disclosure():
    rhos, ws, rows = [0, 0.25, 0.5, 0.75, 1.0], [0.2, 0.5, 0.8], []
    for w in ws:
        for rho in rhos:
            p = {**BASE, "rho": rho, "w": w}
            (l1, l2), (s1, s2) = learn(p)
            t1, t2, mse = theory(p)
            mmse, macc = mc_outcome(p, l1, l2)
            rows.append(dict(w=w, rho=rho, learned_t1=l1, learned_t2=l2, sd_t2=s2, theory_t1=t1, theory_t2=t2,
                             closed_t2=float(np.sqrt(1 - rho * w * (2 - w))), mc_mse=mmse, theory_mse=mse, mc_acc=macc))
            print(f"A1 w={w} rho={rho}: tau2 {l2:.3f}±{s2:.3f} vs {t2:.3f}; mse {mmse:.3f} vs {mse:.3f}", flush=True)
    return rows


# ------------------------------------------------------------------ A2: relative cost of checking -> deference law
def ablation_cost():
    rows = []
    for k2 in [0.25, 0.5, 0.75, 1.0, 1.5]:
        p = {**BASE, "rho": 1.0, "k2": k2}
        (l1, l2, lw), (s1, s2, sw) = learn(p, learn_w=True, iters=5000)
        w_star, t2_star = min(1.0, np.sqrt(k2)), max(0.0, 1 / np.sqrt(k2) - 1.0)
        rows.append(dict(k2=k2, learned_t1=l1, learned_t2=l2, learned_w=lw, sd_w=sw, sd_t2=s2, theory_w=float(w_star), theory_t2=float(t2_star)))
        print(f"A2 k2={k2}: w {lw:.3f}±{sw:.3f} vs {w_star:.3f}; tau2 {l2:.3f} vs {t2_star:.3f}", flush=True)
    return rows


# ------------------------------------------------------------------ A3: grading scheme (sign reversal)
def ablation_grading():
    rows = []
    for a in [1.0, 0.5, 0.0]:
        for rho in [0.0, 0.5, 1.0]:
            p = {**BASE, "rho": rho, "a1": a, "a2": a, "k2": 1.5}
            (l1, l2), (s1, s2) = learn(p)
            t1, t2, _ = theory(p)
            rows.append(dict(alpha=a, rho=rho, learned_t1=l1, learned_t2=l2, sd_t2=s2, theory_t1=t1, theory_t2=t2))
            print(f"A3 alpha={a} rho={rho}: tau2 {l2:.3f} vs {t2:.3f}; tau1 {l1:.3f} vs {t1:.3f}", flush=True)
    return rows


# ------------------------------------------------------------------ A4: shared blind spot
def ablation_blindspot():
    rows = []
    for c in [0.0, 0.3, 0.6, 1.0]:
        p = {**BASE, "c": c}
        (l1, l2), (s1, s2) = learn(p)
        t1, t2, mse = theory(p)
        # accuracy of: checker 1 alone, blind pooling of both, and the pipeline at the baseline disclosure
        single_mc = mc_outcome({**p, "rho": 0.0}, l1, 1e-9)[1]
        pooled_mc = mc_outcome({**p, "rho": 0.0}, l1, l2)[1]
        mix_mse, mix_acc = mc_outcome(p, l1, l2)
        rows.append(dict(c=c, learned_t1=l1, learned_t2=l2, theory_t1=t1, theory_t2=t2,
                         acc_single_mc=single_mc, acc_single_th=float(acc_theory(c + 1 / t1)),
                         acc_pooled_mc=pooled_mc, acc_pooled_th=float(acc_theory(c + 1 / (t1 + t2))),
                         acc_pipeline_mc=mix_acc, mse_pipeline_mc=mix_mse, mse_pipeline_th=mse))
        print(f"A4 c={c}: efforts {l1:.3f},{l2:.3f} (theory {t1:.3f},{t2:.3f}); acc single {single_mc:.3f} pooled {pooled_mc:.3f}", flush=True)
    return rows


# ------------------------------------------------------------------ A5: compute price -> designer's disclosure (rational checker 2)
def ablation_designer():
    rhos = np.round(np.linspace(0, 1, 21), 3)
    learned = []
    for rho in rhos:
        p = {**BASE, "rho": float(rho)}
        (l1, l2), _ = learn(p, bayes=True, seeds=(0,))
        mse, _ = mc_outcome(p, l1, l2, bayes=True)
        learned.append(dict(rho=float(rho), t1=l1, t2=l2, mc_mse=mse, compute=l1 + l2))
        print(f"A5 rho={rho}: efforts {l1:.3f},{l2:.3f} mse {mse:.4f}", flush=True)
    rows = []
    for lam in [0.15, 0.25, 0.35, 0.5, 0.7, 1.0, 1.5]:
        W = np.array([r["mc_mse"] + lam * r["compute"] for r in learned])
        j = int(np.argmin(W))
        s = 1 / np.sqrt(lam) - 1
        closed = 0.0 if lam <= 0.25 else 1.0 if lam >= 1 else (1 - s * s) / (1 - lam * s * s)
        rows.append(dict(lam=lam, sim_rho_star=float(rhos[j]), closed_rho_star=float(closed), sim_W=W.tolist()))
        print(f"A5 lam={lam}: simulated rho* {rhos[j]:.2f} vs closed form {closed:.3f}", flush=True)
    return dict(grid=learned, by_lambda=rows)


# ------------------------------------------------------------------ A6: learning-algorithm ablation
def ablation_learning():
    p = dict(BASE); t1s, t2s, _ = theory(p); rows = []
    for B in [256, 1024, 4096]:
        for s1 in [0.04, 0.08, 0.16]:
            errs, its = [], []
            for seed in SEEDS:
                mu, hist = reinforce(two_checker_episode(p), [np.log(0.5), np.log(0.5)], seed=seed, batch=B, sig1=s1)
                e2 = np.exp(hist[:, 1]); errs.append(abs(np.exp(mu[1]) - t2s) / t2s)
                within = np.where(np.abs(e2 - t2s) / t2s > 0.05)[0]
                its.append(int(10 * (within[-1] + 1)) if len(within) else 0)
            rows.append(dict(batch=B, sig_end=s1, rel_err_t2=float(np.mean(errs)), rel_err_sd=float(np.std(errs)),
                             iters_to_5pct=float(np.mean(its))))
            print(f"A6 B={B} sig_end={s1}: rel err {np.mean(errs):.3%}, settles within 5% after {np.mean(its):.0f}", flush=True)
    return rows


# ------------------------------------------------------------------ figures
def figures(R):
    # F17: disclosure x anchoring
    A = R["disclosure"]; fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.5))
    rr = np.linspace(0, 1, 101)
    for i, w in enumerate([0.2, 0.5, 0.8]):
        rows = [r for r in A if r["w"] == w]
        ax[0].plot(rr, np.sqrt(1 - rr * w * (2 - w)), color=C[i], lw=1.6, label=f"theory, w = {w}")
        ax[0].errorbar([r["rho"] for r in rows], [r["learned_t2"] for r in rows], yerr=[r["sd_t2"] for r in rows],
                       fmt="o", color=C[i], ms=5, mec="white", mew=1, capsize=2, label=f"RL, w = {w}")
        t2 = np.sqrt(1 - rr * w * (2 - w)); c0 = BASE["c"]
        ax[1].plot(rr, rr * (c0 + (1 - w) ** 2 / t2 + w ** 2) + (1 - rr) * (c0 + 1 / (1 + t2)), color=C[i], lw=1.6)
        ax[1].plot([r["rho"] for r in rows], [r["mc_mse"] for r in rows], "o", color=C[i], ms=5, mec="white", mew=1)
    ax[0].set(xlabel="disclosure probability ρ", ylabel="checker 2 effort τ₂", title="(a) Checker 2's effort", ylim=(0, 1.1))
    ax[1].set(xlabel="disclosure probability ρ", ylabel="pipeline mean squared error", title="(b) Pipeline error (lines: theory, dots: simulation)")
    ax[0].legend(fontsize=7.5, ncol=2, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F17_ablation_disclosure.png")); plt.close(fig)
    # F18: relative cost -> deference law
    A = R["cost"]; fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.4)); kk = np.linspace(0.2, 1.6, 141)
    ax[0].plot(kk, np.minimum(1, np.sqrt(kk)), color=C[0], lw=1.6, label="theory  w* = min(1, √(κ₂/κ₁))")
    ax[0].errorbar([r["k2"] for r in A], [r["learned_w"] for r in A], yerr=[r["sd_w"] for r in A], fmt="o", color=C[0], ms=5, mec="white", mew=1, capsize=2, label="RL (3 seeds)")
    ax[1].plot(kk, np.maximum(0, 1 / np.sqrt(kk) - 1), color=C[1], lw=1.6, label="theory  τ₂* = max(0, 1/√κ₂ − 1/√κ₁)")
    ax[1].errorbar([r["k2"] for r in A], [r["learned_t2"] for r in A], yerr=[r["sd_t2"] for r in A], fmt="o", color=C[1], ms=5, mec="white", mew=1, capsize=2, label="RL (3 seeds)")
    ax[0].set(xlabel="relative cost of checking κ₂/κ₁", ylabel="learned weight on shown verdict", title="(a) Deference rises with the cost of checking", ylim=(0, 1.08))
    ax[1].set(xlabel="relative cost of checking κ₂/κ₁", ylabel="checker 2 effort τ₂", title="(b) Checker 2 stops checking at κ₂ ≥ κ₁")
    for a in ax: a.legend(fontsize=7.5, loc="best")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F18_ablation_cost.png")); plt.close(fig)
    # F19: grading
    A = R["grading"]; fig, ax = plt.subplots(1, 1, figsize=(5.0, 3.3))
    for i, a in enumerate([1.0, 0.5, 0.0]):
        rows = [r for r in A if r["alpha"] == a]; lab = {1.0: "own verdict (α = 1)", 0.5: "mixed (α = 0.5)", 0.0: "team reward (α = 0)"}[a]
        fine = np.linspace(0, 1, 41); th = [theory({**BASE, "rho": float(x), "a1": a, "a2": a, "k2": 1.5})[1] for x in fine]
        ax.plot(fine, th, color=C[i], lw=1.6, label=lab + ", theory")
        ax.errorbar([r["rho"] for r in rows], [r["learned_t2"] for r in rows], yerr=[r["sd_t2"] for r in rows], fmt="o", color=C[i], ms=5, mec="white", mew=1, capsize=2)
    ax.set(xlabel="disclosure probability ρ", ylabel="checker 2 effort τ₂", title="Grading decides the sign (κ₂ = 1.5κ₁; dots: RL)")
    ax.legend(fontsize=7.5); fig.tight_layout(); fig.savefig(os.path.join(FIG, "F19_ablation_grading.png")); plt.close(fig)
    # F20: blind spot
    A = R["blindspot"]; fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.3)); cc = np.linspace(0, 1, 101)
    t1, t2 = A[0]["theory_t1"], A[0]["theory_t2"]
    ax[0].plot(cc, acc_theory(cc + 1 / t1), color=C[0], lw=1.6, label="checker 1 alone")
    ax[0].plot(cc, acc_theory(cc + 1 / (t1 + t2)), color=C[2], lw=1.6, label="two blind checks, pooled")
    ax[0].plot([r["c"] for r in A], [r["acc_single_mc"] for r in A], "o", color=C[0], ms=5, mec="white", mew=1)
    ax[0].plot([r["c"] for r in A], [r["acc_pooled_mc"] for r in A], "o", color=C[2], ms=5, mec="white", mew=1)
    ax[0].set(xlabel="shared blind spot c", ylabel="accuracy of the final verdict", title="(a) Accuracy (lines: theory, dots: simulation)")
    ax[0].legend(fontsize=7.5)
    gain = 100 * (acc_theory(cc + 1 / (t1 + t2)) - acc_theory(cc + 1 / t1))
    ax[1].plot(cc, gain, color=C[1], lw=1.6, label="theory")
    ax[1].plot([r["c"] for r in A], [100 * (r["acc_pooled_mc"] - r["acc_single_mc"]) for r in A], "o", color=C[1], ms=5, mec="white", mew=1, label="simulation")
    ax[1].set(xlabel="shared blind spot c", ylabel="accuracy gain (points)", title="(b) What a second blind checker adds"); ax[1].legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F20_ablation_blindspot.png")); plt.close(fig)
    # F21: designer
    D = R["designer"]; fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.4)); rh = [g["rho"] for g in D["grid"]]
    for i, row in enumerate([r for r in D["by_lambda"] if r["lam"] in (0.25, 0.5, 0.7, 1.0)]):
        W = np.array(row["sim_W"]); ax[0].plot(rh, W - W.min(), color=C[i], lw=1.6, label=f"λ = {row['lam']}")
        ax[0].plot(row["sim_rho_star"], 0, "o", color=C[i], ms=6, mec="white", mew=1)
    ax[0].set(xlabel="disclosure probability ρ", ylabel="designer loss W(ρ) − min W", title="(a) Simulated designer loss (dots: best ρ)")
    ax[0].legend(fontsize=7.5)
    ll = np.linspace(0.1, 1.6, 300)
    cf = [0 if l <= 0.25 else 1 if l >= 1 else (1 - (1 / np.sqrt(l) - 1) ** 2) / (1 - l * (1 / np.sqrt(l) - 1) ** 2) for l in ll]
    ax[1].plot(ll, cf, color=C[0], lw=1.6, label="closed form (Result 4)")
    ax[1].plot([r["lam"] for r in D["by_lambda"]], [r["sim_rho_star"] for r in D["by_lambda"]], "o", color=C[1], ms=6, mec="white", mew=1, label="from simulation")
    ax[1].set(xlabel="compute price λ", ylabel="best disclosure ρ*", title="(b) The designer's best disclosure"); ax[1].legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F21_ablation_designer.png")); plt.close(fig)


def table_md(R):
    L = ["# Ablation studies (src/ablations.py)", ""]
    L += ["## A1 disclosure x anchoring", "| w | rho | RL tau2 | theory tau2 | MC MSE | theory MSE |", "|---|---|---|---|---|---|"]
    L += [f"| {r['w']} | {r['rho']} | {r['learned_t2']:.3f} ± {r['sd_t2']:.3f} | {r['theory_t2']:.3f} | {r['mc_mse']:.3f} | {r['theory_mse']:.3f} |" for r in R["disclosure"]]
    L += ["", "## A2 relative cost (rho = 1, checker 2 learns w)", "| k2/k1 | RL w | theory w | RL tau2 | theory tau2 |", "|---|---|---|---|---|"]
    L += [f"| {r['k2']} | {r['learned_w']:.3f} ± {r['sd_w']:.3f} | {r['theory_w']:.3f} | {r['learned_t2']:.3f} | {r['theory_t2']:.3f} |" for r in R["cost"]]
    L += ["", "## A3 grading (k2 = 1.5)", "| alpha | rho | RL tau1 | theory tau1 | RL tau2 | theory tau2 |", "|---|---|---|---|---|---|"]
    L += [f"| {r['alpha']} | {r['rho']} | {r['learned_t1']:.3f} | {r['theory_t1']:.3f} | {r['learned_t2']:.3f} | {r['theory_t2']:.3f} |" for r in R["grading"]]
    L += ["", "## A4 shared blind spot", "| c | RL tau1, tau2 | acc single (MC / th) | acc pooled (MC / th) | gain |", "|---|---|---|---|---|"]
    L += [f"| {r['c']} | {r['learned_t1']:.3f}, {r['learned_t2']:.3f} | {r['acc_single_mc']:.3f} / {r['acc_single_th']:.3f} | {r['acc_pooled_mc']:.3f} / {r['acc_pooled_th']:.3f} | {100*(r['acc_pooled_mc']-r['acc_single_mc']):.1f} pts |" for r in R["blindspot"]]
    L += ["", "## A5 designer (rational checker 2)", "| lambda | simulated rho* | closed form rho* |", "|---|---|---|"]
    L += [f"| {r['lam']} | {r['sim_rho_star']:.2f} | {r['closed_rho_star']:.3f} |" for r in R["designer"]["by_lambda"]]
    L += ["", "## A6 learning algorithm (baseline)", "| batch | final exploration | rel. error tau2 | updates to settle within 5% |", "|---|---|---|---|"]
    L += [f"| {r['batch']} | {r['sig_end']} | {100*r['rel_err_t2']:.1f}% ± {100*r['rel_err_sd']:.1f} | {r['iters_to_5pct']:.0f} |" for r in R["learning"]]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    t0 = time.time(); path = os.path.join(RES, "ablations.json")
    R = json.load(open(path)) if os.path.exists(path) and "fig" in sys.argv else {}
    if "fig" not in sys.argv:
        R["disclosure"] = ablation_disclosure(); R["cost"] = ablation_cost(); R["grading"] = ablation_grading()
        R["blindspot"] = ablation_blindspot(); R["designer"] = ablation_designer(); R["learning"] = ablation_learning()
        R["baseline"] = BASE; R["seconds"] = time.time() - t0
        json.dump(R, open(path, "w"), indent=1)
    figures(R)
    open(os.path.join(RES, "ablations.md"), "w", encoding="utf-8").write(table_md(R))
    print(f"done in {time.time() - t0:.0f} s")
