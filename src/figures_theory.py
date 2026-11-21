"""Theory + learning figures. Run: python figures_theory.py  -> figures/*.png, results/fig_data_theory.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from style import plt, C, INK, INK2, BLUE_SEQ, label_end
from vegame import *
from learning import marl, log_linear, gradient_play

FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG, exist_ok=True)
data = {}
rhos = np.linspace(0, 1, 51)
SEL = sys.argv[1:] or ["F1","F2","F3","F4","F5","F6"]
import json as _j
_dp = os.path.join(os.path.dirname(__file__), "..", "results", "fig_data_theory.json")
if os.path.exists(_dp): data = _j.load(open(_dp))

if "F1" in SEL:
    # ---------------- F1: free-riding -- V2's equilibrium effort vs disclosure ----------------
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for j, w in enumerate([0.2, 0.4, 0.618, 0.8]):
        t2 = [nash(Params(rho=r, w=w))[1] for r in rhos]
        ax[0].plot(rhos, t2, color=C[j], label=f"anchoring w = {w}")
        label_end(ax[0], 1, t2[-1], f"w={w}")
    t2b = [nash(Params(rho=r, closure="bayes"))[1] for r in rhos]
    ax[0].plot(rhos, t2b, color=C[6], ls="--", label="Bayes-optimal V2")
    label_end(ax[0], 1, t2b[-1], "Bayes", dy=-6)
    ax[0].axhline(1.0, color=INK2, lw=1, ls=":")
    ax[0].text(0.02, 1.02, "V1 effort = 1 for every ρ (dominant strategy)", color=INK2, fontsize=8)
    ax[0].set(xlabel="disclosure probability ρ", ylabel="V2 equilibrium effort τ₂*",
              title="(a) Showing the verdict crowds out V2's effort", ylim=(-0.03, 1.12), xlim=(0, 1.13))
    ax[0].legend(loc="lower left", fontsize=8)
    # panel b: equilibrium MSE, fixed-effort vs endogenous
    for j, (clos, w, lab) in enumerate([("behavioral", 0.5, "anchoring w=0.5"), ("bayes", 0.5, "Bayes-optimal V2")]):
        p0 = Params(rho=0, w=w, closure=clos)
        t1b, t2b0 = nash(p0)
        fixed = [pipeline_mse(t1b, t2b0, p0.copy(rho=r)) for r in rhos]
        endo = [eq_outcome(p0.copy(rho=r))["mse"] for r in rhos]
        col = C[0] if j == 0 else C[6]
        ax[1].plot(rhos, endo, color=col, label=f"{lab}: efforts re-optimised")
        ax[1].plot(rhos, fixed, color=col, ls=":", label=f"{lab}: efforts held fixed")
        data[f"F1b_{clos}"] = dict(rho=rhos.tolist(), endo=endo, fixed=fixed)
    ax[1].fill_between(rhos, [pipeline_mse(1, 1, Params(rho=r, closure="bayes")) for r in rhos],
                       [eq_outcome(Params(rho=r, closure="bayes"))["mse"] for r in rhos], color=C[6], alpha=0.10)
    ax[1].text(0.55, 0.72, "free-riding\nchannel", color=C[6], fontsize=8.5)
    ax[1].set(xlabel="disclosure probability ρ", ylabel="pipeline error (excess MSE)",
              title="(b) Accuracy cost comes from the effort channel")
    ax[1].legend(fontsize=7.5, loc="upper left")
    fig.savefig(os.path.join(FIG, "F1_free_riding.png")); plt.close(fig)

if "F2" in SEL:
    # ---------------- F2: designer's Stackelberg problem ----------------
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    lams = [0.2, 0.3, 0.4, 0.6, 1.0]
    for j, lam in enumerate(lams):
        p = Params(closure="bayes", lam=lam)
        Ws = np.array([eq_outcome(p.copy(rho=r))["W"] for r in rhos])
        ax[0].plot(rhos, Ws - Ws.min(), color=C[j], label=f"λ = {lam}")
        k = int(np.argmin(Ws)); ax[0].plot(rhos[k], 0, "o", color=C[j], ms=6, mec="white", mew=1.5)
    ax[0].set(xlabel="disclosure probability ρ", ylabel="designer loss W(ρ) − min W",
              title="(a) Designer loss: accuracy + λ·compute", ylim=(-0.01, 0.35))
    ax[0].legend(fontsize=8, title="compute price", title_fontsize=8)
    lam_grid = np.linspace(0.05, 1.5, 59)
    rstar = {}
    for j, (clos, w, lab) in enumerate([("bayes", .5, "Bayes-optimal V2"), ("behavioral", .5, "anchoring w=0.5"),
                                        ("behavioral", .8, "anchoring w=0.8")]):
        rs = [designer_opt(Params(closure=clos, w=w, lam=l), grid=81)[0] for l in lam_grid]
        rstar[lab] = rs
        ax[1].plot(lam_grid, rs, color=[C[6], C[0], C[3]][j], label=lab, drawstyle="default")
    ax[1].axvline(0.25, color=INK2, lw=1, ls=":")
    ax[1].text(0.27, 0.05, "λ = 1/4: below this,\nnever disclose", fontsize=8, color=INK2)
    ax[1].set(xlabel="compute price λ", ylabel="optimal disclosure ρ*",
              title="(b) Optimal disclosure is partial and rises with λ")
    ax[1].legend(fontsize=8, loc="lower right")
    data["F2_rstar"] = dict(lam=lam_grid.tolist(), **rstar)
    fig.savefig(os.path.join(FIG, "F2_designer.png")); plt.close(fig)

if "F3" in SEL:
    # ---------------- F3: ordering ----------------
    ws = np.linspace(0.01, 0.99, 99); rr = np.linspace(0.05, 1, 40)
    Z = np.zeros((len(rr), len(ws)))
    for a, r in enumerate(rr):
        for b, w in enumerate(ws):
            A = eq_outcome(Params(rho=r, w=w, k1=0.5, k2=2))["mse"]   # cheap verifier first
            B = eq_outcome(Params(rho=r, w=w, k1=2, k2=0.5))["mse"]   # cheap verifier last
            Z[a, b] = A - B
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    lim = np.abs(Z).max()
    im = ax.contourf(ws, rr, Z, levels=np.linspace(-lim, lim, 21), cmap="RdBu_r")
    ax.contour(ws, rr, Z, levels=[0], colors=INK, linewidths=1.5)
    ax.axvline((5 ** .5 - 1) / 2, color=INK, ls=":", lw=1)
    ax.text(0.63, 0.12, "w = (√5−1)/2\n≈ 0.618 at ρ=1", fontsize=8)
    ax.text(0.08, 0.85, "cheap verifier\nshould go LAST", fontsize=9, color="white", weight="bold")
    ax.text(0.72, 0.85, "cheap verifier\nshould go FIRST", fontsize=9, color="white", weight="bold")
    cb = fig.colorbar(im, ax=ax); cb.set_label("MSE(cheap first) − MSE(cheap last)")
    ax.set(xlabel="anchoring weight w", ylabel="disclosure probability ρ", title="Who should verify last? (κ = 0.5 vs 2)")
    ax.grid(False)
    fig.savefig(os.path.join(FIG, "F3_ordering.png")); plt.close(fig)

if "F4" in SEL:
    # ---------------- F4: N-verifier cascade ----------------
    Ns = np.arange(1, 21)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    mb = [cascade_blind(N)[1] for N in Ns]
    ax[0].plot(Ns, mb, color=C[2], label="blind panel (independent, optimally pooled)")
    for j, w in enumerate([0.2, 0.5, 0.8]):
        m = [cascade(N, w=w)[1] for N in Ns]
        ax[0].plot(Ns, m, color=C[j * 1 if j == 0 else (1 if j == 1 else 3)], label=f"visible chain, w={w}")
        ax[0].axhline(1 / (1 + w), color=INK2, lw=0.8, ls=":")
        label_end(ax[0], 20, 1 / (1 + w), f"floor 1/(1+w) = {1/(1+w):.2f}", dy=5)
    mbay = [cascade(N, closure="bayes")[1] for N in Ns]
    ax[0].plot(Ns, mbay, color=C[6], ls="--", label="visible chain, Bayes-optimal (total collapse)")
    ax[0].set(xlabel="number of verifiers N", ylabel="pipeline error (excess MSE)", ylim=(0, 1.08),
              title="(a) More visible reviewers ≠ more accuracy", xlim=(1, 27))
    ax[0].legend(fontsize=7.5, loc="lower right", bbox_to_anchor=(1.0, 0.10))
    # compute per unit accuracy
    cb_ = [cascade_blind(N)[2] for N in Ns]
    ax[1].plot(Ns, cb_, color=C[2], label="blind panel")
    for j, w in enumerate([0.2, 0.5, 0.8]):
        ax[1].plot(Ns, [cascade(N, w=w)[2] for N in Ns], color=[C[0], C[1], C[3]][j], label=f"visible chain, w={w}")
    ax[1].plot(Ns, [cascade(N, closure="bayes")[2] for N in Ns], color=C[6], ls="--", label="visible, Bayes")
    ax[1].set(xlabel="number of verifiers N", ylabel="total compute Σ κτ", title="(b) ...but visibility does save compute")
    ax[1].legend(fontsize=7.5)
    data["F4"] = dict(N=Ns.tolist(), blind=mb, bayes=mbay)
    fig.savefig(os.path.join(FIG, "F4_cascade.png")); plt.close(fig)

if "F5" in SEL:
    # ---------------- F5: incentive regimes (sign reversal) ----------------
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for j, a in enumerate([1.0, 0.5, 0.0]):
        eq = [eq_outcome(Params(rho=r, w=0.5, a1=a, a2=a, k1=1, k2=1.5)) for r in rhos]
        lab = {1.0: "own-verdict grading (α=1)", 0.5: "mixed (α=0.5)", 0.0: "team / pipeline reward (α=0)"}[a]
        ax[0].plot(rhos, [e["t2"] for e in eq], color=C[j], label=lab)
        ax[1].plot(rhos, [e["t1"] for e in eq], color=C[j], label=lab)
        data[f"F5_alpha{a}"] = dict(t1=[e["t1"] for e in eq], t2=[e["t2"] for e in eq], mse=[e["mse"] for e in eq])
    ax[0].set(xlabel="disclosure probability ρ", ylabel="V2 effort τ₂*", title="(a) V2: visibility cuts effort under own grading,\nRAISES it under team reward")
    ax[1].set(xlabel="disclosure probability ρ", ylabel="V1 effort τ₁*", title="(b) V1: team reward makes V1's effort depend on ρ")
    ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
    fig.savefig(os.path.join(FIG, "F5_incentives.png")); plt.close(fig)

if "F6" in SEL:
    # ---------------- F6: learning dynamics ----------------
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
    p = Params(rho=0.5, w=0.5, c=0.3)
    ne = nash(p)
    _, _, path = nash(p, t0=(0.1, 1.9), return_path=True)
    path = np.array(path)
    gp = gradient_play(p, t0=(0.2, 1.9), eta=0.02, steps=3000)
    ll = log_linear(p, beta=150, steps=8000, seed=1)
    ax[0].plot(gp[:, 0], gp[:, 1], color=C[0], label="gradient play")
    ax[0].plot(path[:, 0], path[:, 1], "o-", color=C[1], ms=5, lw=1.2, label="best-response dynamics")
    ax[0].plot(ll[::40, 0], ll[::40, 1], ".", color=C[2], ms=3, alpha=0.5, label="log-linear learning (samples)")
    ax[0].plot(*ne, "*", color=INK, ms=14, label=f"Nash eq. ({ne[0]:.2f}, {ne[1]:.2f})")
    ax[0].set(xlabel="τ₁", ylabel="τ₂", title="(a) Classical dynamics → unique NE\n(ρ=0.5, w=0.5)")
    ax[0].legend(fontsize=7.5)
    # MARL: own-report, rho=1, fixed w=0.5 ; learned w ; team reward blind (lazy agent)
    runs = {"own grading, ρ=1, w=0.5": dict(rho=1.0, w=0.5),
            "own grading, ρ=1, V2 learns w": dict(rho=1.0, learn_w=True),
            "team reward, blind, κ₂=1.5": dict(rho=0.0, alpha=(0, 0), kappa=(1, 1.5))}
    theory = {"own grading, ρ=1, w=0.5": 0.5, "own grading, ρ=1, V2 learns w": 0.0, "team reward, blind, κ₂=1.5": 0.0}
    mres = {}
    for j, (lab, cfg) in enumerate(runs.items()):
        h = marl(iters=2500, seed=j, **cfg)
        mres[lab] = h
        col = [C[0], C[6], C[1]][j]
        t2 = h[:, 2] if cfg.get("rho", 0) > 0 else h[:, 1]
        ax[1].plot(t2, color=col, label=lab)
        ax[1].axhline(theory[lab], color=col, ls=":", lw=1)
    ax[1].set(xlabel="policy-gradient iteration (×4096 episodes)", ylabel="V2's learned effort τ₂",
              title="(b) Multi-agent policy gradient\non sampled verification episodes")
    ax[1].legend(fontsize=7.5)
    h = mres["own grading, ρ=1, V2 learns w"]
    ax[2].plot(h[:, 3], color=C[6], label="learned deference weight w")
    ax[2].plot(h[:, 2], color=C[1], label="learned effort τ₂ (shown verdict)")
    ax[2].plot(h[:, 0], color=C[0], label="V1 effort τ₁")
    ax[2].set(xlabel="policy-gradient iteration", title="(c) RL-trained V2 learns to rubber-stamp\n(ρ=1, V2 learns effort and deference)")
    ax[2].legend(fontsize=7.5)
    data["F6_marl_final"] = {k: v[-200:].mean(0).tolist() for k, v in mres.items()}
    fig.savefig(os.path.join(FIG, "F6_learning.png")); plt.close(fig)

json.dump(data, open(os.path.join(os.path.dirname(__file__), "..", "results", "fig_data_theory.json"), "w"))
print("done")
