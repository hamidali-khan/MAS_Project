"""Extra figures: F7 (efficiency band + verdict vs rationale), F8 (Weaver overlap), F9 (cooperative panel
game / Shapley), F10 (drift-diffusion micro-foundation)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from style import plt, C, INK, INK2, BLUE_SEQ, GRID, label_end
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from vegame import *
from ddm import DDMVerifier

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "figures")
SEL = sys.argv[1:] or ["F7", "F8", "F9", "F10"]
blues = LinearSegmentedColormap.from_list("b", BLUE_SEQ)

if "F7" in SEL:
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
    lams = np.exp(np.linspace(np.log(0.03), np.log(5), 60))
    def poa_bayes(l):
        fb = 2 * np.sqrt(l)
        return (0.5 + 2 * l) / fb if l < .25 else ((1 + l) / fb if l > 1 else 1.0)
    ax[0].plot(lams, [poa_bayes(l) for l in lams], color=C[6], label="Bayes-optimal V2 (closed form)")
    for j, w in enumerate([0.5, 0.8]):
        ls = np.exp(np.linspace(np.log(0.03), np.log(5), 22))
        v = [designer_opt(Params(w=w, lam=l), grid=61)[1] / (2 * np.sqrt(l)) for l in ls]
        ax[0].plot(ls, v, "o-", ms=3.5, lw=1.5, color=[C[0], C[3]][j], label=f"anchoring w={w} (numerical)")
    ax[0].axvspan(0.25, 1.0, color=C[2], alpha=0.10)
    ax[0].text(0.3, 1.42, "disclosure alone\nis first-best\n(λ ∈ [1/4, 1])", fontsize=8, color=INK)
    ax[0].text(0.035, 1.05, "needs MORE effort:\nreward design", fontsize=8, color=INK2)
    ax[0].text(1.6, 1.05, "needs LESS effort\nthan V1's dominant\nlevel", fontsize=8, color=INK2)
    ax[0].set(xscale="log", xlabel="compute price λ (log scale)", ylabel="price of anarchy W(ρ*)/W(first best)",
              title="(a) Information design is efficient only in a band", ylim=(0.98, 1.6))
    ax[0].legend(fontsize=7.5, loc="upper center")
    # verdict vs rationale map
    ws = np.linspace(0.0, 0.85, 120); ths = np.linspace(0, 6, 120)
    Z = np.zeros((len(ths), len(ws)))
    for a, th in enumerate(ths):
        for b, w in enumerate(ws):
            vis = (1 - w) / np.sqrt(1 + th) + w ** 2     # rho=1, k=1 closed form
            eff = (1 - w) * np.sqrt(1 + th)
            Z[a, b] = 2 if vis < 0.5 else (1 if eff > 1 else 0)
    cmap = ListedColormap(["#f6d2c4", "#fbe9b7", "#c6ecdc"])
    ax[1].pcolormesh(ws, ths, Z, cmap=cmap, shading="auto", vmin=0, vmax=2)
    wl = ws[ws < 1 / np.sqrt(2)]
    ax[1].plot(wl, ((1 - wl) / (0.5 - wl ** 2)) ** 2 - 1, color=INK, lw=1.5)
    ax[1].plot(ws, 1 / (1 - ws) ** 2 - 1, color=INK2, lw=1.2, ls="--")
    ax[1].text(0.05, 5.2, "rationale is a COMPLEMENT:\nhigher accuracy AND less compute", fontsize=8, color=INK)
    ax[1].text(0.47, 0.5, "verdict-like disclosure:\nSUBSTITUTE (accuracy falls)", fontsize=8, color=INK)
    ax[1].text(0.12, 1.6, "V2 sharper,\npipeline still worse", fontsize=7.5, color=INK2)
    ax[1].set(xlabel="anchoring weight w", ylabel="rationale focus gain θ",
              title="(b) Verdict vs rationale disclosure (ρ = 1)", ylim=(0, 6), xlim=(0, 0.85))
    ax[1].grid(False)
    fig.savefig(os.path.join(FIG, "F7_efficiency_rationale.png")); plt.close(fig)

if "F8" in SEL:
    M = np.load(os.path.join(ROOT, "results", "weaver_mats.npz"), allow_pickle=True)
    names = list(M["names"]); PHI = M["PHI"]
    S = json.load(open(os.path.join(ROOT, "results", "weaver_summary.json")))
    import pandas as pd
    pr = pd.read_csv(os.path.join(ROOT, "results", "weaver_pairs.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.45})
    P = PHI.copy(); np.fill_diagonal(P, np.nan)
    im = ax[0].imshow(P, cmap=blues, vmin=0, vmax=0.8)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                ax[0].text(j, i, f"{PHI[i,j]:.2f}", ha="center", va="center", fontsize=7,
                           color="white" if PHI[i, j] > 0.5 else INK)
    ax[0].set_xticks(range(len(names))); ax[0].set_xticklabels(names, rotation=45, ha="right", fontsize=7.5)
    ax[0].set_yticks(range(len(names))); ax[0].set_yticklabels(names, fontsize=7.5)
    ax[0].grid(False)
    fig.colorbar(im, ax=ax[0], fraction=0.046).set_label("error correlation φ")
    ax[0].set_title(f"(a) Judges err together: mean φ = {S['mean_phi']:.2f},\n"
                    f"8 judges ≈ {S['n_eff']:.2f} independent ones (50k MATH500 samples)")
    lost = (pr.pair_indep - pr.pair_real) * 100
    ax[1].scatter(pr.phi, lost, s=40, color=C[0], edgecolor="white", linewidth=1.2, zorder=3)
    b = np.polyfit(pr.phi, lost, 1); xs = np.linspace(pr.phi.min(), pr.phi.max(), 10)
    ax[1].plot(xs, np.polyval(b, xs), color=INK2, lw=1, ls="--")
    r = np.corrcoef(pr.phi, lost)[0, 1]
    ax[1].set(xlabel="pairwise error correlation φ", ylabel="accuracy gain lost to overlap (pp)",
              title=f"(b) Overlap erases about half of a 2nd judge's gain\n(49%, 95% CI 25-68%; r = {r:.2f} across 28 pairs)")
    fig.savefig(os.path.join(FIG, "F8_weaver_overlap.png")); plt.close(fig)

if "F9" in SEL:
    R = json.load(open(os.path.join(ROOT, "results", "shapley.json")))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ks = list(range(1, 9))
    br = [R["best_by_size_real"][str(k)] for k in ks]; bi = [R["best_by_size_indep"][str(k)] for k in ks]
    ax[0].plot(ks, bi, "o-", color=C[2], label="independence counterfactual (same TPR/TNR)")
    ax[0].plot(ks, br, "o-", color=C[0], label="real judges (shared blind spots)")
    label_end(ax[0], 8, br[-1], f"{br[-1]:.3f}", dy=-8); label_end(ax[0], 8, bi[-1], f"{bi[-1]:.3f}", dy=6)
    ax[0].set(xlabel="panel size |S| (best coalition of that size)", ylabel="coalition value v(S) (balanced acc.)",
              title="(a) Real panels saturate at 3 judges", xlim=(0.7, 8.9))
    ax[0].legend(fontsize=8, loc="lower right")
    names = R["names"]; sr = np.array(R["shapley_real"]); si = np.array(R["shapley_indep"])
    y = np.arange(len(names)); h = 0.38
    ax[1].barh(y - h / 2, si, height=h, color=C[2], label="independence counterfactual")
    ax[1].barh(y + h / 2, sr, height=h, color=C[0], label="real judges")
    ax[1].set_yticks(y); ax[1].set_yticklabels(names, fontsize=8); ax[1].invert_yaxis()
    ax[1].set(xlabel="Shapley value (share of v(N) − v(∅))", title="(b) Shapley credit / cost shares")
    ax[1].legend(fontsize=8, loc="lower right")
    fig.savefig(os.path.join(FIG, "F9_cooperative_shapley.png")); plt.close(fig)

if "F10" in SEL:
    gs = np.linspace(0, 2.5, 101)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for j, c in enumerate([0.0, 0.1, 0.2]):
        acc, T, rA, rD = [], [], [], []
        for g in gs:
            o = DDMVerifier(c=c, gamma=g, A=3.0, q_clean=0.85, q_trap=0.1).outcomes()
            acc.append(o["shown_acc"] - o["blind_acc"]); T.append(o["shown_T"] / o["blind_T"])
            rA.append(o["ratio_agree"]); rD.append(o["ratio_dis"])
        col = [C[0], C[1], C[3]][j]
        ax[0].plot(gs, np.array(acc) * 100, color=col, label=f"shared blind spots c = {c}")
        ax[1].plot(gs, T, color=col, label=f"c = {c}")
        ax[2].plot(gs, rA, color=col, label=f"agree, c={c}")
        ax[2].plot(gs, rD, color=col, ls="--", label=f"disagree, c={c}")
    for a in ax[:2]:
        a.axvline(1.0, color=INK2, lw=1, ls=":")
    ax[0].axhline(0, color=INK2, lw=0.8)
    ax[0].text(1.03, ax[0].get_ylim()[0] * 0.8 if ax[0].get_ylim()[0] < 0 else -3, "γ = 1:\ncalibrated", fontsize=8, color=INK2)
    ax[0].set(xlabel="deference to shown verdict γ (1 = Bayes)", ylabel="accuracy change vs blind (pp)",
              title="(a) Calibrated deference is accuracy-neutral;\nover-deference costs accuracy")
    ax[1].set(xlabel="deference γ", ylabel="reasoning time shown / blind", title="(b) ...while compute always falls")
    ax[2].axhline(1, color=INK2, lw=0.8)
    ax[2].set(xlabel="deference γ", ylabel="tokens shown / blind",
              title="(c) Predicted token response by agreement\nwith V2's own blind verdict")
    ax[0].legend(fontsize=7.5); ax[1].legend(fontsize=7.5); ax[2].legend(fontsize=7, ncol=2)
    fig.savefig(os.path.join(FIG, "F10_ddm.png")); plt.close(fig)
print("ok")
