"""Compact six-panel ablation figure for the final report (replaces F15, F17-F21 in the 35-page version).

Reads results/ablations.json and results/npanel.json (no new simulation).
Writes figures/F26_ablations.png and report/final/figures/F26_ablations.png.
Usage: python src/figures_compact.py
"""
import json, os, shutil
import numpy as np
from style import plt, C, INK2
from ablations import theory, acc_theory, BASE

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "..", "results"), os.path.join(HERE, "..", "figures")
REP = os.path.join(HERE, "..", "report", "final", "figures")

R = json.load(open(os.path.join(RES, "ablations.json")))
NP = json.load(open(os.path.join(RES, "npanel.json")))
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11.5, "legend.fontsize": 9})
dot = dict(ms=6, mec="white", mew=1, capsize=0, zorder=3)

fig, ax = plt.subplots(2, 3, figsize=(13.2, 7.6))
ax = ax.ravel()

# (a) A1: checker 2's effort against disclosure, three anchoring levels
rr = np.linspace(0, 1, 101)
for i, w in enumerate([0.2, 0.5, 0.8]):
    rows = [r for r in R["disclosure"] if r["w"] == w]
    ax[0].plot(rr, np.sqrt(1 - rr * w * (2 - w)), color=C[i], label=f"w = {w}")
    ax[0].errorbar([r["rho"] for r in rows], [r["learned_t2"] for r in rows], yerr=[r["sd_t2"] for r in rows], fmt="o", color=C[i], **dot)
ax[0].set(xlabel="disclosure probability ρ", ylabel="checker 2 effort τ₂", ylim=(0, 1.1))
ax[0].set_title("(a) A1: showing crowds out effort", loc="left")
ax[0].legend(loc="lower left", title="anchoring")

# (b) A2: learned trust against relative cost (deference law)
kk = np.linspace(0.2, 1.6, 141)
A = R["cost"]
ax[1].plot(kk, np.minimum(1, np.sqrt(kk)), color=C[0], label="trust w*, theory")
ax[1].errorbar([r["k2"] for r in A], [r["learned_w"] for r in A], yerr=[r["sd_w"] for r in A], fmt="o", color=C[0], **dot)
ax[1].plot(kk, np.maximum(0, 1 / np.sqrt(kk) - 1), color=C[1], label="effort τ₂, theory")
ax[1].errorbar([r["k2"] for r in A], [r["learned_t2"] for r in A], yerr=[r.get("sd_t2", 0) for r in A], fmt="o", color=C[1], **dot)
ax[1].set(xlabel="relative cost of checking κ₂/κ₁", ylabel="learned value", ylim=(0, 1.1))
ax[1].set_title("(b) A2: deference rises with cost", loc="left")
ax[1].legend(loc="center right")

# (c) A3: grading decides the sign (kappa2 = 1.5)
fine = np.linspace(0, 1, 41)
for i, a in enumerate([1.0, 0.5, 0.0]):
    rows = [r for r in R["grading"] if r["alpha"] == a]
    lab = {1.0: "own verdict (α = 1)", 0.5: "mixed (α = 0.5)", 0.0: "team reward (α = 0)"}[a]
    th = [theory({**BASE, "rho": float(x), "a1": a, "a2": a, "k2": 1.5})[1] for x in fine]
    ax[2].plot(fine, th, color=C[i], label=lab)
    ax[2].errorbar([r["rho"] for r in rows], [r["learned_t2"] for r in rows], yerr=[r["sd_t2"] for r in rows], fmt="o", color=C[i], **dot)
ax[2].set(xlabel="disclosure probability ρ", ylabel="checker 2 effort τ₂", ylim=(-0.03, 0.9))
ax[2].set_title("(c) A3: grading decides the sign", loc="left")
ax[2].legend(loc="upper right")

# (d) A4: what a second blind checker adds, against the shared blind spot
B = R["blindspot"]; cc = np.linspace(0, 1, 101)
t1, t2 = B[0]["theory_t1"], B[0]["theory_t2"]
gain = 100 * (acc_theory(cc + 1 / (t1 + t2)) - acc_theory(cc + 1 / t1))
ax[3].plot(cc, gain, color=C[2], label="theory")
ax[3].plot([r["c"] for r in B], [100 * (r["acc_pooled_mc"] - r["acc_single_mc"]) for r in B], "o", color=C[2], ms=6, mec="white", mew=1, label="simulation")
ax[3].set(xlabel="shared blind spot c", ylabel="accuracy gain (points)", ylim=(0, 5.5))
ax[3].set_title("(d) A4: blind spots shrink the gain", loc="left")
ax[3].legend(loc="upper right")

# (e) A5: designer's best disclosure against the compute price
D = R["designer"]; ll = np.linspace(0.1, 1.6, 300)
cf = [0 if l <= 0.25 else 1 if l >= 1 else (1 - (1 / np.sqrt(l) - 1) ** 2) / (1 - l * (1 / np.sqrt(l) - 1) ** 2) for l in ll]
ax[4].plot(ll, cf, color=C[0], label="closed form (Result 4)")
ax[4].plot([r["lam"] for r in D["by_lambda"]], [r["sim_rho_star"] for r in D["by_lambda"]], "o", color=C[1], ms=6, mec="white", mew=1, label="from simulation")
ax[4].set(xlabel="compute price λ", ylabel="best disclosure ρ*", ylim=(-0.05, 1.08))
ax[4].set_title("(e) A5: hide, then partial, then show", loc="left")
ax[4].legend(loc="lower right")

# (f) A6: total checking against N, blind panel (three gradings) and visible chain
Ns = np.arange(1, 6)
for i, (a, lab) in enumerate([(0.0, "panel, team reward"), (0.25, "panel, mixed (α = 0.25)"), (1.0, "panel, own verdict")]):
    ax[5].plot(Ns, np.sqrt(Ns ** 2 * a + 1 - a), color=C[i], label=lab)
    pts = [r for r in NP["rl"] if r["case"] == "equal costs" and r["alpha"] == a]
    ax[5].errorbar([r["N"] - 0.08 for r in pts], [r["learned_total_mean"] for r in pts], yerr=[r["learned_total_sd"] for r in pts], fmt="o", color=C[i], **dot)
ch = [r for r in NP["rl"] if r["case"] == "visible chain"]
ax[5].plot(Ns, np.ones(len(Ns)), color=INK2, ls="--", label="visible chain, any grading")
ax[5].plot([r["N"] + 0.08 for r in ch], [r["learned_total_mean"] for r in ch], "s", color=INK2, mfc="white", ms=6, mew=1.4, zorder=4)
ax[5].set(xlabel="number of checkers N", ylabel="total checking T", ylim=(0, 5.6), xticks=[1, 2, 3, 4, 5])
ax[5].set_title("(f) A6: panels add checking, chains do not", loc="left")
ax[5].legend(loc="upper left")

fig.tight_layout(w_pad=2.0, h_pad=2.2)
for d in (FIG, REP):
    fig.savefig(os.path.join(d, "F26_ablations.png"))
print("wrote F26_ablations.png")
