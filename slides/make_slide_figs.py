"""Slide figures for the final presentation: large fonts, two main colors, no gradients.

Reads saved results only (no new experiments). Writes PNGs to slides/figs/.
Usage: python slides/make_slide_figs.py
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)

NAVY, ORANGE, GRAY, INK, LIGHT = "#1F3A68", "#D9622B", "#8C9196", "#222222", "#E6E8EB"
FS = (8.4, 5.0)
FONT = "Calibri" if any("calibri" in f.lower() for f in font_manager.findSystemFonts()) else "DejaVu Sans"
plt.rcParams.update({
    "font.family": FONT, "font.size": 20, "axes.titlesize": 22, "axes.labelsize": 21,
    "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18,
    "axes.edgecolor": "#555555", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": LIGHT,
    "grid.linewidth": 1.0, "axes.axisbelow": True, "lines.linewidth": 3.2, "legend.frameon": False,
    "savefig.dpi": 220, "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white",
})
A = json.load(open(os.path.join(RES, "ablations.json")))
NP = json.load(open(os.path.join(RES, "npanel.json")))
TR = json.load(open(os.path.join(RES, "trap.json")))
SH = json.load(open(os.path.join(RES, "shapley.json")))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("wrote", name)


def end_label(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(10, dy), textcoords="offset points", color=color, fontsize=19, va="center", fontweight="bold")


# 1. Crowd-out: checker 2's effort against disclosure (theory lines, learner dots)
fig, ax = plt.subplots(figsize=FS)
rr = np.linspace(0, 1, 201)
for w, col in [(0.2, GRAY), (0.5, ORANGE), (0.8, NAVY)]:
    ax.plot(rr, np.sqrt(1 - rr * w * (2 - w)), color=col)
    rows = [r for r in A["disclosure"] if r["w"] == w]
    ax.plot([r["rho"] for r in rows], [r["learned_t2"] for r in rows], "o", color=col, ms=11, mec="white", mew=1.5)
    end_label(ax, 1.0, np.sqrt(1 - w * (2 - w)), f"w = {w}", col)
ax.set(xlabel="how often the verdict is shown, ρ", ylabel="checker 2's effort, τ₂", ylim=(0, 1.08), xlim=(-0.02, 1.18))
ax.text(0.02, 0.08, "lines: equilibrium     dots: learning agents", color=INK, fontsize=17, transform=ax.transAxes)
save(fig, "crowdout.png")

# 2. Deference law: learned trust against relative cost
fig, ax = plt.subplots(figsize=FS)
kk = np.linspace(0.2, 1.6, 300)
ax.plot(kk, np.minimum(1, np.sqrt(kk)), color=NAVY)
ax.plot([r["k2"] for r in A["cost"]], [r["learned_w"] for r in A["cost"]], "o", color=ORANGE, ms=12, mec="white", mew=1.5)
ax.set(xlabel="checker 2's cost of checking ÷ checker 1's", ylabel="weight put on the shown verdict", ylim=(0.3, 1.08))
ax.text(0.62, 0.62, "theory: min(1, √(κ₂/κ₁))", color=NAVY, fontsize=19, fontweight="bold")
ax.text(1.12, 0.9, "learned by RL", color=ORANGE, fontsize=19, fontweight="bold")
save(fig, "deference.png")

# 3. Best disclosure against the price of compute
fig, ax = plt.subplots(figsize=FS)
ll = np.linspace(0.1, 1.6, 600)
s = 1 / np.sqrt(ll) - 1
cf = np.where(ll <= 0.25, 0, np.where(ll >= 1, 1, (1 - s ** 2) / (1 - ll * s ** 2)))
ax.axvspan(0.1, 0.25, color="#F1F2F4", zorder=0); ax.axvspan(1.0, 1.6, color="#F1F2F4", zorder=0)
ax.plot(ll, cf, color=NAVY)
D = A["designer"]["by_lambda"]
ax.plot([r["lam"] for r in D], [r["sim_rho_star"] for r in D], "o", color=ORANGE, ms=12, mec="white", mew=1.5)
ax.text(0.175, 0.5, "hide", ha="center", fontsize=21, color=INK, fontweight="bold")
ax.text(0.62, 0.42, "show part\nof the time", ha="center", fontsize=21, color=INK, fontweight="bold")
ax.text(1.3, 0.5, "always show", ha="center", fontsize=21, color=INK, fontweight="bold")
ax.set(xlabel="price of compute relative to errors, λ", ylabel="best disclosure, ρ*", xlim=(0.1, 1.6), ylim=(-0.04, 1.06))
ax.text(1.58, 0.06, "line: closed form   dots: learning agents", ha="right", fontsize=16, color=INK)
save(fig, "disclosure.png")

# 4. Panel vs chain: total checking against the number of checkers
fig, ax = plt.subplots(figsize=FS)
Ns = np.arange(1, 6)
for a, col, lab, yl in [(1.0, NAVY, "panel, own-verdict grading", 4.55), (0.25, ORANGE, "panel, mixed grading", 2.25), (0.0, GRAY, "panel, team reward", 0.55)]:
    ax.plot(Ns, np.sqrt(Ns ** 2 * a + 1 - a), color=col, label="_")
    pts = [r for r in NP["rl"] if r["case"] == "equal costs" and r["alpha"] == a]
    ax.plot([r["N"] for r in pts], [r["learned_total_mean"] for r in pts], "o", color=col, ms=11, mec="white", mew=1.5)
    ax.plot([], [], color=col, marker="o", ms=10, label=lab)
ch = [r for r in NP["rl"] if r["case"] == "visible chain"]
ax.plot(Ns, np.ones(5), color=INK, ls="--", lw=2.6)
ax.plot([r["N"] for r in ch], [r["learned_total_mean"] for r in ch], "s", color=INK, mfc="white", ms=11, mew=2)
ax.plot([], [], color=INK, ls="--", marker="s", mfc="white", ms=10, mew=2, label="visible chain, any grading")
ax.legend(loc="upper left", fontsize=18)
ax.set(xlabel="number of checkers, N", ylabel="total checking (x one checker)", xticks=[1, 2, 3, 4, 5], xlim=(0.8, 5.2), ylim=(0, 5.5))
save(fig, "panel_chain.png")

# 5. Regime: harmful flips, reasoning on vs off (discovery sets, ordered by length)
C = TR["cells"]
cells = [("HumanEval / code", "code"), ("MATH / visible", "MATH\nvisible flaw"), ("MATH / hidden", "MATH\nhidden flaw"), ("OlympiadBench / hidden", "Olympiad\nhidden flaw")]
on = [100 * C[f"{c} · thinking"]["harmful"] for c, _ in cells]
off = [100 * C[f"{c} · thinking off"]["harmful"] for c, _ in cells]
fig, ax = plt.subplots(figsize=FS)
x = np.arange(len(cells)); w = 0.38
b1 = ax.bar(x - w / 2, on, w, color=NAVY, label="reasoning on")
b2 = ax.bar(x + w / 2, off, w, color=ORANGE, label="reasoning off")
for xs, vals in ((x - w / 2, on), (x + w / 2, off)):
    for xi, v in zip(xs, vals):
        ax.text(xi, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=19, color=INK)
ax.set(xticks=x, ylabel="abandons a correct verdict (%)", ylim=(0, 68))
ax.set_xticklabels([l for _, l in cells])
ax.legend(loc="upper left")
ax.text(3.45, 64, "longer solutions →", ha="right", fontsize=17, color=GRAY)
save(fig, "regime_flips.png")

# 6. Regime: reasoning length when the shown verdict disagrees (x blind)
on_e = [C[f"{c} · thinking"]["effort_disagree"] for c, _ in cells]
off_e = [C[f"{c} · thinking off"]["effort_disagree"] for c, _ in cells]
fig, ax = plt.subplots(figsize=FS)
ax.bar(x - w / 2, on_e, w, color=NAVY, label="reasoning on")
ax.bar(x + w / 2, off_e, w, color=ORANGE, label="reasoning off")
ax.axhline(1, color=INK, lw=2)
for xs, vals in ((x - w / 2, on_e), (x + w / 2, off_e)):
    for xi, v in zip(xs, vals):
        ax.text(xi, v + 0.03, f"{v:.1f}×", ha="center", va="bottom", fontsize=19, color=INK)
ax.set(xticks=x, ylabel="reasoning when contradicted ÷ blind", ylim=(0, 2.45))
ax.set_xticklabels([l for _, l in cells])
ax.legend(loc="upper left", ncol=2)
save(fig, "regime_tax.png")

# 7. Length law: harmful flips (reasoning off) against prompt length, new items hollow
order = sorted({v["cell"] for v in C.values()}, key=lambda c: C[f"{c} · thinking off"]["mean_prompt_tokens"])
fig, ax = plt.subplots(figsize=FS)
for c in order:
    v = C[f"{c} · thinking off"]; L = v["mean_prompt_tokens"]; h = 100 * v["harmful"]; lo, hi = [100 * t for t in v["harmful_ci"]]
    ax.plot([L, L], [lo, hi], color=ORANGE, lw=2, alpha=0.6)
    ax.plot(L, h, "o", ms=14, color=ORANGE, mfc="white" if v["heldout"] else ORANGE, mew=2.5)
    ax.plot(L, 100 * v["chance"], "_", ms=22, mew=3, color=INK)
ax.set(xlabel="solution length (prompt tokens)", ylabel="abandons a correct verdict (%)", ylim=(0, 80), xlim=(200, 1080))
ax.plot([], [], "o", ms=12, color=ORANGE, label="sets used to fit the law")
ax.plot([], [], "o", ms=12, color=ORANGE, mfc="white", mew=2.5, label="new sets, collected afterwards")
ax.plot([], [], "_", ms=20, mew=3, color=INK, label="plain rerun of the blind prompt")
ax.legend(loc="upper left")
save(fig, "length_law.png")

# 8. Rationale versus verdict: flaws caught (reasoning on, hard math)
arms = [("nothing\n(blind)", 60), ("bare verdict\nINCORRECT", 68), ("verdict +\nwrong pointer", 63), ("verdict +\ntrue pointer", 87)]
fig, ax = plt.subplots(figsize=FS)
cols = [GRAY, NAVY, NAVY, ORANGE]
ax.bar(range(4), [v for _, v in arms], 0.6, color=cols)
for i, (_, v) in enumerate(arms):
    ax.text(i, v + 1.5, f"{v}%", ha="center", va="bottom", fontsize=22, color=INK, fontweight="bold")
ax.set(xticks=range(4), ylabel="hidden flaws caught (%)", ylim=(0, 100))
ax.set_xticklabels([a for a, _ in arms])
save(fig, "rationale.png")

# 9. Role statements: following a wrong verdict and harmful flips (reasoning off, held-out items)
groups = ["follows a wrong\nshown verdict", "abandons a\ncorrect verdict"]
none_, last, notlast = [46, 36], [25, 14], [34, 22]
fig, ax = plt.subplots(figsize=FS)
x = np.arange(2); w = 0.26
for k, (vals, col, lab) in enumerate([(none_, GRAY, "no role statement"), (last, ORANGE, "“you are the last reviewer”"), (notlast, NAVY, "“another reviewer comes after you”")]):
    xs = x + (k - 1) * w
    ax.bar(xs, vals, w * 0.95, color=col, label=lab)
    for xi, v in zip(xs, vals):
        ax.text(xi, v + 1.2, f"{v}%", ha="center", va="bottom", fontsize=20, color=INK)
ax.set(xticks=x, ylabel="% of trials", ylim=(0, 72))
ax.set_xticklabels(groups)
ax.legend(loc="upper right")
save(fig, "rolecue.png")

# 10. Judges: best panel accuracy by size, real vs if errors were independent
real = SH["best_by_size_real"]; ind = SH["best_by_size_indep"]


def series(d):
    if isinstance(d, dict):
        ks = sorted(d, key=lambda t: int(t)); return [int(k) for k in ks], [d[k]["v"] if isinstance(d[k], dict) else d[k] for k in ks]
    xs = list(range(1, len(d) + 1)); return xs, [r["v"] if isinstance(r, dict) else (r[1] if isinstance(r, (list, tuple)) else r) for r in d]


try:
    xr, yr = series(real); xi_, yi = series(ind)
    keep = [k for k, x_ in enumerate(xr) if x_ >= 1]; xr = [xr[k] for k in keep]; yr = [yr[k] for k in keep]
    keep = [k for k, x_ in enumerate(xi_) if x_ >= 1]; xi_ = [xi_[k] for k in keep]; yi = [yi[k] for k in keep]
    fig, ax = plt.subplots(figsize=FS)
    ax.plot(xi_, 100 * np.array(yi), color=GRAY, ls="--", marker="o", ms=10, label="if errors were independent")
    ax.plot(xr, 100 * np.array(yr), color=NAVY, marker="o", ms=11, label="real judges")
    ax.set(xlabel="number of judges on the panel", ylabel="best panel accuracy (%)", xticks=[k for k in xr if k >= 1], xlim=(0.7, 8.3), ylim=(88, 98))
    ax.legend(loc="lower right")
    save(fig, "judges.png")
except Exception as exc:  # report the structure so the plot can be fixed
    print("judges plot skipped:", exc, type(real), str(real)[:300])
