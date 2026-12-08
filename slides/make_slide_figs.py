"""Slide figures for the final presentation, taken from the report's own figure code.

Every chart on the slides is drawn by src/figures_report.py, the script that draws the report's
figures, so the slides and the report show the same figures with the same data, colours and
wording. Multi-panel figures are also cut into single panels or rows, so each can be shown large
on a slide. Two slide-only charts (role statements, length law) have no figure in the report;
they are drawn here in the same style from the saved results.

Reads saved results only (no new experiments). F6 needs the cached learning runs
(results/fig_report_marl.npz; build once with  python src/figures_report.py marl).
Usage: python slides/make_slide_figs.py        Writes PNGs to slides/figs/.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, SRC)
import figures_report as FR  # noqa: E402  (sets the report's rcParams)

DPI = 250
_cap = {}


def _capture(fig, name):  # replaces FR.save: keep the figure instead of writing it
    _cap["fig"] = fig


FR.save = _capture


def draw(fn):
    _cap.clear()
    fn()
    fig = _cap["fig"]
    fig.canvas.draw()                 # run constrained layout once ...
    fig.set_layout_engine("none")     # ... then freeze it, so later edits cannot move the panels
    return fig


def full(fn, name):
    fig = draw(fn)
    fig.savefig(os.path.join(OUT, name), dpi=DPI, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", name)


def panels(fn, keep, name, notitle=False, xlabel=None):
    """Save only the panels with indices in `keep` (all other panels hidden), cropped tight."""
    fig = draw(fn)
    axes = list(fig.axes)
    sel = [axes[k] for k in keep]
    for a in axes:
        a.set_visible(a in sel)
    for a in sel:
        if notitle:
            a.set_title("")
        if xlabel is not None:  # shared x axis: show the category labels on this panel too
            a.tick_params(axis="x", labelbottom=True)
            a.set_xlabel(xlabel)
    r = fig.canvas.get_renderer()
    bb = Bbox.union([a.get_tightbbox(r) for a in sel]).transformed(fig.dpi_scale_trans.inverted()).padded(0.04)
    fig.savefig(os.path.join(OUT, name), dpi=DPI, bbox_inches=bb)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- report figures, whole
if not os.path.exists(FR.CACHE):  # F6 needs the learning runs; build them once (a few minutes)
    FR.build_marl_cache()
full(FR.f1, "F1_crowdout.png")
full(FR.f2, "F2_designer.png")
full(FR.f6, "F6_learning.png")
full(FR.f9, "F9_judges.png")
full(FR.f22, "F22_rationale.png")

# ---------------------------------------------------------------- report figures, cut into panels
F14_X = "item sets, ordered by solution length (the cost of checking); † collected after the length law was fitted"
panels(FR.f14, [0], "F14a_flips.png", notitle=True, xlabel=F14_X)
panels(FR.f14, [1], "F14b_tax.png", notitle=True)
for k, tag in enumerate("abcdef"):
    panels(FR.f26, [k], f"F26{tag}.png", notitle=True)
panels(FR.f26, [0, 1, 2], "F26_row1.png")
panels(FR.f26, [3, 4, 5], "F26_row2.png")

# ---------------------------------------------------------------- slide-only charts, same style
C, INK, INK2 = FR.C, FR.INK, FR.INK2
BIG = {"font.size": 17, "axes.titlesize": 17, "axes.labelsize": 17, "xtick.labelsize": 15.5, "ytick.labelsize": 15.5,
       "legend.fontsize": 15, "lines.linewidth": 2.6, "grid.linewidth": 1.0}


def save_big(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=DPI, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", name)


# Role statements (E5): follows a wrong shown verdict, and harmful flips (reasoning off, 80 held-out items)
E5 = json.load(open(os.path.join(RES, "final_experiments.json")))["E5"]
none_ = [E5["H12_follow_final_vs_none"]["rate_b"], E5["H14_harmful_final_vs_none"]["rate_b"]]
last = [E5["H12_follow_final_vs_none"]["rate_a"], E5["H14_harmful_final_vs_none"]["rate_a"]]
notlast = [E5["H13_follow_next_vs_none"]["rate_a"], E5["harmful_next_vs_none"]["rate_a"]]
with plt.rc_context(BIG):
    fig, ax = plt.subplots(figsize=(6.6, 5.2), layout="constrained")
    x = np.arange(2); bw = 0.26
    for k, (vals, col, lab) in enumerate([(none_, INK2, "no role statement"), (last, C[1], "“you are the last reviewer”"),
                                          (notlast, C[0], "“another reviewer comes after you”")]):
        xs = x + (k - 1) * bw
        ax.bar(xs, [100 * v for v in vals], bw * 0.9, color=col, label=lab)
        for xi, v in zip(xs, vals):
            ax.text(xi, 100 * v + 1.0, f"{100 * v:.0f}%", ha="center", va="bottom", fontsize=15, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(["follows a wrong\nshown verdict", "abandons its own\ncorrect verdict"])
    ax.set(ylabel="% of trials", ylim=(0, 75))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    save_big(fig, "rolecue.png")

# Length law: harmful flips with reasoning off against solution length; new sets hollow
T = json.load(open(os.path.join(RES, "trap.json")))["cells"]
cells = sorted({v["cell"] for v in T.values()}, key=lambda c: T[f"{c} · thinking off"]["mean_prompt_tokens"])
with plt.rc_context(BIG):
    fig, ax = plt.subplots(figsize=(6.6, 5.2), layout="constrained")
    for c in cells:
        v = T[f"{c} · thinking off"]; L = v["mean_prompt_tokens"]; h = 100 * v["harmful"]
        lo, hi = [100 * t for t in v["harmful_ci"]]
        ax.plot([L, L], [lo, hi], color=C[1], lw=1.8, alpha=0.7)
        ax.plot(L, h, "o", ms=12, color=C[1], mfc="white" if v.get("heldout") else C[1], mew=2.2, zorder=3)
        if v.get("chance_n", 0) >= 10:
            ax.plot(L, 100 * v["chance"], "_", ms=20, mew=2.6, color=INK, zorder=4)
    ax.plot([], [], "o", ms=11, color=C[1], label="sets used to fit the law")
    ax.plot([], [], "o", ms=11, color=C[1], mfc="white", mew=2.2, label="new sets, collected afterwards")
    ax.plot([], [], "_", ms=18, mew=2.6, color=INK, label="plain rerun of the blind prompt")
    ax.set(xlabel="solution length (prompt tokens)", ylabel="abandons its own correct verdict (%)", ylim=(0, 80))
    ax.legend(loc="upper left")
    save_big(fig, "length_law.png")
