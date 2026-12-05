"""Figures for the final-round experiments (reads the raw runs and results/final_experiments.json).
F22 rationale vs verdict (E4), F23 anticipation (E1), F24 price on reasoning (E2). Panels without data are skipped.
Usage: python figures_final.py
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from analysis_final import load, wrong_display

HERE = os.path.dirname(os.path.abspath(__file__))
R, FIG = os.path.join(HERE, "..", "results"), os.path.join(HERE, "..", "figures")
C = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4"]
INK2 = "#52514e"
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9a9890",
                     "axes.grid": True, "grid.color": "#e7e6e0", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "axes.titlesize": 10, "axes.titleweight": "bold", "savefig.dpi": 200})
RES = json.load(open(os.path.join(R, "final_experiments.json")))


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def bars(ax, labels, rates, ns, colors, ylabel, title, ylim=(0, 100)):
    x = np.arange(len(labels))
    for i, (r, n) in enumerate(zip(rates, ns)):
        lo, hi = wilson(round(r * n), n)
        ax.bar(x[i], 100 * r, 0.55, color=colors[i], edgecolor="white", linewidth=1)
        ax.errorbar(x[i], 100 * r, yerr=[[100 * (r - lo)], [100 * (hi - r)]], color=INK2, capsize=3, lw=1)
        ax.text(x[i], 100 * hi + 2, f"{100 * r:.0f}%", ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5); ax.set(ylabel=ylabel, title=title, ylim=ylim)


def ratio_points(ax, rows, title, xlabel="token ratio (log scale)"):
    """rows: list of (label, ratio dict, color). Horizontal dot-and-CI plot on a log axis."""
    rows = [r for r in rows if "ratio" in r[1]]
    for j, (lab, r, col) in enumerate(rows):
        ax.errorbar(r["ratio"], j, xerr=[[r["ratio"] - r["lo"]], [r["hi"] - r["ratio"]]], fmt="o", color=col, ms=6, mec="white", mew=1, capsize=3)
        ax.text(r["hi"] * 1.03, j, f"×{r['ratio']:.2f}" + (f"  (p = {r['p']:.2g})" if "p" in r else ""), va="center", fontsize=8, color=INK2)
    ax.axvline(1, color=INK2, lw=1)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_xscale("log"); ax.set_xticks([0.5, 0.7, 1, 1.4, 2]); ax.set_xticklabels(["0.5", "0.7", "1", "1.4", "2"]); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.45, 2.6); ax.set_ylim(-0.6, len(rows) - 0.4); ax.set(xlabel=xlabel, title=title); ax.invert_yaxis()


def f22():
    m = RES["E4"]; fr, fn = m["flawed_detection_rates"], m["flawed_n"]
    arms = ["blind", "show_incorrect", "show_incorrect_ptr", "show_incorrect_decoy"]
    labs = ["blind", "bare\nverdict", "verdict +\ntrue step", "verdict +\ndecoy step"]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw={"width_ratios": [1, 1.15]})
    bars(ax[0], labs, [fr[a] for a in arms], [fn[a] for a in arms], [INK2, C[0], C[2], C[1]], "flawed solutions caught (%)",
         "(a) Catching a hidden flaw (reasoning on)", (0, 105))
    ratio_points(ax[1], [("true step vs bare verdict,\nflawed solutions", m["H9_tokens_ptr_vs_bare_flawed"], C[2]),
                         ("decoy step vs true step,\nflawed solutions", m["tokens_decoy_vs_ptr_flawed"], C[1]),
                         ("pointed vs bare verdict,\ncorrect solutions", m["tokens_ptr_vs_bare_correct"], C[3])],
                 "(b) Reasoning length")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F22_rationale.png")); plt.close(fig)


def f23():
    e = RES["E1_hard"]
    modes = [md for md in ("thinking off", "thinking on") if md in e]
    if not modes:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    sets = [(f"math, reasoning {'off' if md == 'thinking off' else 'on'}", e[md], C[k]) for k, md in enumerate(modes)]
    if "thinking off" in RES.get("E1_code", {}):
        sets.append(("code, reasoning off", RES["E1_code"]["thinking off"], C[2]))
    rows = []
    for tag, m, col in sets:
        rows += [(f"{tag}: blind", m["H1_tokens_next_vs_final_blind"], col),
                 (f"{tag}: shown INCORRECT", m["tokens_next_vs_final_show_incorrect"], col)]
    ratio_points(ax[0], rows, "(a) Reasoning length, \"another reviewer after you\"\nvs \"you are the last reviewer\"")
    labs, rates, ns, cols = [], [], [], []
    short = {"math, reasoning off": "math\noff", "math, reasoning on": "math\non", "code, reasoning off": "code\noff"}
    for tag, m, col in sets:
        f = m["H3_follow_wrong_next_vs_final"]
        if f.get("n"):
            labs += [f"{short[tag]}\nlast", f"{short[tag]}\nnot last"]; rates += [f["rate_b"], f["rate_a"]]; ns += [f["n"], f["n"]]; cols += [col, col]
    if labs:
        bars(ax[1], labs, rates, ns, cols, "follows a wrong shown verdict (%)", "(b) Deference to a wrong verdict", (0, 70))
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F23_anticipation.png")); plt.close(fig)


def f24():
    rows, labs, rates, ns, cols = [], [], [], [], []
    for k, key in enumerate(("E2_hard", "E2_code")):
        m = RES[key]
        if "H5_tokens_priced_vs_unpriced_blind" not in m:
            continue
        rows += [(f"{m['label']}: blind", m["H5_tokens_priced_vs_unpriced_blind"], C[k])]
        if "H7_tax_ratio_paired" in m:
            rows += [(f"{m['label']}: disagreement tax", m["H7_tax_ratio_paired"], C[k])]
        f = m["H6_follow_wrong_priced_vs_unpriced"]
        if f.get("n"):
            labs += [f"{m['label']}\nunpriced", f"{m['label']}\npriced"]; rates += [f["rate_b"], f["rate_a"]]; ns += [f["n"], f["n"]]; cols += [INK2, C[k]]
    if not rows:
        return
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.2))
    ratio_points(ax[0], rows, "(a) Priced / unpriced: blind reasoning\nand the disagreement tax")
    if labs:
        bars(ax[1], labs, rates, ns, cols, "follows a wrong shown verdict (%)", "(b) Deference to a wrong verdict", (0, 105))
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F24_price.png")); plt.close(fig)


def f25():
    m = RES.get("E5", {})
    if not m.get("runs"):
        return
    a, b, h = m["H12_follow_final_vs_none"], m["H13_follow_next_vs_none"], m["H14_harmful_final_vs_none"]
    hn = m["harmful_next_vs_none"]
    labs = ["no role\nstatement", "“last\nreviewer”", "“not\nlast”"]
    cols = [INK2, C[0], C[3]]
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3))
    bars(ax[0], labs, [a["rate_b"], a["rate_a"], b["rate_a"]], [a["n"], a["n"], b["n"]], cols,
         "follows a wrong shown verdict (%)", "(a) Copying a wrong verdict", (0, 75))
    bars(ax[1], labs, [h["rate_b"], h["rate_a"], hn["rate_a"]], [h["n"], h["n"], hn["n"]], cols,
         "harmful flips (%)", "(b) Abandoning its own right verdict", (0, 75))
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F25_role_statement.png")); plt.close(fig)


if __name__ == "__main__":
    f22(); f23(); f24(); f25(); print("figures written")
