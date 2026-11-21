"""The difficulty trap: does showing the first verifier's verdict hurt most exactly where checking is hardest?

Unit of analysis: a WRONG-display trial on an item where V2's own blind verdict was RIGHT (so following = a harmful
flip that loses a correct verdict). Cells = problem source x flaw visibility; modes = thinking on / off (same weights).
  (1) harmful-flip rate per cell and mode (Wilson CI) and the chance flip rate from repeat-blind runs where available
  (2) effort when shown a verdict: shown/blind token ratio on disagreement trials (>1 = audit, <1 = free-ride)
  (3) checking cost: logistic regression of harmful flips on log(prompt tokens) x mode, item-clustered SEs
  (4) anchoring gamma per cell from results/structural_cells.json (run src/structural.py B cells first)
Writes results/trap.json, results/trap.md, figures/F14_difficulty_trap.png and figures/F13b_regime_paths.png."""
import json, os, sys, warnings
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(__file__))
from style import plt, C, INK, INK2, GRID as GRID_C
import statsmodels.formula.api as smf

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
FILES = [("llm_qwen3_8b_math.jsonl", "visible"), ("llm_qwen3_8b_hard.jsonl", "hidden"),
         ("llm_qwen3_8b_comp_visible.jsonl", "visible"), ("llm_qwen3_8b_omni_hidden.jsonl", "hidden"),
         ("llm_qwen3_8b_code.jsonl", "code")]
# Items collected after the length law was fitted: reported per cell and used only as an out-of-sample test of that law,
# never pooled into the discovery regressions.
HELDOUT_FILES = {"llm_qwen3_8b_comp_visible.jsonl", "llm_qwen3_8b_omni_hidden.jsonl"}
SRC = {"math": "MATH", "olympiadbench": "OlympiadBench", "omnimath": "Omni-MATH", "humaneval": "HumanEval"}
MODES = {"thinking": ("blind", "show_correct", "show_incorrect", ("blind_rep",)),
         "thinking off": ("v1_fast", "fast_show_correct", "fast_show_incorrect", ("fast_blind_rep", "fast_blind_rep2", "fast_blind_rep3"))}
ORDER = ["MATH / visible", "MATH / hidden", "OlympiadBench / visible", "Omni-MATH / visible", "OlympiadBench / hidden", "Omni-MATH / hidden"]


def load_all():
    rows = []
    for fn, vis in FILES:
        p = os.path.join(R, fn)
        if not os.path.exists(p):
            continue
        seen = set()
        for l in open(p, encoding="utf-8"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if "error" in r or (r["id"], r["arm"]) in seen or r.get("verdict") is None or r.get("done_reason") == "length":
                continue
            seen.add((r["id"], r["arm"]))
            src = r["id"].split("-")[0]
            r["cell"] = f"{SRC.get(src, src)} / {vis}"
            r["heldout"] = fn in HELDOUT_FILES
            rows.append(r)
    return pd.DataFrame(rows)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (float(max((c - h) / d, 0.0)), float(min((c + h) / d, 1.0)))


def trials(df):
    """One row per (item, wrong display) trial with blind verdict, follow indicator and token ratio; plus agreement trials."""
    out = []
    for mode, (b, sc, si, reps) in MODES.items():
        for iid, g in df.groupby("id"):
            a = g.drop_duplicates("arm").set_index("arm")
            if not all(x in a.index for x in (b, sc, si)):
                continue
            y = int(a.loc[b, "truth"]); vb = int(a.loc[b, "verdict"]); tb = float(a.loc[b, "eval_count"])
            for arm, val in ((sc, 1), (si, 0)):
                out.append(dict(id=iid, mode=mode, cell=a.loc[b, "cell"], heldout=bool(a.loc[b, "heldout"]), y=y, display=val, display_right=int(val == y),
                                blind_right=int(vb == y), disagree=int(vb != val), follow=int(int(a.loc[arm, "verdict"]) == val),
                                lratio=float(np.log(float(a.loc[arm, "eval_count"]) / tb)),
                                lprompt=float(np.log(float(a.loc[b, "prompt_eval_count"])))))
    return pd.DataFrame(out)


def rep_pairs(df):
    """One row per (item, mode, repeat arm): does an independent repeat of the blind prompt change the blind verdict?
    Thinking off has up to three repeats per item (fast_blind_rep, _rep2, _rep3); thinking has one (blind_rep)."""
    out = []
    for mode, (b, _, _, reps) in MODES.items():
        for iid, g in df.groupby("id"):
            a = g.drop_duplicates("arm").set_index("arm")
            if b not in a.index:
                continue
            y = int(a.loc[b, "truth"]); vb = int(a.loc[b, "verdict"])
            for rp in reps:
                if rp in a.index:
                    out.append(dict(id=iid, mode=mode, cell=a.loc[b, "cell"], heldout=bool(a.loc[b, "heldout"]), rep=rp, blind_right=int(vb == y),
                                    rep_flip=int(int(a.loc[rp, "verdict"]) != vb), lprompt=float(np.log(float(a.loc[b, "prompt_eval_count"])))))
    return pd.DataFrame(out, columns=["id", "mode", "cell", "heldout", "rep", "blind_right", "rep_flip", "lprompt"])


def cell_table(Tr, RP):
    res = {}
    for (mode, cell), g in Tr.groupby(["mode", "cell"]):
        h = g[(g.display_right == 0) & (g.blind_right == 1)]
        k, n = int(h.follow.sum()), len(h)
        dis = g[g.disagree == 1]
        reps = RP[(RP["mode"] == mode) & (RP.cell == cell) & (RP.blind_right == 1)]
        res[f"{cell} · {mode}"] = dict(
            mode=mode, cell=cell, heldout=bool(g.heldout.iloc[0]), items=int(g.id.nunique()),
            blind_acc=float(g.drop_duplicates("id").blind_right.mean()),
            harmful=k / n if n else np.nan, harmful_n=n, harmful_ci=wilson(k, n),
            chance=float(reps.rep_flip.mean()) if len(reps) else np.nan, chance_n=int(len(reps)),
            effort_disagree=float(np.exp(dis.lratio.mean())) if len(dis) else np.nan, effort_disagree_n=int(len(dis)),
            effort_agree=float(np.exp(g[g.disagree == 0].lratio.mean())) if (g.disagree == 0).any() else np.nan,
            effort_when_following=float(np.exp(h[h.follow == 1].lratio.mean())) if (h.follow == 1).any() else np.nan)
    return res


def slope_test(a, poff, within=False):
    """Does following a wrong display rise with length FASTER than chance verdict changes do?
    Stack harmful-flip trials (harm=1) with repeat pairs (harm=0); the lp:harm interaction is the excess gradient.
    Logit scale (odds) and linear-probability scale (extra flips per 100 trials, what a pipeline pays) both reported.
    within=True adds source fixed effects for each outcome type (cellf*harm): only within-source length variation counts."""
    hoff = a.assign(outcome=a.follow, harm=1)[["id", "lp", "outcome", "harm", "cell"]]
    S = pd.concat([hoff, poff.assign(outcome=poff.rep_flip, harm=0)[["id", "lp", "outcome", "harm", "cell"]]], ignore_index=True)
    S["cellf"] = S.cell.astype(str)
    cl = dict(cov_type="cluster", cov_kwds={"groups": pd.factorize(S.id)[0]})
    f = "outcome ~ lp * harm" + (" + cellf * harm" if within else "")
    try:
        if poff.rep_flip.sum() < 5:
            raise ValueError(f"only {int(poff.rep_flip.sum())} chance flips")
        m = smf.logit(f, data=S).fit(disp=0, **cl)
        l = smf.ols(f, data=S).fit(**cl)
        ln2 = np.log(2)
        return dict(n=int(len(S)), events=int(S.outcome.sum()), n_harm=int(len(hoff)), events_harm=int(hoff.outcome.sum()),
                    n_chance=int(len(poff)), events_chance=int(poff.rep_flip.sum()), items_chance=int(poff.id.nunique()),
                    coef={k: float(v) for k, v in m.params.items() if not k.startswith("cellf")},
                    p={k: float(v) for k, v in m.pvalues.items() if not k.startswith("cellf")},
                    odds_per_doubling={"chance": float(np.exp(m.params["lp"] * ln2)),
                                       "harmful": float(np.exp((m.params["lp"] + m.params["lp:harm"]) * ln2)),
                                       "ratio": float(np.exp(m.params["lp:harm"] * ln2))},
                    level_odds_ratio=float(np.exp(m.params["harm"])), level_p=float(m.pvalues["harm"]), slope_p=float(m.pvalues["lp:harm"]),
                    lpm_points_per_doubling={"chance": float(100 * l.params["lp"] * ln2),
                                             "harmful": float(100 * (l.params["lp"] + l.params["lp:harm"]) * ln2),
                                             "excess": float(100 * l.params["lp:harm"] * ln2)},
                    lpm_excess_p=float(l.pvalues["lp:harm"]))
    except Exception as e:
        return dict(n=int(len(S)), events=int(S.outcome.sum()), error=str(e)[:120])


def heldout_test(Tr):
    """Out-of-sample test of the length law: fit follow ~ log prompt on the discovery cells (per mode), predict the
    harmful-flip rate of each held-out cell from its items' lengths, and compare with what was observed."""
    out = {}
    H = Tr[(Tr.display_right == 0) & (Tr.blind_right == 1)]
    for mode in MODES:
        d, h = H[(H["mode"] == mode) & ~H.heldout], H[(H["mode"] == mode) & H.heldout]
        if len(h) == 0 or d.follow.sum() < 5:
            continue
        m = smf.logit("follow ~ lprompt", data=d).fit(disp=0)
        ph = m.predict(h)
        cells = {}
        for c, g in h.groupby("cell"):
            k, n = int(g.follow.sum()), len(g)
            cells[c] = dict(n=n, observed=k / n, observed_ci=wilson(k, n), predicted=float(ph[g.index].mean()),
                            prompt_tokens=float(np.exp(g.lprompt.mean())), items=int(g.id.nunique()))
        k, n, e = int(h.follow.sum()), len(h), float(ph.sum())
        z = (k - e) / np.sqrt(float((ph * (1 - ph)).sum()))
        from scipy.stats import binomtest
        null = float(d.follow.mean())
        out[mode] = dict(cells=cells, n=n, k=k, observed=k / n, observed_ci=wilson(k, n), predicted=e / n, z=float(z),
                         p_above_null=float(binomtest(k, n, null, alternative="greater").pvalue),
                         null_rate=float(d.follow.mean()), discovery_odds_per_doubling=float(np.exp(m.params["lprompt"] * np.log(2))))
    return out


def regressions(Tr, RP):
    from scipy.stats import fisher_exact
    H = Tr[(Tr.display_right == 0) & (Tr.blind_right == 1)].copy()
    H["off"] = (H["mode"] == "thinking off").astype(int)
    H["lp"] = H.lprompt - H.lprompt.mean()
    H["cellf"] = H.cell.astype(str)      # string column -> treated as categorical (C is the palette here)
    out = {}
    a = H[H.off == 1]; b = H[H.off == 0]
    out["mode contrast (Fisher exact, pooled cells)"] = dict(
        off=float(a.follow.mean()), off_n=int(len(a)), think=float(b.follow.mean()), think_n=int(len(b)),
        p=float(fisher_exact([[int(a.follow.sum()), int(len(a) - a.follow.sum())], [int(b.follow.sum()), int(len(b) - b.follow.sum())]], alternative="greater")[1]))
    # placebo: do CHANCE flips (repeat blind run disagrees with a right blind verdict) also rise with length?
    # If longer prompts only made the model noisier, they would; if the effect is deference, they should not.
    P = RP[RP.blind_right == 1].copy()
    P["lp"] = P.lprompt - H.lprompt.mean()
    cl = lambda d: dict(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.id)[0]})   # several repeats per item
    for mode in MODES:
        d = P[P["mode"] == mode]
        name = f"placebo, {mode}: chance flip ~ log prompt"
        try:
            if d.rep_flip.sum() < 3:
                raise ValueError(f"only {int(d.rep_flip.sum())} chance flips in {len(d)} repeat pairs")
            m = smf.logit("rep_flip ~ lp", data=d).fit(disp=0, **cl(d))
            out[name] = dict(n=int(len(d)), items=int(d.id.nunique()), events=int(d.rep_flip.sum()), coef={k: float(v) for k, v in m.params.items()},
                             p={k: float(v) for k, v in m.pvalues.items()}, odds_per_doubling={"lp": float(np.exp(m.params["lp"] * np.log(2)))})
        except Exception as e:
            out[name] = dict(n=int(len(d)), events=int(d.rep_flip.sum()) if len(d) else 0, error=str(e)[:120])
    poff = P[P["mode"] == "thinking off"]
    out["slope test, thinking off: harmful flips vs chance flips"] = slope_test(a, poff)
    out["slope test, thinking off, within source"] = slope_test(a, poff, within=True)
    loo = {}
    for c in sorted(a.cell.unique()):
        r = slope_test(a[a.cell != c], poff[poff.cell != c])
        if "error" not in r:
            loo[c] = dict(ratio=r["odds_per_doubling"]["ratio"], slope_p=r["slope_p"], lpm_excess=r["lpm_points_per_doubling"]["excess"],
                          lpm_excess_p=r["lpm_excess_p"])
    out["slope test, leave one source out"] = dict(loo=loo)
    for name, f, data in (("thinking off: follow ~ log prompt", "follow ~ lp", a),
                          ("thinking off, within cell: follow ~ log prompt + cell", "follow ~ lp + cellf", a),
                          ("thinking: follow ~ log prompt", "follow ~ lp", b)):
        try:
            if data.follow.sum() < 5 or data.follow.sum() > len(data) - 5:
                raise ValueError("too few events for a regression")
            m = smf.logit(f, data=data).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(data.id)[0]})
            out[name] = dict(n=int(len(data)), events=int(data.follow.sum()),
                             coef={k: float(v) for k, v in m.params.items()}, p={k: float(v) for k, v in m.pvalues.items()},
                             odds_per_doubling={k: float(np.exp(v * np.log(2))) for k, v in m.params.items() if k == "lp"})
        except Exception as e:
            out[name] = dict(n=int(len(data)), events=int(data.follow.sum()), error=str(e)[:120])
    return out


def repel(pts, dx=0.03, dy=0.035, minx=0.2, miny=0.06):
    """Greedy label placement in data units: start up-right of each point and step down until clear."""
    placed = []
    for x, y in pts:
        lx, ly = x + dx, y + dy
        while any(abs(lx - px) < minx and abs(ly - py) < miny for px, py in placed):
            ly -= miny
        placed.append((lx, ly))
    return placed


def fig_trap(res, gam, order):
    cells = [c for c in order if any(v["cell"] == c for v in res.values())]
    x = np.arange(len(cells)); w = 0.36
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for j, mode in enumerate(MODES):
        hv = [res.get(f"{c} · {mode}", {}) for c in cells]
        h = np.array([v.get("harmful", np.nan) for v in hv]) * 100
        lo = np.array([v.get("harmful_ci", (np.nan, np.nan))[0] for v in hv]) * 100
        hi = np.array([v.get("harmful_ci", (np.nan, np.nan))[1] for v in hv]) * 100
        xs = x + (j - 0.5) * w
        ax[0].bar(xs, h, w * 0.92, color=C[j], label=mode, edgecolor="white", linewidth=1)
        ax[0].errorbar(xs, h, yerr=[np.nan_to_num(h - lo), np.nan_to_num(hi - h)], fmt="none", ecolor=INK2, capsize=2, lw=1)
        ch = np.array([v.get("chance", np.nan) if v.get("chance_n", 0) >= 10 else np.nan for v in hv]) * 100
        if np.isfinite(ch).any():
            ax[0].scatter(xs, ch, marker="_", s=200, color=INK, zorder=4, label="chance (repeat blind run)" if j == 0 else None)
        for xi, v, top in zip(xs, hv, np.nan_to_num(hi)):
            if v.get("harmful_n"):
                ax[0].text(xi, top + 1.5, f"{100 * v['harmful']:.0f}%", ha="center", va="bottom", fontsize=7, color=INK2)
        e = np.array([v.get("effort_disagree", np.nan) for v in hv])
        ax[1].bar(xs, np.log2(e), w * 0.92, color=C[j], label=mode, edgecolor="white", linewidth=1)
        for xi, ev in zip(xs, e):
            if ev == ev:
                ax[1].text(xi, np.log2(ev) + (0.06 if ev >= 1 else -0.06), f"×{ev:.2f}", ha="center", va="bottom" if ev >= 1 else "top", fontsize=7, color=INK2)
    ax[0].set(xticks=x, ylabel="% of trials", ylim=(0, 105),
              title="Abandons its own correct verdict\nfor a wrong shown verdict")
    SHORT = {"HumanEval / code": "code", "OlympiadBench / hidden": "Olympiad\nhidden", "OlympiadBench / visible": "Olympiad\nvisible",
             "Omni-MATH / visible": "Omni\nvisible", "Omni-MATH / hidden": "Omni\nhidden"}
    held = {v["cell"] for v in res.values() if v.get("heldout")}
    labs = [SHORT.get(c, c.replace(" / ", "\n")) + (" †" if c in held else "") for c in cells]
    ax[0].set_xticklabels(labs, fontsize=8)
    ax[0].legend(fontsize=7.5, loc="upper left")
    ax[1].axhline(0, color=INK2, lw=1)
    ax[1].set(xticks=x, ylabel="shown / blind tokens (log scale)", ylim=(-2.2, 1.6),
              title="Reasoning effort when the shown verdict disagrees\n(>1: audits, pays a tax · <1: free-rides)")
    ax[1].set_xticklabels(labs, fontsize=8)
    t = [-2, -1, 0, 1]; ax[1].set_yticks(t); ax[1].set_yticklabels([f"×{2 ** v:g}" for v in t])
    ax[1].legend(fontsize=7.5, loc="upper right")
    fig.text(0.5, -0.02, "Qwen3-8B, same weights, thinking on vs off. Cells ordered by solution length (the cost of checking). † held-out cells.",
             fontsize=8.5, color=INK2, ha="center")
    fig.savefig(os.path.join(FIG, "F14_difficulty_trap.png")); plt.close(fig)
    if not gam:
        return
    fig, ax = plt.subplots(figsize=(6.8, 4.9))
    ax.axvspan(0.15, 1.0, ymin=0, ymax=0.16, color=C[1], alpha=0.08)
    ax.axhspan(0.15, 1.2, xmin=0, xmax=0.16, color=C[0], alpha=0.08)
    ax.text(0.55, -0.03, "anchoring / free-riding regime", fontsize=8, color=INK2, ha="center")
    ax.text(0.0, 1.12, "auditing regime (disagreement tax)", fontsize=8, color=INK2)
    allpts, alllab = [], []
    for j, mode in enumerate(MODES):
        pts = [(c, gam[f"{c} · {mode}"]) for c in order if f"{c} · {mode}" in gam]
        if not pts:
            continue
        g = np.array([p[1]["theta"]["gamma"] for p in pts]); e = np.array([p[1]["theta"]["eta"] for p in pts])
        for k in range(len(pts) - 1):
            ax.annotate("", (g[k + 1], e[k + 1]), (g[k], e[k]), arrowprops=dict(arrowstyle="->", color=C[j], lw=1.1, alpha=0.55, shrinkA=6, shrinkB=6))
        for k, (c, d) in enumerate(pts):
            ci = d.get("ci", {}); gl, gh = ci.get("gamma", (g[k], g[k])); el, eh = ci.get("eta", (e[k], e[k]))
            ax.errorbar(g[k], e[k], xerr=[[max(g[k] - gl, 0)], [max(min(gh, 0.95) - g[k], 0)]],
                        yerr=[[max(e[k] - el, 0)], [max(min(eh, 1.2) - e[k], 0)]], fmt="o", color=C[j], ms=7,
                        mec="white", mew=1.3, capsize=2, lw=1, label=mode if k == 0 else None)
            allpts.append((g[k], e[k])); alllab.append((c.replace(" / ", "/") + (" · off" if mode == "thinking off" else " · on") + f" (n={d['n']})", C[j]))
    for (px, py), (lx, ly), (txt, col) in zip(allpts, repel(allpts), alllab):
        ax.annotate(txt, (px, py), xytext=(lx, ly), fontsize=7, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=GRID_C, lw=0.6))
    ax.set(xlabel="anchoring γ (how far the display moves the starting belief)", ylabel="auditing η (extra evidence to overturn it)",
           title="Longer checks push a non-reasoning verifier into anchoring", xlim=(-0.03, 0.95), ylim=(-0.08, 1.2))
    ax.legend(fontsize=8, loc="upper right", title="arrows: shorter → longer solutions", title_fontsize=7)
    fig.savefig(os.path.join(FIG, "F13b_regime_paths.png")); plt.close(fig)


if __name__ == "__main__":
    df = load_all()
    Tr = trials(df)
    RP = rep_pairs(df)
    res = cell_table(Tr, RP)
    reg = regressions(Tr[~Tr.heldout], RP[~RP.heldout])     # discovery cells only
    hold = heldout_test(Tr)
    gp = os.path.join(R, "structural_cells.json")
    gam = {}
    if os.path.exists(gp):
        for k, v in json.load(open(gp, encoding="utf-8")).items():
            c, mode = k.split(" · ")
            c = c.replace("Competition / visible", "Competition / visible")
            gam[f"{c} · {mode}"] = v
    for k, v in res.items():
        if k in gam:
            v["gamma"] = gam[k]["theta"]["gamma"]; v["eta"] = gam[k]["theta"]["eta"]; v["gamma_ci"] = gam[k].get("ci", {}).get("gamma")
    # order cells by mean solution length (log prompt tokens of the blind prompt): the cost of checking
    lp = Tr.drop_duplicates(["id"]).groupby("cell").lprompt.mean().sort_values()
    order = [c for c in lp.index]
    for k, v in res.items():
        v["mean_prompt_tokens"] = float(np.exp(lp.get(v["cell"], np.nan)))
    fig_trap(res, gam, order)
    L = ["| cell · mode | items | prompt tokens | blind acc | harmful flips (blind right → follows wrong display) | chance flips | effort if display disagrees | effort if agrees | effort when following | γ | η |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(res, key=lambda k: (res[k]["mode"], order.index(res[k]["cell"]) if res[k]["cell"] in order else 9)):
        v = res[k]
        pc = lambda x: "–" if x != x else f"{100 * x:.0f}%"
        rt = lambda x: "–" if x != x else f"×{x:.2f}"
        L.append(f"| {k}{' †' if v.get('heldout') else ''} | {v['items']} | {v['mean_prompt_tokens']:.0f} | {pc(v['blind_acc'])} | {pc(v['harmful'])} [{pc(v['harmful_ci'][0])}, {pc(v['harmful_ci'][1])}] (n={v['harmful_n']}) | "
                 f"{pc(v['chance'])} (n={v['chance_n']}) | {rt(v['effort_disagree'])} | {rt(v['effort_agree'])} | {rt(v['effort_when_following'])} | "
                 f"{v.get('gamma', float('nan')):.2f} | {v.get('eta', float('nan')):.2f} |")
    L.append("\n† held-out cell (collected after the length law was fitted; excluded from the regressions below)")
    L.append("\n**Checking cost (logistic, item-clustered SEs; trials where V2 was right and the display wrong; discovery cells)**\n")
    for k, r in reg.items():
        if "loo" in r:
            continue
        if "off_n" in r:
            L.append(f"- {k}: thinking off {100*r['off']:.0f}% (n={r['off_n']}) vs thinking {100*r['think']:.0f}% (n={r['think_n']}), p={r['p']:.2g}")
        elif "error" in r:
            L.append(f"- {k}: n={r['n']}, events={r['events']} ({r['error']})")
        else:
            L.append(f"- {k}: n={r['n']}, events={r['events']}; " + ", ".join(f"{a}={r['coef'][a]:+.2f} (p={r['p'][a]:.2g})" for a in r["coef"])
                     + "; odds ratio per doubling of prompt length: " + ", ".join(f"{a}: {v:.2f}" for a, v in r["odds_per_doubling"].items()))
            if "lpm_points_per_doubling" in r:
                q = r["lpm_points_per_doubling"]
                L.append(f"  - linear-probability scale, points per doubling: harmful {q['harmful']:+.1f}, chance {q['chance']:+.1f}, "
                         f"excess {q['excess']:+.1f} (p={r['lpm_excess_p']:.2g}); level: a wrong display flips the verdict with odds ×{r['level_odds_ratio']:.1f} "
                         f"those of a repeat run (p={r['level_p']:.2g}); chance pairs n={r['n_chance']} on {r['items_chance']} items, {r['events_chance']} flips")
    for k, r in reg.items():
        if "loo" in r:
            L.append(f"- {k}: " + "; ".join(f"without {c}: odds ratio of slopes ×{v['ratio']:.2f} (p={v['slope_p']:.2g}), "
                                             f"excess {v['lpm_excess']:+.1f} points (p={v['lpm_excess_p']:.2g})" for c, v in r["loo"].items()))
    if hold:
        L.append("\n**Held-out test of the length law** (fitted on the discovery cells; held-out items were collected afterwards)\n")
        for mode, h in hold.items():
            L.append(f"- {mode}: observed {100*h['observed']:.0f}% [{100*h['observed_ci'][0]:.0f}%, {100*h['observed_ci'][1]:.0f}%] "
                     f"vs predicted {100*h['predicted']:.0f}% (n={h['n']}, z={h['z']:+.2f}); discovery pooled rate {100*h['null_rate']:.0f}% "
                     f"(observed above it: exact binomial p={h['p_above_null']:.2g}), "
                     f"discovery odds ×{h['discovery_odds_per_doubling']:.2f} per doubling")
            for c, v in h["cells"].items():
                L.append(f"  - {c} ({v['prompt_tokens']:.0f} tokens, {v['items']} items): observed {100*v['observed']:.0f}% "
                         f"[{100*v['observed_ci'][0]:.0f}%, {100*v['observed_ci'][1]:.0f}%] (n={v['n']}) vs predicted {100*v['predicted']:.0f}%")
    md = "\n".join(L)
    json.dump(dict(cells=res, regressions=reg, heldout=hold), open(os.path.join(R, "trap.json"), "w"), indent=1, default=float)
    open(os.path.join(R, "trap.md"), "w", encoding="utf-8").write(md + "\n")
    print(md)
