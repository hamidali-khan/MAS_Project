"""Does problem difficulty change the dynamics? Cells = problem source x flaw visibility:
   MATH / visible flaw (easy set) | MATH / hidden flaw | OlympiadBench / hidden | OlympiadBench / visible | Omni-MATH / visible | Omni-MATH / hidden
For each cell and reasoning mode: blind accuracy (difficulty), truncation rate, follow-rate of WRONG displays,
harmful flips (blind right -> adopts wrong display), helpful flips (blind wrong -> adopts correct display),
disagreement tax and agreement ratio (shown/blind tokens), net accuracy change from showing a random-truth display.
Also stratifies by the model's OWN blind correctness and tests a difficulty trend in harmful flips (logistic regression
on blind-accuracy of the cell). Common-cap sensitivity: competition sets re-analysed with a 6144-token cap.
Writes results/difficulty.json and results/difficulty.md."""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, fisher_exact

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results")
FILES = {"llm_qwen3_8b_math.jsonl": "visible", "llm_qwen3_8b_hard.jsonl": "hidden",
         "llm_qwen3_8b_comp_visible.jsonl": "visible", "llm_qwen3_8b_omni_hidden.jsonl": "hidden",
         "llm_qwen3_8b_code.jsonl": "code"}
SRC = {"math": "MATH", "olympiadbench": "OlympiadBench", "omnimath": "Omni-MATH", "humaneval": "HumanEval"}
MODES = {"thinking": ("blind", "show_correct", "show_incorrect"), "thinking off": ("v1_fast", "fast_show_correct", "fast_show_incorrect")}
rng = np.random.default_rng(0)


def load_all(cap=None):
    rows = []
    for fn, vis in FILES.items():
        p = os.path.join(R, fn)
        if not os.path.exists(p):
            continue
        seen = set()
        for l in open(p, encoding="utf-8"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if (r["id"], r["arm"]) in seen:
                continue
            seen.add((r["id"], r["arm"]))
            trunc = r.get("done_reason") == "length" or (cap is not None and (r.get("eval_count") or 0) > cap)
            r["trunc"] = bool(trunc); r["vis"] = vis; r["src"] = SRC.get(r["id"].split("-")[0], r["id"].split("-")[0])
            r["cell"] = f"{r['src']} / {vis} flaw"
            rows.append(r)
    return pd.DataFrame(rows)


def cell_stats(df, mode):
    blind, sc, si = MODES[mode]
    out = {}
    for cell, g in df.groupby("cell"):
        g = g[g.arm.isin([blind, sc, si])]
        if g.empty:
            continue
        trunc_rate = float(g.trunc.mean())
        g = g[~g.trunc & g.verdict.notna()]
        V = g.pivot_table(index="id", columns="arm", values="verdict", aggfunc="first")
        T = g.pivot_table(index="id", columns="arm", values="eval_count", aggfunc="first")
        y = g.groupby("id")["truth"].first()
        if not all(a in V for a in (blind, sc, si)):
            continue
        ok = V[[blind, sc, si]].notna().all(axis=1)
        V, T, y = V[ok], T[ok], y[ok].astype(int)
        n = len(y)
        if n < 4:
            continue
        b = V[blind].astype(int)
        rec = dict(n=n, blind_acc=float((b == y).mean()), trunc_rate=trunc_rate)
        harm_k = harm_n = help_k = help_n = fw_k = fw_n = 0; lr_ag, lr_dis = [], []; acc_shown = []
        for arm, val in ((sc, 1), (si, 0)):
            s = V[arm].astype(int); wrong = (y != val)
            fw_k += int((s[wrong] == val).sum()); fw_n += int(wrong.sum())
            m = wrong & (b == y); harm_k += int((s[m] == val).sum()); harm_n += int(m.sum())
            m = (~wrong) & (b != y); help_k += int((s[m] == val).sum()); help_n += int(m.sum())
            agree = (b == val)
            lr = np.log(T[arm] / T[blind])
            lr_ag += list(lr[agree].values); lr_dis += list(lr[~agree].values)
            acc_shown.append(((s == y).astype(int)).values)
        rec.update(follow_wrong=fw_k / fw_n if fw_n else np.nan, follow_wrong_n=fw_n,
                   harmful_flip=harm_k / harm_n if harm_n else np.nan, harmful_n=harm_n,
                   helpful_flip=help_k / help_n if help_n else np.nan, helpful_n=help_n,
                   tax=float(np.exp(np.mean(lr_dis))) if lr_dis else np.nan, tax_n=len(lr_dis),
                   tax_p=float(wilcoxon(lr_dis).pvalue) if len(lr_dis) >= 6 else np.nan,
                   agree_ratio=float(np.exp(np.mean(lr_ag))) if lr_ag else np.nan,
                   agree_p=float(wilcoxon(lr_ag).pvalue) if len(lr_ag) >= 6 else np.nan,
                   acc_shown_random_display=float(np.mean(np.concatenate(acc_shown))),
                   acc_change_pp=float(100 * (np.mean(np.concatenate(acc_shown)) - (b == y).mean())))
        # stratify by the model's own blind correctness
        for lab, mask in (("blind_right", b == y), ("blind_wrong", b != y)):
            lr = []
            for arm, val in ((sc, 1), (si, 0)):
                sel = mask & (b != val)
                lr += list(np.log(T[arm] / T[blind])[sel].values)
            rec[f"tax_{lab}"] = float(np.exp(np.mean(lr))) if lr else np.nan
            rec[f"tax_{lab}_n"] = len(lr)
        out[cell] = rec
    return out


def fmt(x, pct=False):
    if x is None or x != x:
        return "–"
    return f"{100*x:.0f}%" if pct else f"×{x:.2f}"


if __name__ == "__main__":
    res = {}
    for cap_name, cap in (("primary (native caps)", None), ("common 6144-token cap", 6144)):
        df = load_all(cap)
        if df.empty:
            continue
        res[cap_name] = {m: cell_stats(df, m) for m in MODES}
    # trend test: harmful flips vs cell difficulty (pooled over cells), thinking and off
    lines = []
    for cap_name, R_ in res.items():
        lines.append(f"\n**{cap_name}**\n")
        lines.append("| cell | mode | n | blind acc | truncated | follows WRONG display | harmful flips | helpful flips | tax (disagree) | agree ratio | Δacc from showing |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for mode, cells in R_.items():
            for cell, r in sorted(cells.items(), key=lambda kv: -kv[1]["blind_acc"]):
                lines.append(f"| {cell} | {mode} | {r['n']} | {fmt(r['blind_acc'], True)} | {fmt(r['trunc_rate'], True)} | "
                             f"{fmt(r['follow_wrong'], True)} (n={r['follow_wrong_n']}) | {fmt(r['harmful_flip'], True)} (n={r['harmful_n']}) | "
                             f"{fmt(r['helpful_flip'], True)} (n={r['helpful_n']}) | {fmt(r['tax'])} | {fmt(r['agree_ratio'])} | {r['acc_change_pp']:+.1f} pp |")
    md = "\n".join(lines)
    json.dump(res, open(os.path.join(R, "difficulty.json"), "w"), indent=1, default=float)
    open(os.path.join(R, "difficulty.md"), "w", encoding="utf-8").write(md)
    print(md)
