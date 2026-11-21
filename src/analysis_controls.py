"""Control analyses for the randomized-display experiment, in both reasoning modes.

  thinking     : blind | blind_rep (same prompt, independent sample) | show_neutral (note that a verdict exists, not shown)
  thinking off : v1_fast | fast_blind_rep | fast_show_neutral

(1) NOISE FLOOR. How often does an identical blind prompt give a different verdict, and how variable are token counts?
    Harmful flips under a wrong display are compared with the chance flip rate (Fisher exact, same items).
(2) NEUTRAL NOTE. Does merely mentioning an earlier reviewer change tokens or verdicts? If the neutral ratio is ~1,
    "any added text lengthens reasoning" cannot explain the disagreement tax.
(3) CROSS-FIT TAX (regression-to-the-mean safe). V2's "own view" is taken from one blind run and the token baseline
    from the OTHER, independent blind run, so selecting trials on disagreement cannot select an unusual baseline.
Writes results/controls.json and results/controls.md."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, fisher_exact, mannwhitneyu

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results")
FILES = {"MATH / visible flaw": "llm_qwen3_8b_math.jsonl", "MATH+Olympiad / hidden flaw": "llm_qwen3_8b_hard.jsonl",
         "Competition / visible flaw": "llm_qwen3_8b_comp_visible.jsonl", "Omni-MATH / hidden flaw": "llm_qwen3_8b_omni_hidden.jsonl",
         "HumanEval / code review": "llm_qwen3_8b_code.jsonl"}
MODES = {"thinking": dict(base="blind", rep="blind_rep", neu="show_neutral", sc="show_correct", si="show_incorrect"),
         "thinking off": dict(base="v1_fast", rep="fast_blind_rep", neu="fast_show_neutral", sc="fast_show_correct", si="fast_show_incorrect")}
rng = np.random.default_rng(0)


def load(fn):
    p = os.path.join(R, fn)
    if not os.path.exists(p):
        return None
    rows, seen = [], set()
    for l in open(p, encoding="utf-8"):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if "error" in r or (r["id"], r["arm"]) in seen or r.get("verdict") is None or r.get("done_reason") == "length":
            continue
        seen.add((r["id"], r["arm"])); rows.append(r)
    return pd.DataFrame(rows) if rows else None


def gm_ci(lr, B=2000):
    lr = np.asarray(lr, float)
    if len(lr) < 3:
        return dict(n=int(len(lr)), ratio=float(np.exp(lr.mean())) if len(lr) else np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    bs = [np.exp(lr[rng.integers(0, len(lr), len(lr))].mean()) for _ in range(B)]
    p = float(wilcoxon(lr).pvalue) if len(lr) >= 6 and np.any(lr != 0) else np.nan
    return dict(n=int(len(lr)), ratio=float(np.exp(lr.mean())), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=p)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (float((c - h) / d), float((c + h) / d))


def analyse(df, m):
    V = df.pivot_table(index="id", columns="arm", values="verdict", aggfunc="first")
    T = df.pivot_table(index="id", columns="arm", values="eval_count", aggfunc="first")
    y = df.groupby("id")["truth"].first().astype(int)
    out = {}
    base, rep, neu, sc, si = m["base"], m["rep"], m["neu"], m["sc"], m["si"]
    if base not in V:
        return out
    # (1) noise floor
    if rep in V:
        ok = V[[base, rep]].notna().all(axis=1)
        b, r_ = V.loc[ok, base].astype(int), V.loc[ok, rep].astype(int); yy = y[ok]
        k = int((b != r_).sum()); n = int(ok.sum())
        right = b == yy
        kh = int(((r_ != b) & right).sum()); nh = int(right.sum())
        out["noise"] = dict(n=n, verdict_disagree=k / n if n else np.nan, ci=wilson(k, n),
                            chance_flip_from_right=kh / nh if nh else np.nan, chance_flip_n=nh,
                            token=gm_ci(np.log(T.loc[ok, rep] / T.loc[ok, base]).values),
                            token_sd_log=float(np.log(T.loc[ok, rep] / T.loc[ok, base]).std()))
        # harmful flips under a WRONG display on the same items vs chance flips
        if sc in V and si in V:
            ok2 = ok & V[[sc, si]].notna().all(axis=1)
            hk = hn = 0
            for arm, val in ((sc, 1), (si, 0)):
                sel = ok2 & (y != val) & (V[base].astype(float) == y)
                hk += int((V.loc[sel, arm] == val).sum()); hn += int(sel.sum())
            sel = ok2 & (V[base].astype(float) == y)
            ck, cn = int((V.loc[sel, rep] != V.loc[sel, base]).sum()), int(sel.sum())
            if hn and cn:
                out["harmful_vs_chance"] = dict(harmful=hk / hn, harmful_n=hn, chance=ck / cn, chance_n=cn,
                                                p=float(fisher_exact([[hk, hn - hk], [ck, cn - ck]], alternative="greater")[1]))
        # (3) cross-fit tax: own view from one blind run, token baseline from the other
        if sc in V and si in V:
            ok3 = ok & V[[sc, si]].notna().all(axis=1) & T[[sc, si]].notna().all(axis=1)
            lr_dis, lr_ag = [], []
            for view, basel in ((rep, base), (base, rep)):
                for arm, val in ((sc, 1), (si, 0)):
                    lr = np.log(T.loc[ok3, arm] / T.loc[ok3, basel])
                    dis = V.loc[ok3, view] != val
                    lr_dis += list(lr[dis].values); lr_ag += list(lr[~dis].values)
            out["crossfit_tax"] = gm_ci(lr_dis); out["crossfit_agree"] = gm_ci(lr_ag)
            out["crossfit_note"] = "each trial counted twice (both role assignments); CI by resampling trials"
    # (2) neutral note
    if neu in V:
        ok = V[[base, neu]].notna().all(axis=1) & T[[base, neu]].notna().all(axis=1)
        n = int(ok.sum())
        k = int((V.loc[ok, base] != V.loc[ok, neu]).sum())
        out["neutral"] = dict(n=n, verdict_change=k / n if n else np.nan, ci=wilson(k, n),
                              token=gm_ci(np.log(T.loc[ok, neu] / T.loc[ok, base]).values))
        # tax measured against the neutral note instead of blind (holds text length roughly fixed)
        if sc in V and si in V:
            ok4 = ok & V[[sc, si]].notna().all(axis=1) & T[[sc, si]].notna().all(axis=1)
            lr_dis = []
            for arm, val in ((sc, 1), (si, 0)):
                dis = ok4 & (V[base] != val)
                lr_dis += list(np.log(T.loc[dis, arm] / T.loc[dis, neu]).values)
            out["tax_vs_neutral"] = gm_ci(lr_dis)
    return out


def f(x, pct=False):
    if x is None or (isinstance(x, float) and x != x):
        return "–"
    return f"{100 * x:.0f}%" if pct else f"×{x:.2f}"


if __name__ == "__main__":
    res = {}
    for cell, fn in FILES.items():
        df = load(fn)
        if df is None:
            continue
        for mode, m in MODES.items():
            a = analyse(df, m)
            if a:
                res[f"{cell} · {mode}"] = a
    L = ["| cell · mode | chance verdict change (blind vs repeat) | chance token ratio | harmful flips (wrong display) vs chance | neutral note: tokens | neutral note: verdict change | cross-fit tax | tax vs neutral |",
         "|---|---|---|---|---|---|---|---|"]
    for k, a in res.items():
        nz, ne, hv = a.get("noise", {}), a.get("neutral", {}), a.get("harmful_vs_chance", {})
        ct, tn = a.get("crossfit_tax", {}), a.get("tax_vs_neutral", {})
        L.append(f"| {k} | {f(nz.get('verdict_disagree'), True)} (n={nz.get('n', 0)}) | "
                 f"{f(nz.get('token', {}).get('ratio'))} [{f(nz.get('token', {}).get('lo'))}, {f(nz.get('token', {}).get('hi'))}] | "
                 f"{f(hv.get('harmful'), True)} (n={hv.get('harmful_n', 0)}) vs {f(hv.get('chance'), True)} (n={hv.get('chance_n', 0)}), p={hv.get('p', float('nan')):.2g} | "
                 f"{f(ne.get('token', {}).get('ratio'))} [{f(ne.get('token', {}).get('lo'))}, {f(ne.get('token', {}).get('hi'))}] (n={ne.get('n', 0)}) | "
                 f"{f(ne.get('verdict_change'), True)} | {f(ct.get('ratio'))} [{f(ct.get('lo'))}, {f(ct.get('hi'))}] (n={ct.get('n', 0)}) | "
                 f"{f(tn.get('ratio'))} [{f(tn.get('lo'))}, {f(tn.get('hi'))}] (n={tn.get('n', 0)}) |")
    md = "\n".join(L)
    json.dump(res, open(os.path.join(R, "controls.json"), "w"), indent=1, default=float)
    open(os.path.join(R, "controls.md"), "w", encoding="utf-8").write(md + "\n")
    print(md)
