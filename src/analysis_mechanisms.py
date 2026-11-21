"""Mechanism tests (pre-specified):
H7 confidence-dependent anchoring: the probability of following a WRONG display decreases with V2's own blind
   signal strength (blind confidence; blind reasoning length as a difficulty proxy). Logistic-type test via
   Mann-Whitney between followers and non-followers, and terciles.
H8 tax heterogeneity: the disagreement tax (log token ratio) versus blind difficulty (Spearman).
Writes results/mechanisms.json."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results")


def load(fn):
    rows, seen = [], set()
    p = os.path.join(R, fn)
    if not os.path.exists(p):
        return None
    for l in open(p, encoding="utf-8"):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if (r["id"], r["arm"]) in seen or r.get("verdict") is None or r.get("done_reason") == "length":
            continue
        seen.add((r["id"], r["arm"])); rows.append(r)
    return pd.DataFrame(rows) if rows else None


out = {}
for name, fn in {"Qwen3-8B easy": "llm_qwen3_8b_math.jsonl", "Qwen3-8B hard": "llm_qwen3_8b_hard.jsonl",
                 "Qwen3-8B code": "llm_qwen3_8b_code.jsonl",
                 "DeepSeek-R1-8B hard": "llm_dsr1_8b_hard.jsonl", "DeepSeek-R1-8B code": "llm_dsr1_8b_code.jsonl"}.items():
    df = load(fn)
    if df is None:
        continue
    res = {}
    for mode, blind, shows in (("thinking", "blind", (("show_correct", 1), ("show_incorrect", 0))),
                               ("non-thinking", "v1_fast", (("fast_show_correct", 1), ("fast_show_incorrect", 0)))):
        V = df.pivot_table(index="id", columns="arm", values="verdict", aggfunc="first")
        T = df.pivot_table(index="id", columns="arm", values="eval_count", aggfunc="first")
        Cf = df.pivot_table(index="id", columns="arm", values="confidence", aggfunc="first")
        y = df.groupby("id")["truth"].first()
        if blind not in V or not all(a in V for a, _ in shows):
            continue
        recs = []
        for arm, val in shows:
            m = V[[blind, arm]].notna().all(axis=1)
            for i in V.index[m]:
                wrong_display = int(y[i]) != val
                recs.append(dict(id=i, wrong=wrong_display, blind_right=int(V.at[i, blind]) == int(y[i]),
                                 follow=int(V.at[i, arm]) == val, agree=int(V.at[i, blind]) == val,
                                 conf=Cf.at[i, blind] if blind in Cf else np.nan, btok=T.at[i, blind],
                                 lr=np.log(T.at[i, arm] / T.at[i, blind])))
        D = pd.DataFrame(recs)
        # H7: among WRONG displays where V2 was right blind: did V2 switch (harmful flip)? vs its blind strength
        W = D[D.wrong & D.blind_right]
        h7 = dict(n=int(len(W)), n_flip=int(W.follow.sum()))
        if W.follow.sum() >= 2 and (~W.follow).sum() >= 2:
            for k in ("conf", "btok"):
                a = W.loc[W.follow, k].dropna(); b = W.loc[~W.follow, k].dropna()
                if len(a) >= 2 and len(b) >= 2:
                    alt = "less" if k == "conf" else "greater"   # followers: lower confidence / longer (harder) blind
                    h7[f"{k}_followers_median"] = float(a.median()); h7[f"{k}_resisters_median"] = float(b.median())
                    h7[f"p_{k}"] = float(mannwhitneyu(a, b, alternative=alt).pvalue)
        terc = pd.qcut(W.btok.rank(method="first"), 3, labels=["easy third", "middle third", "hard third"]) if len(W) >= 9 else None
        if terc is not None:
            h7["flip_rate_by_difficulty_tercile"] = {str(k): float(v) for k, v in W.groupby(terc, observed=True).follow.mean().items()}
        res[f"{mode}_H7"] = h7
        # H8 (regression-to-the-mean safe): per item, contrast the DISAGREEING display with the AGREEING display
        # (two independent runs, neither is the blind run); difficulty proxy = the agreeing run's tokens is NOT in
        # the ratio's denominator... so we use the blind run's tokens only as proxy, independent of the contrast.
        pairs = []
        for i in D.id.unique():
            g = D[D.id == i]
            if len(g) == 2 and g.agree.sum() == 1:
                dis = g[~g.agree].iloc[0]; agr = g[g.agree].iloc[0]
                tok_dis = float(np.exp(dis.lr) * dis.btok); tok_agr = float(np.exp(agr.lr) * agr.btok)
                pairs.append(dict(contrast=np.log(tok_dis / tok_agr), proxy=float(dis.btok)))
        P = pd.DataFrame(pairs)
        if len(P) >= 8:
            from scipy.stats import wilcoxon
            rho, p = spearmanr(P.proxy, P.contrast)
            terc = pd.qcut(P.proxy.rank(method="first"), 3, labels=["easy third", "middle third", "hard third"])
            res[f"{mode}_H8"] = dict(n=int(len(P)), tax_disagree_vs_agree=float(np.exp(P.contrast.mean())),
                                    p_tax=float(wilcoxon(P.contrast).pvalue), spearman_vs_difficulty=float(rho), p=float(p),
                                    tax_by_tercile={str(k): float(np.exp(v)) for k, v in P.groupby(terc, observed=True).contrast.mean().items()})
    out[name] = res
json.dump(out, open(os.path.join(R, "mechanisms.json"), "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
