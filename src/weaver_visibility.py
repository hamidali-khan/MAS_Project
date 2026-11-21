"""Counterfactual visibility on REAL judge pairs (Weaver MATH500): V2 = judge b sees judge a's verdict and,
when they disagree, adopts it w.p. f_right (a right) / f_wrong (a wrong). Compares with V2 alone and with
the best blind 2-verdict rule (balanced accuracy, problem-level split)."""
import json, os
import numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(__file__), "..")
df = pd.read_parquet(os.path.join(ROOT, "data", "weaver_math500_llama70b.parquet"))
J = [c for c in df.columns if c.endswith("_verdicts")]
names = ["R1-Llama70B", "R1-Qwen32B", "Llama3.3-70B", "Qwen2.5-72B", "Mixtral-8x22B", "Llama3.1-405B", "WizardLM2-8x22B", "Sky-T1-32B"]
y = np.concatenate([np.asarray(a, bool) for a in df["answer_correct"]])
V = np.stack([np.concatenate([np.asarray(a, float) for a in df[j]]) for j in J]); ok = np.all(np.isfinite(V), 0)
V, y = V[:, ok].astype(int), y[ok]
def bal(v): return 0.5 * (v[y].mean() + (1 - v[~y]).mean())
rng = np.random.default_rng(0)
res = {}
for (fr, fw, lab) in [(0.45, 0.15, "easy-item anchoring (f_right .45, f_wrong .15)"), (0.45, 0.35, "hard-item anchoring (f_right .45, f_wrong .35)"),
                      (0.6, 0.6, "symmetric strong deference (.6/.6)")]:
    rows = []
    for a in range(8):
        for b in range(8):
            if a == b: continue
            dis = V[a] != V[b]; ar = V[a] == y
            # expected balanced accuracy of shown V2: switch w.p. f on disagreements
            pswitch = np.where(dis, np.where(ar, fr, fw), 0.0)
            # expected verdict = mixture -> expected per-class accuracy
            exp_right = np.where(dis, pswitch * (V[a] == y) + (1 - pswitch) * (V[b] == y), V[b] == y)
            ba = 0.5 * (exp_right[y].mean() + exp_right[~y].mean())
            rows.append(dict(v1=names[a], v2=names[b], shown=ba, v2_alone=bal(V[b]), v1_alone=bal(V[a])))
    t = pd.DataFrame(rows)
    t["gain_vs_v2"] = t.shown - t.v2_alone
    t["v1_stronger"] = t.v1_alone > t.v2_alone
    res[lab] = dict(share_helps=float((t.gain_vs_v2 > 0).mean()),
                    share_helps_when_v1_stronger=float((t[t.v1_stronger].gain_vs_v2 > 0).mean()),
                    share_helps_when_v1_weaker=float((t[~t.v1_stronger].gain_vs_v2 > 0).mean()),
                    mean_gain_pp=float(t.gain_vs_v2.mean() * 100),
                    best_order_is_stronger_first=float(np.mean([
                        (t[(t.v1 == r.v1) & (t.v2 == r.v2)].shown.values[0] >= t[(t.v1 == r.v2) & (t.v2 == r.v1)].shown.values[0]) == (r.v1_alone >= r.v2_alone)
                        for r in t.itertuples()])))
json.dump(res, open(os.path.join(ROOT, "results", "weaver_visibility.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
