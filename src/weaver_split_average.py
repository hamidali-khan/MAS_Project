"""Stable point estimates for split-dependent Weaver quantities: average over 30 random PROBLEM-level splits."""
import itertools, json, os
import numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(__file__), "..")
df = pd.read_parquet(os.path.join(ROOT, "data", "weaver_math500_llama70b.parquet"))
JUD = [c for c in df.columns if c.endswith("_verdicts")]
y = np.concatenate([np.asarray(a, bool) for a in df["answer_correct"]])
prob = np.repeat(np.arange(len(df)), [len(a) for a in df["answer_correct"]])
V = np.stack([np.concatenate([np.asarray(a, float) for a in df[j]]) for j in JUD]); ok = np.all(np.isfinite(V), 0)
V, y, prob = V[:, ok].astype(int), y[ok], prob[ok]
J = len(JUD)

def rule(cols, Vm, tr, te):
    code = np.zeros(Vm.shape[1], int)
    for j in cols:
        code = code * 2 + Vm[j]
    K = 2 ** len(cols)
    p1 = np.bincount(code[tr & y], minlength=K) / max((tr & y).sum(), 1)
    p0 = np.bincount(code[tr & ~y], minlength=K) / max((tr & ~y).sum(), 1)
    d = (p1 > p0).astype(int)[code[te]]
    return 0.5 * (d[y[te]].mean() + (1 - d[~y[te]]).mean())

res = {"erased": [], "gain_real": [], "gain_indep": [], "v3": [], "v8": [], "v8_ind": [], "v1": []}
for s in range(30):
    rng = np.random.default_rng(100 + s)
    tr = np.isin(prob, rng.permutation(len(df))[: len(df) // 2]); te = ~tr
    Vi = V.copy()
    for j in range(J):
        for cls in (True, False):
            ii = np.where(y == cls)[0]; Vi[j, ii] = V[j, rng.permutation(ii)]
    gr, gi = [], []
    for a, b in itertools.combinations(range(J), 2):
        single = max(rule([a], V, tr, te), rule([b], V, tr, te))
        gr.append(rule([a, b], V, tr, te) - single); gi.append(rule([a, b], Vi, tr, te) - single)
    res["gain_real"].append(np.mean(gr)); res["gain_indep"].append(np.mean(gi)); res["erased"].append(1 - np.mean(gr) / np.mean(gi))
    res["v1"].append(max(rule([j], V, tr, te) for j in range(J)))
    res["v3"].append(max(rule(list(S), V, tr, te) for S in itertools.combinations(range(J), 3)))
    res["v8"].append(rule(list(range(J)), V, tr, te)); res["v8_ind"].append(rule(list(range(J)), Vi, tr, te))
out = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v))) for k, v in res.items()}
json.dump(out, open(os.path.join(ROOT, "results", "weaver_split_average.json"), "w"), indent=1)
for k, v in out.items():
    print(f"{k:12s} mean {v['mean']:.4f}  sd {v['sd']:.4f}")
