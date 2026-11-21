"""Cooperative layer: the verifier-panel formation game on real judge data (Weaver MATH500).
Players: the 8 LLM judges. Coalition value v(S) = balanced accuracy of the best decision rule on the
verdict pattern of S (lookup-table likelihood-ratio rule, fit on half of the PROBLEMS, evaluated on
the other half), with v(empty) = 0.5 (chance). We compute exact Shapley values (credit / cost-sharing
rule) on the real data and on an independence counterfactual (each judge's verdicts permuted within
truth class: same TPR/TNR, no shared blind spots). Output: results/shapley.json"""
import itertools, json, math, os
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
df = pd.read_parquet(os.path.join(ROOT, "data", "weaver_math500_llama70b.parquet"))
JUDGES = [c for c in df.columns if c.endswith("_verdicts")]
SHORT = ["R1-Llama70B", "R1-Qwen32B", "Llama3.3-70B", "Qwen2.5-72B", "Mixtral-8x22B", "Llama3.1-405B",
         "WizardLM2-8x22B", "Sky-T1-32B"]
y = np.concatenate([np.asarray(a, bool) for a in df["answer_correct"]])
prob = np.repeat(np.arange(len(df)), [len(a) for a in df["answer_correct"]])
V = np.stack([np.concatenate([np.asarray(a, float) for a in df[j]]) for j in JUDGES])
ok = np.all(np.isfinite(V), axis=0)
V, y, prob = V[:, ok].astype(int), y[ok], prob[ok]
J = V.shape[0]
rng = np.random.default_rng(0)
train_probs = rng.permutation(len(df))[: len(df) // 2]
tr = np.isin(prob, train_probs); te = ~tr


def value(Vm, S):
    if not S:
        return 0.5
    code = np.zeros(Vm.shape[1], int)
    for j in S:
        code = code * 2 + Vm[j]
    K = 2 ** len(S)
    p1 = np.bincount(code[tr & y], minlength=K) / max((tr & y).sum(), 1)
    p0 = np.bincount(code[tr & ~y], minlength=K) / max((tr & ~y).sum(), 1)
    dec = (p1 + 1e-9 > p0 + 1e-9).astype(int)
    d = dec[code[te]]
    return 0.5 * (d[y[te]].mean() + (1 - d[~y[te]]).mean())


def shapley(Vm):
    vals = {}
    for r in range(J + 1):
        for S in itertools.combinations(range(J), r):
            vals[S] = value(Vm, S)
    phi = np.zeros(J)
    for i in range(J):
        others = [j for j in range(J) if j != i]
        for r in range(J):
            for S in itertools.combinations(others, r):
                wgt = math.factorial(r) * math.factorial(J - r - 1) / math.factorial(J)
                Si = tuple(sorted(S + (i,)))
                phi[i] += wgt * (vals[Si] - vals[S])
    return phi, vals


V_ind = V.copy()
for j in range(J):
    for cls in (True, False):
        idx = np.where(y == cls)[0]
        V_ind[j, idx] = V[j, rng.permutation(idx)]

phi_real, vals_real = shapley(V)
phi_ind, vals_ind = shapley(V_ind)
best_single = max(vals_real[(j,)] for j in range(J))
res = dict(names=SHORT, shapley_real=phi_real.tolist(), shapley_indep=phi_ind.tolist(),
           v_grand_real=vals_real[tuple(range(J))], v_grand_indep=vals_ind[tuple(range(J))],
           v_single={SHORT[j]: vals_real[(j,)] for j in range(J)},
           best_single=best_single,
           v_by_size_real={r: float(np.mean([v for S, v in vals_real.items() if len(S) == r])) for r in range(J + 1)},
           v_by_size_indep={r: float(np.mean([v for S, v in vals_ind.items() if len(S) == r])) for r in range(J + 1)},
           best_by_size_real={r: float(max(v for S, v in vals_real.items() if len(S) == r)) for r in range(J + 1)},
           best_by_size_indep={r: float(max(v for S, v in vals_ind.items() if len(S) == r)) for r in range(J + 1)})
best3 = max((v, S) for S, v in vals_real.items() if len(S) == 3)
res["best_triple"] = dict(value=best3[0], members=[SHORT[j] for j in best3[1]])
json.dump(res, open(os.path.join(ROOT, "results", "shapley.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("v_by_size_real", "v_by_size_indep")}, indent=1))
print("best by size real :", {k: round(v, 3) for k, v in res["best_by_size_real"].items()})
print("best by size indep:", {k: round(v, 3) for k, v in res["best_by_size_indep"].items()})
