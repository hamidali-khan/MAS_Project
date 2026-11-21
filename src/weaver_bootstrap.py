"""Problem-level bootstrap CIs for the Weaver real-judge statistics (resample the 500 PROBLEMS, keep all
100 candidates of each): mean error phi, n_eff, within-problem phi, P(b wrong | a wrong), lift, share of a
2nd judge's gain erased by overlap, and best-panel values by size (real vs independence counterfactual)."""
import json, os, itertools
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
df = pd.read_parquet(os.path.join(ROOT, "data", "weaver_math500_llama70b.parquet"))
JUD = [c for c in df.columns if c.endswith("_verdicts")]
Y = [np.asarray(a, bool) for a in df["answer_correct"]]
VV = [np.stack([np.asarray(df[j].iloc[p], float) for j in JUD]) for p in range(len(df))]
P = len(df); J = len(JUD)
rng = np.random.default_rng(1)


def stats(idx):
    y = np.concatenate([Y[p] for p in idx]); V = np.concatenate([VV[p] for p in idx], axis=1)
    prob = np.concatenate([np.full(len(Y[p]), k) for k, p in enumerate(idx)])
    ok = np.all(np.isfinite(V), 0); y, V, prob = y[ok], V[:, ok].astype(int), prob[ok]
    E = (V != y[None]).astype(float)
    C = np.corrcoef(E); off = ~np.eye(J, dtype=bool)
    phi = np.nanmean(C[off])
    # within-problem
    Ed = E.copy()
    for k in np.unique(prob):
        m = prob == k
        Ed[:, m] -= Ed[:, m].mean(1, keepdims=True)
    Cw = np.corrcoef(Ed); phiw = np.nanmean(Cw[off])
    cond = np.mean([(E[a] * E[b]).sum() / max(E[a].sum(), 1) for a in range(J) for b in range(J) if a != b])
    lift = np.mean([(E[a] * E[b]).mean() / max(E[a].mean() * E[b].mean(), 1e-12) for a in range(J) for b in range(J) if a != b])
    # pair gains (balanced accuracy, problem-level half split), real vs independence counterfactual
    half = rng.permutation(len(idx))[: len(idx) // 2]
    tr = np.isin(prob, half); te = ~tr
    def rule(cols, Vm):
        code = np.zeros(Vm.shape[1], int)
        for j in cols:
            code = code * 2 + Vm[j]
        K = 2 ** len(cols)
        p1 = np.bincount(code[tr & y], minlength=K) / max((tr & y).sum(), 1)
        p0 = np.bincount(code[tr & ~y], minlength=K) / max((tr & ~y).sum(), 1)
        d = (p1 > p0).astype(int)[code[te]]
        return 0.5 * (d[y[te]].mean() + (1 - d[~y[te]]).mean())
    Vi = V.copy()
    for j in range(J):
        for cls in (True, False):
            ii = np.where(y == cls)[0]; Vi[j, ii] = V[j, rng.permutation(ii)]
    g_real, g_ind = [], []
    for a, b in itertools.combinations(range(J), 2):
        single = max(rule([a], V), rule([b], V))
        g_real.append(rule([a, b], V) - single); g_ind.append(rule([a, b], Vi) - single)
    erased = 1 - np.mean(g_real) / np.mean(g_ind)
    best_real = {k: max(rule(list(S), V) for S in itertools.combinations(range(J), k)) for k in (1, 2, 3, 8)}
    best_ind = {k: max(rule(list(S), Vi) for S in itertools.combinations(range(J), k)) for k in (1, 2, 3, 8)}
    return dict(phi=phi, n_eff=J / (1 + (J - 1) * phi), phi_within=phiw, cond_wrong=cond, lift=lift, erased=erased,
                v3_real=best_real[3], v8_real=best_real[8], v8_indep=best_ind[8],
                saturation_gain_3to8=best_real[8] - best_real[3], indep_gain_3to8=best_ind[8] - best_ind[3])


full = stats(np.arange(P))
B = 200
boots = [stats(rng.integers(0, P, P)) for _ in range(B)]
out = {}
for k in full:
    vals = np.array([b[k] for b in boots])
    out[k] = dict(est=float(full[k]), lo=float(np.percentile(vals, 2.5)), hi=float(np.percentile(vals, 97.5)))
json.dump(out, open(os.path.join(ROOT, "results", "weaver_bootstrap.json"), "w"), indent=1)
for k, v in out.items():
    print(f"{k:22s} {v['est']:.4f}  [{v['lo']:.4f}, {v['hi']:.4f}]")
