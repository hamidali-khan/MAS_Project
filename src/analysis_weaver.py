"""Real-data calibration from Weaver MATH500 (hazyresearch/MATH500_with_Llama_3.1_70B_Instruct_v1):
500 MATH problems x 100 Llama-3.1-70B candidate solutions, 8 LLM judges' binary verdicts, ground truth.
Measures (i) per-judge TPR/TNR, (ii) error overlap between judges (phi, lift, latent correlation),
(iii) effective number of independent judges, (iv) value of a 2nd blind judge vs an independent
counterfactual, (v) counterfactual visible pipelines where V2 adopts V1's verdict with prob f
when they disagree."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import multivariate_normal, norm
from scipy.optimize import brentq

ROOT = os.path.join(os.path.dirname(__file__), "..")
df = pd.read_parquet(os.path.join(ROOT, "data", "weaver_math500_llama70b.parquet"))
JUDGES = [c for c in df.columns if c.endswith("_verdicts")]
SHORT = {"DeepSeekLlama70B_verdicts": "R1-Llama70B", "DeepSeekQwen32B_verdicts": "R1-Qwen32B",
         "Llama-3.3-70B-Instruct_verdicts": "Llama3.3-70B", "Qwen/Qwen2.5-72B-Instruct_verdicts": "Qwen2.5-72B",
         "Mixtral-8x22B-Instruct-v0.1_verdicts": "Mixtral-8x22B",
         "Meta-Llama-3.1-405B-Instruct-quantized.w8a16_verdicts": "Llama3.1-405B",
         "WizardLM-2-8x22B_verdicts": "WizardLM2-8x22B", "SkyT1_verdicts": "Sky-T1-32B"}
y = np.concatenate([np.asarray(a, bool) for a in df["answer_correct"]])
prob = np.repeat(np.arange(len(df)), [len(a) for a in df["answer_correct"]])
V = np.stack([np.concatenate([np.asarray(a, float) for a in df[j]]) for j in JUDGES])  # J x n
ok = np.all(np.isfinite(V), axis=0) & np.all((V == 0) | (V == 1), axis=0)
V, y, prob = V[:, ok].astype(int), y[ok], prob[ok]
J, n = V.shape
names = [SHORT.get(j, j) for j in JUDGES]
E = (V != y[None, :]).astype(int)   # error indicators

res = {"n_samples": int(n), "base_rate_correct": float(y.mean()), "judges": {}}
for j in range(J):
    res["judges"][names[j]] = dict(acc=float(1 - E[j].mean()), tpr=float(V[j][y].mean()),
                                   tnr=float(1 - V[j][~y].mean()))

def phi(a, b):
    return float(np.corrcoef(a, b)[0, 1])

PHI = np.eye(J); LIFT = np.ones((J, J)); CONDW = np.eye(J)
for a in range(J):
    for b in range(J):
        if a != b:
            PHI[a, b] = phi(E[a], E[b])
            LIFT[a, b] = (E[a] & E[b]).mean() / (E[a].mean() * E[b].mean())
            CONDW[a, b] = (E[a] & E[b]).sum() / E[a].sum()     # P(b wrong | a wrong)

# latent (tetrachoric) correlation of judges' evidence, within each truth class
def tetra(a, b):
    pa, pb, pab = a.mean(), b.mean(), (a & b).mean()
    if min(pa, pb) < 1e-3 or max(pa, pb) > 1 - 1e-3:
        return np.nan
    ta, tb = norm.ppf(1 - pa), norm.ppf(1 - pb)
    f = lambda r: (1 - norm.cdf(ta) - norm.cdf(tb) +
                   multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([ta, tb])) - pab
    try:
        return brentq(f, -0.99, 0.99)
    except ValueError:
        return np.nan

TET = np.full((J, J), np.nan)
for a in range(J):
    for b in range(a + 1, J):
        r_pos = tetra(V[a][y] == 1, V[b][y] == 1)
        r_neg = tetra(V[a][~y] == 1, V[b][~y] == 1)
        TET[a, b] = TET[b, a] = np.nanmean([r_pos, r_neg])
off = ~np.eye(J, dtype=bool)
mean_phi = float(np.nanmean(PHI[off]))
res.update(mean_phi=mean_phi, mean_lift=float(np.nanmean(LIFT[off])),
           mean_cond_wrong=float(np.nanmean(CONDW[off])), mean_latent_r=float(np.nanmean(TET[off])),
           n_eff=float(J / (1 + (J - 1) * mean_phi)))
# within-problem (difficulty-demeaned) phi: is overlap just item difficulty?
Ed = E - np.array([pd.Series(E[j]).groupby(prob).transform("mean").values for j in range(J)])
PHIW = np.eye(J)
for a in range(J):
    for b in range(J):
        if a != b:
            PHIW[a, b] = float(np.corrcoef(Ed[a], Ed[b])[0, 1])
res["mean_phi_within_problem"] = float(np.nanmean(PHIW[off]))

# value of a second blind judge: best 2-verdict rule (Bayes lookup on 4 cells, fitted on half,
# evaluated on other half) vs the best single judge; and vs an independence counterfactual
rng = np.random.default_rng(0)
train_probs = rng.permutation(len(df))[: len(df) // 2]
split = np.isin(prob, train_probs)   # problem-level split (no leakage across candidates of one problem)
def best_rule_acc(va, vb, yy, tr, te):
    """balanced accuracy of the best 2-verdict decision rule (likelihood-ratio test on the 4 cells,
    fitted on the train half, evaluated on the test half)"""
    cell = va * 2 + vb
    dec = np.zeros(4, int)
    for k in range(4):
        p1 = np.mean(cell[tr & yy] == k) + 1e-9
        p0 = np.mean(cell[tr & ~yy] == k) + 1e-9
        dec[k] = int(p1 > p0)
    d = dec[cell[te]]
    return float(0.5 * (d[yy[te]].mean() + (1 - d[~yy[te]]).mean()))

def bal(v, yy):
    return float(0.5 * (v[yy].mean() + (1 - v[~yy]).mean()))

pairs = []
for a in range(J):
    for b in range(J):
        if a >= b:
            continue
        real = best_rule_acc(V[a], V[b], y, split, ~split)
        single = max(bal(V[a][~split], y[~split]), bal(V[b][~split], y[~split]))
        # independence counterfactual: permute b's verdicts within truth class (keeps TPR/TNR)
        vb_ind = V[b].copy()
        for cls in (True, False):
            idx = np.where(y == cls)[0]
            vb_ind[idx] = V[b][rng.permutation(idx)]
        indep = best_rule_acc(V[a], vb_ind, y, split, ~split)
        pairs.append(dict(a=names[a], b=names[b], single=single, pair_real=real, pair_indep=indep,
                          phi=PHI[a, b]))
pairs = pd.DataFrame(pairs)
res["pair_gain_real_mean"] = float((pairs.pair_real - pairs.single).mean())
res["pair_gain_indep_mean"] = float((pairs.pair_indep - pairs.single).mean())
res["overlap_erases_share"] = float(1 - res["pair_gain_real_mean"] / res["pair_gain_indep_mean"])

# counterfactual visible pipeline: V2 = b; when b's blind verdict disagrees with V1 = a, b adopts a's
# verdict with prob f_wrong (if a is wrong) / f_right (if a is right)
def visible_acc(a, b, f_right, f_wrong):
    dis = V[a] != V[b]
    a_right = V[a] == y
    acc_b = 1 - E[b].mean()
    gain = f_right * np.mean(dis & a_right) - f_wrong * np.mean(dis & ~a_right)
    return acc_b + gain

pairs_dir = []
for a in range(J):
    for b in range(J):
        if a == b:
            continue
        pairs_dir.append(dict(v1=names[a], v2=names[b], acc_v1=1 - E[a].mean(), acc_v2=1 - E[b].mean(),
                              p_dis_v1right=float(np.mean((V[a] != V[b]) & (V[a] == y))),
                              p_dis_v1wrong=float(np.mean((V[a] != V[b]) & (V[a] != y)))))
pairs_dir = pd.DataFrame(pairs_dir)

os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, "results", "weaver_summary.json"), "w"), indent=1)
pairs.to_csv(os.path.join(ROOT, "results", "weaver_pairs.csv"), index=False)
pairs_dir.to_csv(os.path.join(ROOT, "results", "weaver_pairs_directed.csv"), index=False)
np.savez(os.path.join(ROOT, "results", "weaver_mats.npz"), PHI=PHI, LIFT=LIFT, CONDW=CONDW, TET=TET,
         PHIW=PHIW, names=np.array(names))
print(json.dumps(res, indent=1))
print(pairs.sort_values("phi").to_string())
