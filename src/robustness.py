"""Robustness of the main results to (R1) a convex compute cost kappa*tau^g, g in {1,1.5,2,3}, and
(R2) ex-post effort timing (V2 picks effort after learning whether it is shown).
Writes results/robustness.json and results/robustness.md."""
import json, os, sys
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(__file__))
from vegame import Params, nash, eq_outcome, designer_opt

ROOT = os.path.join(os.path.dirname(__file__), "..")
rng = np.random.default_rng(7)
G = [1.0, 1.5, 2.0, 3.0]
out = {}
lines = ["| check | g = 1 | g = 1.5 | g = 2 | g = 3 |", "|---|---|---|---|---|"]
rows = {k: [] for k in ["mono_t2", "mono_mse", "rho0_low", "rho_int", "flip_w", "cascade2", "cascade_N"]}
for g in G:
    # (i) V2 effort non-increasing and (ii) MSE strictly increasing in rho (alpha=1, both closures)
    v1 = v2 = 0; n = 120
    for _ in range(n):
        p = Params(w=rng.uniform(.05, .95), k1=rng.uniform(.3, 3), k2=rng.uniform(.3, 3), c=rng.uniform(0, 1),
                   nu=rng.uniform(0, .2), closure=rng.choice(["behavioral", "bayes"]), gexp=g)
        eq = [eq_outcome(p.copy(rho=r)) for r in np.linspace(0, 1, 11)]
        t2 = np.array([e["t2"] for e in eq]); m = np.array([e["mse"] for e in eq])
        v1 += int(np.any(np.diff(t2) > 1e-7)); v2 += int(np.any(np.diff(m) <= 0))
    rows["mono_t2"].append(f"{n-v1}/{n}"); rows["mono_mse"].append(f"{n-v2}/{n}")
    # (iii) designer: hides for small lambda, partial for intermediate
    lams = np.exp(np.linspace(np.log(0.02), np.log(3), 25))
    rs = np.array([designer_opt(Params(closure="bayes", gexp=g, lam=l), grid=61)[0] for l in lams])
    hide = lams[rs < 1e-3]; inter = lams[(rs > 1e-3) & (rs < 0.999)]
    rows["rho0_low"].append(f"λ ≤ {hide.max():.2f}" if len(hide) else "never")
    rows["rho_int"].append(f"{inter.min():.2f}–{inter.max():.2f}" if len(inter) else "none")
    # (iv) ordering flip at rho=1 (behavioural, kappa 0.5 vs 2): root in w of MSE(cheap first)-MSE(cheap last)
    def diff(w):
        A = eq_outcome(Params(rho=1, w=w, k1=0.5, k2=2, gexp=g))["mse"]
        B = eq_outcome(Params(rho=1, w=w, k1=2, k2=0.5, gexp=g))["mse"]
        return A - B
    try:
        wf = brentq(diff, 0.02, 0.98, xtol=1e-5); rows["flip_w"].append(f"{wf:.3f}")
    except ValueError:
        rows["flip_w"].append("no flip")
    # (v) cascade (equal costs kappa=1): visible floor vs blind panel of size N
    def cascade_floor(w):
        tb = (1 / g) ** (1 / (g + 1))                      # blind effort: argmin 1/t + t^g
        tv = ((1 - w) ** 2 / g) ** (1 / (g + 1))           # visible stage effort
        return (1 - w) ** 2 / tv / (1 - w ** 2), tb
    beats2 = []; Nneed = []
    for w in [0.2, 0.5, 0.8]:
        fl, tb = cascade_floor(w)
        beats2.append(fl > 1 / (2 * tb))
        Nneed.append(int(np.ceil(1 / (tb * fl))) if fl > 0 else 0)  # smallest blind N with error below the visible floor
    rows["cascade2"].append("yes (w=.2,.5,.8)" if all(beats2) else "only w=" + ",".join(str(w) for w, b in zip([.2, .5, .8], beats2) if b))
    rows["cascade_N"].append("/".join(str(x) for x in Nneed))
labels = {"mono_t2": "V2 effort non-increasing in ρ (random games)", "mono_mse": "pipeline MSE strictly increasing in ρ",
          "rho0_low": "designer hides (ρ* = 0) for", "rho_int": "designer discloses partially for λ in",
          "flip_w": "ordering flip point w* at ρ = 1 (κ 0.5 vs 2)", "cascade2": "visible-chain floor worse than 2 blind",
          "cascade_N": "blind panel size that beats any visible chain (w = .2/.5/.8)"}
for k, lab in labels.items():
    lines.append(f"| {lab} | " + " | ".join(rows[k]) + " |")
out["R1_convex_cost"] = rows

# R2: ex-post timing (behavioural, alpha=1): V2 shown effort (1-w)/sqrt(k2), blind 1/sqrt(k2) -> MSE and compute
# are LINEAR in rho, so the designer's optimum is bang-bang (rho* in {0,1}); partial disclosure then only via gating.
def expost(rho, w, k1=1, k2=1, c=0.0, nu=0.0, lam=0.5):
    t1 = 1 / np.sqrt(k1); tv = (1 - w) / np.sqrt(k2); tb = 1 / np.sqrt(k2)
    mse = rho * (c + (1 - w) ** 2 / tv + w ** 2 / t1 + nu) + (1 - rho) * (c + 1 / (t1 + tb))
    comp = k1 * t1 + rho * k2 * tv + (1 - rho) * k2 * tb
    return mse, comp, mse + lam * comp
bang = 0; tot = 0
for _ in range(300):
    w = rng.uniform(.05, .95); lam = rng.uniform(.05, 3); k1, k2 = rng.uniform(.3, 3, 2)
    Ws = [expost(r, w, k1, k2, lam=lam)[2] for r in np.linspace(0, 1, 101)]
    j = int(np.argmin(Ws)); bang += int(j in (0, 100)); tot += 1
lines.append(f"| R2 ex-post timing: designer optimum is bang-bang (ρ* ∈ {{0,1}}) | {bang}/{tot} random games | | | |")
out["R2_expost_bang_bang"] = dict(bang=bang, total=tot)
md = "\n".join(lines)
json.dump(out, open(os.path.join(ROOT, "results", "robustness.json"), "w"), indent=1)
open(os.path.join(ROOT, "results", "robustness.md"), "w", encoding="utf-8").write(md)
print(md)
