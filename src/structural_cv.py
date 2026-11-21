"""Out-of-sample model comparison for the anchor-or-audit model, replacing the heuristic penalty (loss + 0.1 k) of
structural_checks.py. Repeated stratified K-fold over ITEMS: each variant is fitted to the moments of the training items
(warm-started at its full-data fit) and scored by the same weighted moment loss on the held-out items' moments. Extra
parameters only help if they predict items the fit never saw, so no penalty constant is needed.
Variants: anchor-only, audit-only, anchor+audit, drift-bias (structural_checks.VARIANTS) and copy-mixture.
Usage: python structural_cv.py [K] [repeats]   ->  results/structural_cv_cells.json, results/structural_cv_cells.md"""
import json, os, sys
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(__file__))
from structural import CELLS, load, moments, data_moments
from structural_checks import VARIANTS, fit_variant, loss, loss_mix, fit_mix

try:                                    # stay out of the way of the experiment runner
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
except Exception:
    pass

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results")
FAM = ("anchor-only", "audit-only", "anchor+audit")
DISCOVERY = ("MATH / visible", "MATH / hidden", "OlympiadBench / hidden", "HumanEval / code")


def fit_all(m, nbc, warm=None, n_random=24):
    """All five variants, with nesting-consistent starts: anchor+audit also starts from the anchor-only and audit-only
    fits, copy-mixture from audit-only (its pi = 0 special case). warm: full-data fits used as extra starts in folds."""
    xs = {}
    for v in VARIANTS:
        extra = ([xs[u] for u in ("anchor-only", "audit-only")] if v == "anchor+audit" else [])
        xs[v] = fit_variant(m, nbc, v, start=None if warm is None else warm[v], extra_starts=extra, n_random=n_random)[0]
    au = xs["audit-only"]
    extra = [(au[0], au[1], au[2], au[3], au[5], 0.02, 0.3)] + ([] if warm is None else [warm["copy-mixture"]])
    xs["copy-mixture"] = fit_mix(m, nbc, extra_starts=extra, n_random=n_random)[0]
    return xs


def raw_loss(mp, m, nbc):
    """Model-free noise floor: predict the held-out moments by the training items' raw moments."""
    e = 0.0
    for yy in (0, 1):
        w = nbc[yy]
        e += w * 4 * (mp[("blind", yy)] - m[("blind", yy)]) ** 2
        for d in (1, 0):
            e += w * 4 * (mp[(d, yy)][0] - m[(d, yy)][0]) ** 2
            e += w * (np.log(max(mp[(d, yy)][1], 1e-3)) - np.log(max(m[(d, yy)][1], 1e-3))) ** 2
    return e


def folds(y, K, rng):
    """Stratified K-fold over items: each fold keeps both classes."""
    f = np.empty(len(y), int)
    for cls in (0, 1):
        idx = np.flatnonzero(y.values == cls)
        rng.shuffle(idx)
        f[idx] = np.arange(len(idx)) % K
    return f


def main():
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    REP = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    out = {}
    for name, fn, arms, *src in CELLS:
        if not name.split(" · ")[0] in DISCOVERY:
            continue
        df = load(fn, *src)
        if df is None or not all(a in set(df.arm) for a in arms):
            continue
        V, T, y = moments(df, *arms)
        if len(y) < 5 * K or min((y == 0).sum(), (y == 1).sum()) < K:
            continue
        nbc = {0: int((y == 0).sum()), 1: int((y == 1).sum())}
        m = data_moments(V, T, y, *arms)
        full = fit_all(m, nbc)
        insample = {v: float(loss(full[v], m, nbc)) for v in VARIANTS}
        insample["copy-mixture"] = float(loss_mix(full["copy-mixture"], m, nbc))
        rng = np.random.default_rng(12345)
        cv = {v: [] for v in full}; floor = []
        for _ in range(REP):
            f = folds(y, K, rng)
            tot = {v: 0.0 for v in full}; fl = 0.0
            for k in range(K):
                tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
                mtr, mte = data_moments(V, T, y, *arms, idx=tr), data_moments(V, T, y, *arms, idx=te)
                ntr = {c: int((y.values[tr] == c).sum()) for c in (0, 1)}
                nte = {c: int((y.values[te] == c).sum()) for c in (0, 1)}
                xs = fit_all(mtr, ntr, warm=full, n_random=4)
                for v in VARIANTS:
                    tot[v] += float(loss(xs[v], mte, nte))
                tot["copy-mixture"] += float(loss_mix(xs["copy-mixture"], mte, nte))
                fl += raw_loss(mtr, mte, nte)
            for v in full:
                cv[v].append(tot[v])
            floor.append(fl)
        mean = {v: float(np.mean(cv[v])) for v in cv}
        best = min(mean, key=mean.get)
        wins = {v: float(np.mean([min(cv, key=lambda u: cv[u][r]) == v for r in range(REP)])) for v in cv}
        fb = min(FAM, key=mean.get)
        rivals = [v for v in mean if v not in FAM]
        rb = min(rivals, key=mean.get)
        diff = np.array(cv[rb]) - np.array(cv[fb])          # > 0: the family predicts held-out items better
        out[name] = dict(n=int(len(y)), K=K, repeats=REP, cv_loss=mean, cv_loss_by_repeat=cv, in_sample_loss=insample,
                         raw_moment_floor=float(np.mean(floor)),
                         best=best, win_share=wins, family_best=fb, rival_best=rb,
                         rival_minus_family=dict(mean=float(diff.mean()), min=float(diff.min()), max=float(diff.max())))
        print(f"{name}: n={len(y)} best={best} floor={np.mean(floor):.2f} " + " ".join(f"{v}={mean[v]:.2f}" for v in mean)
              + f" | {rb} - {fb} = {diff.mean():+.2f} [{diff.min():+.2f}, {diff.max():+.2f}]", flush=True)
    json.dump(dict(fitter="constrained-multistart-v3", K=K, repeats=REP, cells=out), open(os.path.join(R, "structural_cv_cells.json"), "w"), indent=1)
    nf = sum(v["best"] in FAM for v in out.values())
    L = [f"**Out-of-sample model comparison** ({K}-fold over items, {REP} repeats; held-out weighted moment loss, lower is better). "
         f"The anchor-or-audit family predicts held-out items best in {nf} of {len(out)} cells.\n",
         "| cell | items | raw moments (noise floor) | " + " | ".join(list(VARIANTS) + ["copy-mixture"]) + " | best | best rival − best family (range over repeats) |",
         "|---|---|---|" + "---|" * (len(VARIANTS) + 1) + "---|---|"]
    for name, v in out.items():
        r = v["rival_minus_family"]
        L.append(f"| {name} | {v['n']} | {v['raw_moment_floor']:.2f} | " + " | ".join(f"{v['cv_loss'][u]:.2f}" for u in list(VARIANTS) + ["copy-mixture"])
                 + f" | {v['best']} ({100 * v['win_share'][v['best']]:.0f}% of repeats) | {v['rival_best']}: {r['mean']:+.2f} [{r['min']:+.2f}, {r['max']:+.2f}] |")
    open(os.path.join(R, "structural_cv_cells.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
