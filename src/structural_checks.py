"""Rigor checks for the anchor-or-audit model (src/structural.py):
(1) PARAMETER RECOVERY: simulate experiments of our size from known (gamma, eta), add realistic sampling noise
    (Bernoulli verdicts; log-normal token noise with the empirical CV), refit, report bias / RMSE / correlation of
    gamma-hat and eta-hat (identifiability).
(2) MODEL COMPARISON on real data: anchor-only (eta=0), audit-only (gamma=0), anchor+audit, and a DRIFT-BIAS
    competitor (the display adds delta to the drift toward the shown verdict, i.e. bias accumulating during reasoning).
    Compared by weighted loss and an AIC-style penalty. Writes results/structural_checks.json."""
import json, os, sys
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(__file__))
from structural import exit_stats, moments, data_moments, load, CONFIGS, start_inside

ROOT = os.path.join(os.path.dirname(__file__), "..")
NAMES = ["mu1", "mu0", "b", "z0", "gamma", "eta", "delta"]


def predict(th):
    mu1, mu0, b, z0, gam, eta, dlt = th
    mu1, mu0, dlt, z0, b = mu1 * b, mu0 * b, dlt * b, z0 / b, 1.0     # barrier scale 1: see structural.predict
    out = {}
    for y, v in ((1, mu1), (0, -mu0)):
        Pb, Tb = exit_stats(v, b, b, z0)
        out[("blind", y)] = (Pb, Tb)
        for d in (1, 0):
            x0 = z0 + (gam * b if d == 1 else -gam * b)   # gamma = fraction of the barrier distance
            U, L = (b, b * (1 + eta)) if d == 1 else (b * (1 + eta), b)
            vv = v + (dlt if d == 1 else -dlt)
            Ps, Ts = exit_stats(vv, L, U, x0)
            out[(d, y)] = (Ps, Ts / Tb)
    return out


def loss(th, m, nbc):
    if th[0] <= 0 or th[1] <= 0 or th[2] <= 0 or th[4] < 0 or th[4] >= 0.95 or th[5] < 0 or th[6] < 0:
        return 1e6
    if not start_inside(th[3], th[2], th[4]):          # see structural.start_inside: excludes the clamp artifact
        return 1e6
    p = predict(th); e = 0.0
    if not all(np.isfinite(v[1]) and v[1] > 0 for v in p.values()):
        return 1e6
    for yy in (0, 1):
        w = nbc[yy]
        e += w * 4 * (p[("blind", yy)][0] - m[("blind", yy)]) ** 2
        for d in (1, 0):
            e += w * 4 * (p[(d, yy)][0] - m[(d, yy)][0]) ** 2
            e += w * (np.log(p[(d, yy)][1]) - np.log(max(m[(d, yy)][1], 1e-3))) ** 2
    return e


VARIANTS = {"anchor-only": (True, False, False), "audit-only": (False, True, False),
            "anchor+audit": (True, True, False), "drift-bias": (False, False, True)}


def random_starts(n, seed, mix=False):
    """Seeded random starts over the plausible parameter box. The three fixed starts alone left several fits in local
    minima (e.g. a nested model fitting worse than its special case), so every fit adds these."""
    rs = np.random.default_rng(seed); out = []
    for _ in range(n):
        base = [rs.uniform(.2, 6), rs.uniform(.2, 6), rs.uniform(.2, 3), rs.uniform(-.5, .5)]
        out.append(tuple(base + ([rs.uniform(0, 1.5), rs.uniform(.01, .95), rs.uniform(.05, 1)] if mix
                                 else [rs.uniform(0, .9), rs.uniform(0, 1.5), rs.uniform(0, .5)])))
    return out


def fit_variant(m, nbc, variant, start=None, extra_starts=(), n_random=24, seed=0):
    use_g, use_e, use_d = VARIANTS[variant]
    def full(x):
        th = list(x[:4]) + [x[4] if use_g else 0.0, x[5] if use_e else 0.0, x[6] if use_d else 0.0]
        return np.array(th)
    best = None
    starts = ([start] if start is not None else [(2, 1, 1.5, .2, .3, .3, .2), (1, .5, 2, 0, .1, .8, .05), (3, 2, 1, .3, .8, .1, .5)])
    starts = starts + [tuple(s) for s in extra_starts] + random_starts(n_random, seed)
    for s0 in starts:
        r = minimize(lambda x: loss(full(x), m, nbc), np.array(s0, float), method="Nelder-Mead",
                     options={"maxiter": 6000, "xatol": 1e-5, "fatol": 1e-9})
        if best is None or r.fun < best.fun:
            best = r
    k = 4 + use_g + use_e + use_d
    return full(best.x), best.fun, k


def predict_mix(th):
    """COPY-MIXTURE competitor (discrete rubber-stamping): on each shown trial, with probability pi the verifier copies
    the display at a small effort fraction tc of its blind effort; otherwise it reasons as blind, except that the
    barrier contradicting the display is raised by (1+eta) (auditing on the non-copy branch)."""
    mu1, mu0, b, z0, eta, pi, tc = th
    mu1, mu0, z0, b = mu1 * b, mu0 * b, z0 / b, 1.0                    # barrier scale 1: see structural.predict
    out = {}
    for y, v in ((1, mu1), (0, -mu0)):
        Pb, Tb = exit_stats(v, b, b, z0)
        out[("blind", y)] = (Pb, Tb)
        for d in (1, 0):
            U, L = (b, b * (1 + eta)) if d == 1 else (b * (1 + eta), b)
            Ps, Ts = exit_stats(v, L, U, z0)
            out[(d, y)] = (pi * (1.0 if d == 1 else 0.0) + (1 - pi) * Ps, pi * tc + (1 - pi) * Ts / Tb)
    return out


def loss_mix(th, m, nbc):
    if th[0] <= 0 or th[1] <= 0 or th[2] <= 0 or th[4] < 0 or not (0 <= th[5] < 1) or not (0 < th[6] <= 1):
        return 1e6
    if not start_inside(th[3], th[2], 0.0):
        return 1e6
    p = predict_mix(th); e = 0.0
    if not all(np.isfinite(v[1]) and v[1] > 0 for v in p.values()):
        return 1e6
    for yy in (0, 1):
        w = nbc[yy]
        e += w * 4 * (p[("blind", yy)][0] - m[("blind", yy)]) ** 2
        for d in (1, 0):
            e += w * 4 * (p[(d, yy)][0] - m[(d, yy)][0]) ** 2
            e += w * (np.log(p[(d, yy)][1]) - np.log(max(m[(d, yy)][1], 1e-3))) ** 2
    return e


def fit_mix(m, nbc, extra_starts=(), n_random=24, seed=0):
    """extra_starts: e.g. the audit-only fit with a small pi, since copy-mixture nests audit-only at pi = 0."""
    best = None
    for s0 in [(2, 1, 1.5, .2, .3, .2, .3), (1, .5, 2, 0, .1, .6, .2), (3, 2, 1, .3, .6, .05, .5), (2, 2, .5, .1, 0., .8, .1)] \
            + [tuple(s) for s in extra_starts] + random_starts(n_random, seed, mix=True):
        r = minimize(lambda x: loss_mix(x, m, nbc), np.array(s0, float), method="Nelder-Mead",
                     options={"maxiter": 8000, "xatol": 1e-5, "fatol": 1e-9})
        if best is None or r.fun < best.fun:
            best = r
    return best.x, best.fun, 7


def simulate_moments(th, n_per_class, cv=0.6, rng=None):
    p = predict(th); m = {}
    for yy in (0, 1):
        n = n_per_class
        m[("blind", yy)] = rng.binomial(n, p[("blind", yy)][0]) / n
        for d in (1, 0):
            acc = rng.binomial(n, p[(d, yy)][0]) / n
            s = np.sqrt(np.log(1 + cv ** 2))
            ratio_noise = np.exp(rng.normal(0, s, n).mean() - rng.normal(0, s, n).mean())
            m[(d, yy)] = (acc, p[(d, yy)][1] * ratio_noise)
    return m


if __name__ == "__main__":
    rng = np.random.default_rng(5)
    out = {"fitter": "constrained-multistart-v3", "recovery": {}, "comparison": {}}   # v2: start_inside + random starts; v3: no time floor
    cells = len(sys.argv) > 1 and sys.argv[1] == "cells"   # model comparison only, on the difficulty cells
    if cells:
        from structural import CELLS
        CONFIGS = CELLS
    base = [2.0, 1.0, 1.5, 0.2]
    for g, e in ([] if cells else [(0.0, 0.4), (0.25, 0.0), (0.25, 0.4), (0.5, 0.2)]):
        th = np.array(base + [g, e, 0.0])
        est = []
        for _ in range(40):
            m = simulate_moments(th, 40, rng=rng)
            x, f, k = fit_variant(m, {0: 40, 1: 40}, "anchor+audit")
            est.append((x[4], x[5]))
        est = np.array(est)
        out["recovery"][f"gamma={g},eta={e}"] = dict(gamma_mean=float(est[:, 0].mean()), gamma_rmse=float(np.sqrt(((est[:, 0] - g) ** 2).mean())),
                                                   eta_mean=float(est[:, 1].mean()), eta_rmse=float(np.sqrt(((est[:, 1] - e) ** 2).mean())),
                                                   corr_gamma_eta=float(np.corrcoef(est[:, 0], est[:, 1])[0, 1]) if est[:, 0].std() > 0 and est[:, 1].std() > 0 else 0.0)
        print("recovery", g, e, out["recovery"][f"gamma={g},eta={e}"], flush=True)
    for name, fn, arms, *src in CONFIGS:
        df = load(fn, *src)
        if df is None or not all(a in set(df.arm) for a in arms):
            continue
        V, T, y = moments(df, *arms)
        if len(y) < 12:
            continue
        nbc = {0: int((y == 0).sum()), 1: int((y == 1).sum())}
        m = data_moments(V, T, y, *arms)
        row, xs = {}, {}
        for var in VARIANTS:       # order: anchor-only, audit-only, then anchor+audit started from both special cases
            extra = [xs[v] for v in ("anchor-only", "audit-only") if v in xs] if var == "anchor+audit" else []
            x, f, k = fit_variant(m, nbc, var, extra_starts=extra)
            xs[var] = x
            row[var] = dict(loss=float(f), k=k, aic_like=float(f + 2 * k * 0.05), gamma=float(x[4]), eta=float(x[5]), delta=float(x[6]))
        au = xs["audit-only"]
        x, f, k = fit_mix(m, nbc, extra_starts=[(au[0], au[1], au[2], au[3], au[5], 0.02, 0.3)])
        row["copy-mixture"] = dict(loss=float(f), k=k, aic_like=float(f + 2 * k * 0.05), eta=float(x[4]), pi=float(x[5]), tc=float(x[6]))
        best = min(row, key=lambda v: row[v]["aic_like"])
        out["comparison"][name] = dict(n=int(len(y)), best=best, variants=row)
        print("compare", name, "best:", best, {v: round(r["loss"], 3) for v, r in row.items()}, flush=True)
    json.dump(out, open(os.path.join(ROOT, "results", "structural_checks_cells.json" if cells else "structural_checks.json"), "w"), indent=1)
