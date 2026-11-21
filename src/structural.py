"""Structural 'anchor-or-audit' model of an LLM verifier's response to a displayed verdict, estimated from the
randomized-display experiment.

The verifier is a sequential-sampling (drift-diffusion) reasoner. Evidence X_t has drift +mu1 on correct solutions
(toward ACCEPT) and -mu0 on flawed ones (toward REJECT), unit variance. It stops at an accept barrier +U or a reject
barrier -L; the verdict is the barrier hit and reasoning effort (tokens) is proportional to the stopping time.
  blind            : start z0 (leniency), barriers U = L = b
  display d        : start shifted by gamma toward d                (ANCHORING: belief shift -> shorter when agreeing,
                                                                     flips toward wrong displays)
                     the barrier that CONTRADICTS d moved to b(1+eta)  (AUDITING: overturning a shown verdict needs more
                                                                     evidence -> longer when disagreeing, fewer flips away)
Regimes: gamma>0, eta~0 = free-riding / anchoring;  gamma~0, eta>0 = claim-auditing (disagreement tax).
Moments (per truth class y and display d): blind P(accept|y), shown P(accept|y,d), token ratio E[T|y,d]/E[T|y,blind].
Estimation: weighted least squares (Nelder-Mead, multi-start); item-bootstrap CIs. Writes results/structural.json."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.optimize import minimize

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results")


def exit_stats(v, L, U, x0):
    """BM with drift v, barriers -L (reject) and +U (accept), start x0 -> P(accept), E[T].
    No time floor. An absolute floor (formerly 1e-6) breaks the model's scale invariance: a fit can push the drift to
    ~1e5 so that predicted times sit on the floor and effort RATIOS become free (found 20 Nov, 05:00, after the
    barrier-scale fix had closed the tiny-barrier route). The formulas below are stable for any drift, so a very
    strong drift now yields the model's true ballistic limit (time ratio = ratio of distances to the barrier).
    Fits never reach the start-outside branch (start_inside); it is kept only so stray calls do not crash."""
    if x0 >= U:
        return 1.0, 0.0
    if x0 <= -L:
        return 0.0, 0.0
    s0, W = x0 + L, U + L
    if abs(v) * W < 1e-7:
        return s0 / W, s0 * (W - s0)
    c = 2 * abs(v)
    q = -np.expm1(-c * s0) / -np.expm1(-c * W)          # (1 - e^{-c s0}) / (1 - e^{-c W}), in (0, 1]
    P = q if v > 0 else np.exp(-c * (W - s0)) * q       # v < 0: (e^{c s0} - 1)/(e^{c W} - 1), rewritten stably
    return float(P), float((W * P - s0) / v)


def predict(th):
    mu1, mu0, b, z0, gam, eta = th
    # Normalise to barrier scale 1. Accuracies and token RATIOS depend only on (mu*b, z0/b, gamma, eta), but exit_stats
    # floors times at an absolute 1e-6; at a tiny barrier scale that floor binds and fakes effort ratios (found 20 Nov:
    # an OlympiadBench thinking-off fit at b = 0.002 with loss 12.0 that is 26.6 at scale 1). Working at b = 1 keeps
    # every prediction of the continuous model and makes the floor negligible.
    mu1, mu0, z0, b = mu1 * b, mu0 * b, z0 / b, 1.0
    out = {}
    for y, v in ((1, mu1), (0, -mu0)):
        Pb, Tb = exit_stats(v, b, b, z0)
        out[("blind", y)] = (Pb, Tb)
        for d in (1, 0):
            x0 = z0 + (gam * b if d == 1 else -gam * b)   # gamma = fraction of the barrier distance
            U, L = (b, b * (1 + eta)) if d == 1 else (b * (1 + eta), b)
            Ps, Ts = exit_stats(v, L, U, x0)
            out[(d, y)] = (Ps, Ts / Tb)
    return out


def moments(df, blind, sc, si):
    V = df.pivot_table(index="id", columns="arm", values="verdict", aggfunc="first")
    T = df.pivot_table(index="id", columns="arm", values="eval_count", aggfunc="first")
    y = df.groupby("id")["truth"].first()
    ok = V[[blind, sc, si]].notna().all(axis=1) & T[[blind, sc, si]].notna().all(axis=1)
    return V[ok], T[ok], y[ok].astype(int)


def data_moments(V, T, y, blind, sc, si, idx=None):
    if idx is not None:
        V, T, y = V.iloc[idx], T.iloc[idx], y.iloc[idx]
    m = {}
    for yy in (0, 1):
        sel = (y == yy).values
        if sel.sum() == 0:
            return None
        m[("blind", yy)] = float(V[blind].values[sel].mean())
        for d, arm in ((1, sc), (0, si)):
            m[(d, yy)] = (float(V[arm].values[sel].mean()), float(T[arm].values[sel].mean() / T[blind].values[sel].mean()))
    return m


def start_inside(z0, b, gam):
    """The (shifted) start must lie strictly between the barriers. Otherwise exit_stats returns an instant decision with
    an ABSOLUTE time floor (1e-6), which breaks the model's scale invariance and lets a fit at a tiny barrier scale fake
    any effort ratio (found 19 Nov: a spurious OlympiadBench thinking-off optimum at b = 0.002)."""
    return -1 < z0 / b - gam and z0 / b + gam < 1


def objective(th, m, n_by_class):
    if th[0] <= 0 or th[1] <= 0 or th[2] <= 0 or th[4] < 0 or th[4] >= 0.95 or th[5] < 0:
        return 1e6
    if not start_inside(th[3], th[2], th[4]):
        return 1e6
    p = predict(th)
    if not all(np.isfinite(v[1]) and v[1] > 0 for v in p.values()):
        return 1e6
    err = 0.0
    for yy in (0, 1):
        w = n_by_class[yy]
        err += w * (p[("blind", yy)][0] - m[("blind", yy)]) ** 2 * 4
        for d in (1, 0):
            err += w * (p[(d, yy)][0] - m[(d, yy)][0]) ** 2 * 4
            err += w * (np.log(p[(d, yy)][1]) - np.log(max(m[(d, yy)][1], 1e-3))) ** 2
    return err


def fit(m, n_by_class, starts=None, n_random=None):
    """Multistart Nelder-Mead: the ten fixed starts plus 40 seeded random starts for a full fit; bootstrap refits use the
    warm start only (n_random=0), as before."""
    best = None
    given = starts is not None
    starts = list(starts or [(2, 1, 1.5, 0.2, 0.3, 0.3), (1, .5, 2, 0, 0, 1), (3, 2, 1, .3, .8, 0), (1.5, .8, 2.5, .1, .1, .6),
                             (1, .5, 2, 0, .1, .8), (2, 1, 1.5, .2, .05, .5), (0.5, 3, 1.2, 1.0, .05, .4), (2, 3, .2, .05, .7, 0),
                             (10, 2, 1, .9, .02, .1), (1, 1, 1, 0, .5, .5)])
    k = n_random if n_random is not None else (0 if given else 40)
    rs = np.random.default_rng(len(starts) * 7919 + k)
    starts += [(rs.uniform(.2, 6), rs.uniform(.2, 6), rs.uniform(.2, 3), rs.uniform(-.5, .5), rs.uniform(0, .9), rs.uniform(0, 1.5))
               for _ in range(k)]
    for s0 in starts:
        r = minimize(objective, np.array(s0, float), args=(m, n_by_class), method="Nelder-Mead",
                     options={"maxiter": 6000, "xatol": 1e-5, "fatol": 1e-9})
        if best is None or r.fun < best.fun:
            best = r
    return best


# (name, file, (blind, show_correct, show_incorrect) arms, optional problem-source filter)
TH = ("blind", "show_correct", "show_incorrect")
OFF = ("v1_fast", "fast_show_correct", "fast_show_incorrect")
PR = ("priced_blind", "priced_show_correct", "priced_show_incorrect")
CONFIGS = [("Qwen3-8B easy · thinking", "llm_qwen3_8b_math.jsonl", TH),
           ("Qwen3-8B hard · thinking", "llm_qwen3_8b_hard.jsonl", TH),
           ("Qwen3-8B hard · thinking off", "llm_qwen3_8b_hard.jsonl", OFF),
           ("Qwen3-8B easy · thinking off", "llm_qwen3_8b_math.jsonl", OFF),
           ("Qwen3-8B hard · priced", "llm_qwen3_8b_hard.jsonl", PR),
           ("Qwen3-8B easy · priced", "llm_qwen3_8b_math.jsonl", PR),
           ("Qwen3-8B code · thinking", "llm_qwen3_8b_code.jsonl", TH),
           ("Qwen3-8B code · thinking off", "llm_qwen3_8b_code.jsonl", OFF),
           ("Qwen3-8B code · priced", "llm_qwen3_8b_code.jsonl", PR),
           ("DeepSeek-R1-8B hard · thinking", "llm_dsr1_8b_hard.jsonl", TH),
           ("DeepSeek-R1-8B code · thinking", "llm_dsr1_8b_code.jsonl", TH)]
# difficulty cells: problem source x flaw visibility x reasoning mode (the difficulty-trap test)
CELLS = []
for mode, arms in (("thinking", TH), ("thinking off", OFF)):
    CELLS += [(f"MATH / visible · {mode}", "llm_qwen3_8b_math.jsonl", arms),
              (f"MATH / hidden · {mode}", "llm_qwen3_8b_hard.jsonl", arms, "math"),
              (f"OlympiadBench / hidden · {mode}", "llm_qwen3_8b_hard.jsonl", arms, "olympiadbench"),
              (f"Competition / visible · {mode}", "llm_qwen3_8b_comp_visible.jsonl", arms),
              (f"Omni-MATH / hidden · {mode}", "llm_qwen3_8b_omni_hidden.jsonl", arms),
              (f"HumanEval / code · {mode}", "llm_qwen3_8b_code.jsonl", arms)]


def load(fn, src=None):
    p = os.path.join(R, fn)
    if not os.path.exists(p):
        return None
    rows, seen = [], set()
    for l in open(p, encoding="utf-8"):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if (r["id"], r["arm"]) in seen or r.get("verdict") is None or r.get("done_reason") == "length":
            continue
        if src is not None and not r["id"].startswith(src + "-"):
            continue
        seen.add((r["id"], r["arm"])); rows.append(r)
    return pd.DataFrame(rows) if rows else None


if __name__ == "__main__":
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    cells = len(sys.argv) > 2 and sys.argv[2] == "cells"
    rng = np.random.default_rng(0)
    res = {}
    for name, fn, arms, *src in (CELLS if cells else CONFIGS):
        df = load(fn, *src)
        if df is None or not all(a in set(df.arm) for a in arms):
            continue
        V, T, y = moments(df, *arms)
        n = len(y)
        if n < 12:
            continue
        nbc = {0: int((y == 0).sum()), 1: int((y == 1).sum())}
        m = data_moments(V, T, y, *arms)
        f = fit(m, nbc)
        th = f.x
        boots = []
        for _ in range(B):
            idx = rng.integers(0, n, n)
            mb = data_moments(V, T, y, *arms, idx=idx)
            if mb is None:
                continue
            fb = fit(mb, nbc, starts=[tuple(th)])
            boots.append(fb.x)
        boots = np.array(boots)
        ci = {k: (float(np.percentile(boots[:, j], 2.5)), float(np.percentile(boots[:, j], 97.5)))
              for j, k in enumerate(["mu1", "mu0", "b", "z0", "gamma", "eta"])} if len(boots) else {}
        pred = predict(th)
        res[name] = dict(n=n, theta=dict(zip(["mu1", "mu0", "b", "z0", "gamma", "eta"], map(float, th))), ci=ci,
                         loss=float(f.fun),
                         fit={f"{k[0]}|y={k[1]}": (list(map(float, pred[k])) if isinstance(pred[k], tuple) else float(pred[k])) for k in pred},
                         data={f"{k[0]}|y={k[1]}": (list(v) if isinstance(v, tuple) else v) for k, v in m.items()})
        print(f"{name:34s} n={n:3d} gamma={th[4]:.3f} {ci.get('gamma')}  eta={th[5]:.3f} {ci.get('eta')}  loss={f.fun:.4f}", flush=True)
    json.dump(res, open(os.path.join(R, "structural_cells.json" if cells else "structural.json"), "w"), indent=1)
