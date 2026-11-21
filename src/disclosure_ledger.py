"""Disclosure ledger: an exact accounting of the value of showing stage-1 verdicts, built from the four measured
(truth x displayed-verdict) cells of the randomized-display experiment.

For a stage-1 verifier with true-positive rate TPR1 = P(says CORRECT | correct) and true-negative rate TNR1 =
P(says INCORRECT | flawed), base rate pi of correct solutions, and the measured cell statistics
   acc[y, d]   = P(V2 right | truth y, shown verdict d)   and   r[y, d] = E tokens(shown) / E tokens(blind),
the expected accuracy and V2 compute of each disclosure policy are linear in the cells. Policies:
   HIDE, SHOW-ALL, SHOW-APPROVALS-ONLY (show CORRECT verdicts), SHOW-ALARMS-ONLY (show INCORRECT verdicts).
Item-bootstrap CIs on every cell. Outputs results/ledger_<tag>.json and figures/F12_ledger_<tag>.png."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from style import plt, C, INK, INK2

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results")


ARMS = {"think": ("blind", "show_correct", "show_incorrect"),
        "off": ("fast_blind_rep", "fast_show_correct", "fast_show_incorrect")}   # V2 with thinking off; V1 = v1_fast


def load(fn, arms=ARMS["think"]):
    rows, seen = [], set()
    for l in open(os.path.join(R, fn), encoding="utf-8"):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if (r["id"], r["arm"]) in seen or r.get("verdict") is None or r.get("done_reason") == "length":
            continue
        seen.add((r["id"], r["arm"])); rows.append(r)
    df = pd.DataFrame(rows)
    V = df.pivot_table(index="id", columns="arm", values="verdict", aggfunc="first")
    T = df.pivot_table(index="id", columns="arm", values="eval_count", aggfunc="first")
    y = df.groupby("id")["truth"].first()
    if arms[0] not in V:
        raise SystemExit(f"no {arms[0]} arm in {fn} yet")
    ok = V[list(arms) + ["v1_fast"]].notna().all(axis=1)
    cols = list(arms) + ["v1_fast"]                      # keep only V2's arms (+ V1) so renaming cannot duplicate
    V = V.loc[ok, cols].rename(columns=dict(zip(arms, ARMS["think"])))
    T = T.loc[ok, cols].rename(columns=dict(zip(arms, ARMS["think"])))
    return V, T, y[ok].astype(int)


def cells(V, T, y, idx=None):
    if idx is not None:
        V, T, y = V.iloc[idx], T.iloc[idx], y.iloc[idx]
    out = {}
    for yy in (0, 1):
        m = (y == yy).values
        out[f"acc_blind_{yy}"] = float((V["blind"].values[m] == yy).mean())
        out[f"tok_blind_{yy}"] = float(T["blind"].values[m].mean())
        for d, arm in ((1, "show_correct"), (0, "show_incorrect")):
            out[f"acc_{yy}{d}"] = float((V[arm].values[m] == yy).mean())
            out[f"tok_{yy}{d}"] = float(T[arm].values[m].mean())
    return out


def policy(cs, tpr1, tnr1, pi, show_c, show_i):
    """expected accuracy and V2 tokens of a policy that shows CORRECT verdicts iff show_c, INCORRECT iff show_i."""
    acc = tok = 0.0
    for yy, py in ((1, pi), (0, 1 - pi)):
        for d in (1, 0):
            pd_ = (tpr1 if d == 1 else 1 - tpr1) if yy == 1 else ((1 - tnr1) if d == 1 else tnr1)
            shown = show_c if d == 1 else show_i
            a = cs[f"acc_{yy}{d}"] if shown else cs[f"acc_blind_{yy}"]
            t = cs[f"tok_{yy}{d}"] if shown else cs[f"tok_blind_{yy}"]
            acc += py * pd_ * a; tok += py * pd_ * t
    return acc, tok


POL = {"hide": (False, False), "show all": (True, True), "show approvals only": (True, False), "show alarms only": (False, True)}

if __name__ == "__main__":
    fn = sys.argv[1] if len(sys.argv) > 1 else "llm_qwen3_8b_math.jsonl"
    tag = sys.argv[2] if len(sys.argv) > 2 else "easy"
    mode = sys.argv[3] if len(sys.argv) > 3 else "think"
    V, T, y = load(fn, ARMS[mode])
    if mode != "think":
        tag = f"{tag}_{mode}"
    n = len(y); cs = cells(V, T, y)
    rng = np.random.default_rng(0)
    B = [cells(V, T, y, rng.integers(0, n, n)) for _ in range(1000)]
    ci = {k: (float(np.percentile([b[k] for b in B], 2.5)), float(np.percentile([b[k] for b in B], 97.5))) for k in cs}
    # stage-1 profiles: the measured thinking-off pass, plus a sweep over false-alarm rates (finder-like stage 1)
    v1 = V["v1_fast"].astype(int)
    tpr_m = float((v1[y == 1] == 1).mean()); tnr_m = float((v1[y == 0] == 0).mean()); pi = float(y.mean())
    res = {"n_items": n, "cells": cs, "cells_ci": ci, "v1_measured": dict(tpr=tpr_m, tnr=tnr_m), "pi": pi, "map": {}}
    fa_grid = np.linspace(0, 0.6, 13); lam_grid = [0, 0.01, 0.03, 0.1, 0.3]
    for lam in lam_grid:
        row = []
        for fa in fa_grid:
            vals = {k: policy(cs, 1 - fa, tnr_m, pi, *v) for k, v in POL.items()}
            best = min(vals, key=lambda k: (1 - vals[k][0]) + lam * vals[k][1] / 1000)
            row.append(best)
        res["map"][str(lam)] = row
    res["fa_grid"] = fa_grid.tolist()
    meas = {k: policy(cs, tpr_m, tnr_m, pi, *v) for k, v in POL.items()}
    res["measured_v1_policies"] = {k: dict(acc=a, tokens=t) for k, (a, t) in meas.items()}
    json.dump(res, open(os.path.join(R, f"ledger_{tag}.json"), "w"), indent=1)
    # figure: V2 compute of each policy vs stage-1 false-alarm rate, and accuracy
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for j, (k, v) in enumerate(POL.items()):
        acc = [policy(cs, 1 - fa, tnr_m, pi, *v)[0] for fa in fa_grid]
        tok = [policy(cs, 1 - fa, tnr_m, pi, *v)[1] for fa in fa_grid]
        ax[0].plot(fa_grid * 100, tok, color=C[j], label=k); ax[1].plot(fa_grid * 100, np.array(acc) * 100, color=C[j], label=k)
    ax[0].set(xlabel="stage-1 false-alarm rate (% of correct solutions flagged)", ylabel="stage-2 reasoning tokens / item",
              title=f"(a) Compute cost of each disclosure policy ({tag} items)")
    ax[1].set(xlabel="stage-1 false-alarm rate (%)", ylabel="pipeline accuracy (%)", title="(b) Accuracy of each policy")
    ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
    fig.savefig(os.path.join(ROOT, "figures", f"F12_ledger_{tag}.png")); plt.close(fig)
    print(json.dumps({k: res[k] for k in ("n_items", "v1_measured", "pi")}, indent=1))
    for k, v in res["measured_v1_policies"].items():
        print(f"{k:22s} acc={v['acc']*100:.1f}% tokens={v['tokens']:.0f}")
    for lam, row in res["map"].items():
        print("lam", lam, "->", row[0], "...", row[len(row)//2], "...", row[-1])
