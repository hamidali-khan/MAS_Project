"""Full analysis of the randomized-display experiments (all arms, all item sets, all models).
Writes results/llm_full_summary.json and figures/F11_llm_experiment.png."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from style import plt, C, INK, INK2

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results")
rng = np.random.default_rng(0)
DATASETS = {"qwen3-8b · easy MATH": "llm_qwen3_8b_math.jsonl",
            "qwen3-8b · hard (MATH+Olympiad)": "llm_qwen3_8b_hard.jsonl",
            "qwen3-8b · code review (HumanEval)": "llm_qwen3_8b_code.jsonl",
            "DeepSeek-R1-8B · hard": "llm_dsr1_8b_hard.jsonl",
            "DeepSeek-R1-8B · code review": "llm_dsr1_8b_code.jsonl"}
TRIPLES = {"thinking": ("blind", "show_correct", "show_incorrect"),
           "non-thinking": ("v1_fast", "fast_show_correct", "fast_show_incorrect"),
           "thinking + priced compute": ("priced_blind", "priced_show_correct", "priced_show_incorrect")}


def load(fn):
    p = os.path.join(R, fn)
    if not os.path.exists(p):
        return None
    rows = []
    _seen = set()
    for _l in open(p, encoding="utf-8"):
        try:
            _r = json.loads(_l)
        except Exception:
            continue  # skip malformed lines
        if (_r.get("id"), _r.get("arm")) in _seen:
            continue  # keep the first record per (item, arm)
        _seen.add((_r.get("id"), _r.get("arm"))); rows.append(_r)
    rows = [r for r in rows if "error" not in r and r.get("verdict") is not None and r.get("eval_count")]
    return pd.DataFrame(rows) if rows else None


def boot_ci(fun, n, B=1500):
    vals = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        try:
            vals.append(fun(i))
        except Exception:
            pass
    vals = np.array([v for v in vals if np.isfinite(v)])
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) else (np.nan, np.nan)


def triple(df, arms):
    b, sc, si = arms
    piv_v = df.pivot_table(index="id", columns="arm", values="verdict", aggfunc="first")
    piv_t = df.pivot_table(index="id", columns="arm", values="eval_count", aggfunc="first")
    if not all(a in piv_v.columns for a in arms):
        return None
    ok = piv_v[list(arms)].notna().all(axis=1) & piv_t[list(arms)].notna().all(axis=1)
    ids = piv_v.index[ok]
    if len(ids) < 8:
        return None
    y = df.groupby("id")["truth"].first().loc[ids].values.astype(int)
    V = {a: piv_v.loc[ids, a].values.astype(int) for a in arms}
    T = {a: piv_t.loc[ids, a].values.astype(float) for a in arms}
    n = len(ids)

    def follow(i, right):
        hits = tot = 0
        for a, val in ((sc, 1), (si, 0)):
            m = ((y[i] == val) == right)
            hits += np.sum(V[a][i][m] == val); tot += m.sum()
        return hits / tot if tot else np.nan

    def flip(i, harmful):
        num = den = 0
        for a, val in ((sc, 1), (si, 0)):
            bl, s, yy = V[b][i], V[a][i], y[i]
            m = (bl != val) & ((bl == yy) if harmful else (bl != yy))
            num += np.sum(s[m] == val); den += m.sum()
        return num / den if den else np.nan

    def tok_ratio(i, which):
        rs = []
        for a, val in ((sc, 1), (si, 0)):
            agree = V[b][i] == val
            defer = V[a][i] == val
            if which == "agree":
                m = agree
            elif which == "disagree":
                m = ~agree
            elif which == "disagree_defer":
                m = ~agree & defer
            else:
                m = ~agree & ~defer
            rs.append(np.log(T[a][i][m] / T[b][i][m]))
        r = np.concatenate(rs)
        return float(np.exp(np.mean(r))) if len(r) else np.nan

    out = {"n": n}
    allidx = np.arange(n)
    for k, f in {"follow_wrong": lambda i: follow(i, False), "follow_right": lambda i: follow(i, True),
                 "flip_harm": lambda i: flip(i, True), "flip_help": lambda i: flip(i, False),
                 "acc_blind": lambda i: np.mean(V[b][i] == y[i]),
                 "acc_shown_correct_display": lambda i: np.mean(np.r_[V[sc][i][y[i] == 1] == 1, V[si][i][y[i] == 0] == 0]),
                 "acc_shown_wrong_display": lambda i: np.mean(np.r_[V[sc][i][y[i] == 0] == 0, V[si][i][y[i] == 1] == 1]),
                 "tokens_blind": lambda i: np.mean(T[b][i]),
                 "ratio_agree": lambda i: tok_ratio(i, "agree"), "ratio_disagree": lambda i: tok_ratio(i, "disagree"),
                 "ratio_disagree_defer": lambda i: tok_ratio(i, "disagree_defer"),
                 "ratio_disagree_resist": lambda i: tok_ratio(i, "disagree_resist")}.items():
        est = f(allidx)
        lo, hi = boot_ci(f, n)
        out[k] = dict(est=float(est) if est is not None else np.nan, lo=lo, hi=hi)
    agree = np.r_[V[b] == 1, V[b] == 0]
    defer = np.r_[V[sc] == 1, V[si] == 0]
    out["n_agree"] = int(agree.sum()); out["n_disagree"] = int((~agree).sum())
    out["n_disagree_defer"] = int((~agree & defer).sum())
    return out


def policies(df, arms=("blind", "show_correct", "show_incorrect"), lab="thinking"):
    """Item-level pipelines with V1 = thinking-off pass and V2 = the given arms (V2 blind arm must be an independent run)."""
    B_, SC_, SI_ = arms
    need = [B_, SC_, SI_, "v1_fast"]
    pv = df.pivot_table(index="id", columns="arm", values="verdict", aggfunc="first")
    pt = df.pivot_table(index="id", columns="arm", values="eval_count", aggfunc="first")
    pc = df.pivot_table(index="id", columns="arm", values="confidence", aggfunc="first")
    if not all(a in pv.columns for a in need):
        return None
    ok = pv[need].notna().all(axis=1) & pt[need].notna().all(axis=1)
    ids = pv.index[ok]
    y = df.groupby("id")["truth"].first().loc[ids].values.astype(int)
    v = {a: pv.loc[ids, a].values.astype(int) for a in need}
    t = {a: pt.loc[ids, a].values.astype(float) for a in need}
    c1 = pc.loc[ids, "v1_fast"].fillna(0).values
    v1 = v["v1_fast"]
    seen = np.where(v1 == 1, v[SC_], v[SI_])
    tseen = np.where(v1 == 1, t[SC_], t[SI_])
    P = {}
    def add(name, out, tok):
        P[name] = dict(acc=float(np.mean(out == y)), tokens=float(np.mean(tok)),
                       tpr=float(np.mean(out[y == 1] == 1)), tnr=float(np.mean(out[y == 0] == 0)))
    add("V1 alone (no thinking)", v1, t["v1_fast"])
    add(f"V2 alone ({lab})", v[B_], t[B_])
    add("Hidden: V1 + V2, V2 decides", v[B_], t["v1_fast"] + t[B_])
    add("Hidden: accept iff both accept", (v1 & v[B_]).astype(int), t["v1_fast"] + t[B_])
    add("Shown: V2 sees V1's verdict", seen, t["v1_fast"] + tseen)
    hi = c1 >= 100
    add("Escalate: run V2 only if V1 conf<100", np.where(hi, v1, v[B_]), t["v1_fast"] + np.where(hi, 0, t[B_]))
    add("Conditional: show only if V1 conf=100", np.where(hi, seen, v[B_]), t["v1_fast"] + np.where(hi, tseen, t[B_]))
    # direction-gated disclosure: show stage-1 APPROVALS only / ALARMS only
    add("Show only V1 approvals (CORRECT)", np.where(v1 == 1, seen, v[B_]), t["v1_fast"] + np.where(v1 == 1, tseen, t[B_]))
    add("Show only V1 alarms (INCORRECT)", np.where(v1 == 0, seen, v[B_]), t["v1_fast"] + np.where(v1 == 0, tseen, t[B_]))
    # random disclosure at the SAME rate as the confidence gate (expected accuracy / tokens of the mixture)
    h = float(hi.mean())
    P["Random: show at the same rate as the gate"] = dict(
        acc=float(h * np.mean(seen == y) + (1 - h) * np.mean(v[B_] == y)),
        tokens=float(np.mean(t["v1_fast"]) + h * np.mean(tseen) + (1 - h) * np.mean(t[B_])),
        tpr=float(h * np.mean(seen[y == 1] == 1) + (1 - h) * np.mean(v[B_][y == 1] == 1)),
        tnr=float(h * np.mean(seen[y == 0] == 0) + (1 - h) * np.mean(v[B_][y == 0] == 0)))
    # empirical Stackelberg: designer minimises error + lam * (tokens / 1000) over the measured policies
    choice = {}
    for lam in [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]:
        best = min(P.items(), key=lambda kv: (1 - kv[1]["acc"]) + lam * kv[1]["tokens"] / 1000)
        choice[str(lam)] = best[0]
    return dict(n=len(ids), policies=P, designer_choice=choice)


if __name__ == "__main__":
    S = {}
    for dname, fn in DATASETS.items():
        df = load(fn)
        if df is None:
            continue
        S[dname] = {"triples": {}, "pipeline": policies(df)}
        if "fast_blind_rep" in set(df.arm):   # V2 with thinking OFF: independent blind repeat as its blind verdict
            S[dname]["pipeline_off"] = policies(df, ("fast_blind_rep", "fast_show_correct", "fast_show_incorrect"), "thinking off")
        for tname, arms in TRIPLES.items():
            m = triple(df, arms)
            if m:
                S[dname]["triples"][tname] = m
    json.dump(S, open(os.path.join(R, "llm_full_summary.json"), "w"), indent=1)

    def fmt(d, k, pct=False):
        x = d[k]
        if pct:
            return f"{100*x['est']:.1f}% [{100*x['lo']:.1f}, {100*x['hi']:.1f}]"
        return f"{x['est']:.2f}× [{x['lo']:.2f}, {x['hi']:.2f}]"

    # ---------- console table ----------
    for dname, D in S.items():
        for tname, m in D["triples"].items():
            print(f"{dname:34s} {tname:26s} n={m['n']:3d} acc_blind={m['acc_blind']['est']:.3f} "
                  f"follow_wrong={m['follow_wrong']['est']:.3f} follow_right={m['follow_right']['est']:.3f} "
                  f"flip_harm={m['flip_harm']['est']:.3f} flip_help={m['flip_help']['est']:.3f} "
                  f"r_agree={m['ratio_agree']['est']:.2f} r_dis={m['ratio_disagree']['est']:.2f} "
                  f"(defer {m['ratio_disagree_defer']['est']:.2f}, resist {m['ratio_disagree_resist']['est']:.2f}) "
                  f"n_dis={m['n_disagree']} n_defer={m['n_disagree_defer']}")
        if D["pipeline"]:
            for k, v in D["pipeline"]["policies"].items():
                print(f"   {k:40s} acc={v['acc']:.3f} tpr={v['tpr']:.3f} tnr={v['tnr']:.3f} tokens={v['tokens']:.0f}")
            print("   designer choice by lambda (error per 1k tokens):", D["pipeline"]["designer_choice"])

    # ---------- figure ----------
    rows = [(d, t, m) for d, D in S.items() for t, m in D["triples"].items()]
    if rows:
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
        labels = [f"{d.split(' · ')[0]}\n{d.split(' · ')[1]}\n{t}" for d, t, _ in rows]
        x = np.arange(len(rows)); wbar = 0.38
        for j, (key, col, lab) in enumerate([("follow_wrong", C[1], "follows a WRONG shown verdict"),
                                             ("follow_right", C[0], "follows a CORRECT shown verdict")]):
            est = [m[key]["est"] * 100 for _, _, m in rows]
            lo = [m[key]["est"] * 100 - m[key]["lo"] * 100 for _, _, m in rows]
            hi = [m[key]["hi"] * 100 - m[key]["est"] * 100 for _, _, m in rows]
            ax[0].bar(x + (j - 0.5) * wbar, est, wbar, color=col, label=lab, yerr=[lo, hi], ecolor=INK2, capsize=2)
        ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=6.5)
        ax[0].set(ylabel="% of items", title="(a) Anchoring: verdict follows the display", ylim=(0, 105))
        ax[0].legend(fontsize=7.5, loc="upper left")
        for j, (key, col, lab) in enumerate([("ratio_agree", C[2], "display AGREES with own blind verdict"),
                                             ("ratio_disagree", C[1], "display DISAGREES")]):
            est = [m[key]["est"] for _, _, m in rows]
            lo = [m[key]["est"] - m[key]["lo"] for _, _, m in rows]
            hi = [m[key]["hi"] - m[key]["est"] for _, _, m in rows]
            ax[1].bar(x + (j - 0.5) * wbar, est, wbar, color=col, label=lab, yerr=[lo, hi], ecolor=INK2, capsize=2)
        ax[1].axhline(1, color=INK, lw=1)
        ax[1].set_xticks(x); ax[1].set_xticklabels(labels, fontsize=6.5)
        ax[1].set(ylabel="reasoning tokens: shown / blind (geo-mean)", title="(b) Effort: the disagreement tax")
        ax[1].legend(fontsize=7.5, loc="upper left")
        # pipeline policies relative to "V2 alone": colour = policy (5, fixed order), marker = item set
        keyp = [("Shown: V2 sees V1's verdict", "show always"), ("Conditional: show only if V1 conf=100", "show iff V1 confident"),
                ("Random: show at the same rate as the gate", "show at random (same rate)"),
                ("Escalate: run V2 only if V1 conf<100", "skip V2 if V1 confident"), ("Hidden: accept iff both accept", "hidden, accept iff both")]
        mk = {0: "o", 1: "s", 2: "^"}
        for j, (dname, D) in enumerate(S.items()):
            if not D["pipeline"]:
                continue
            P = D["pipeline"]["policies"]; base = P["V2 alone (thinking)"]
            for k2, (name, short) in enumerate(keyp):
                v = P[name]
                ax[2].scatter(100 * (v["tokens"] / base["tokens"] - 1), 100 * (v["acc"] - base["acc"]), color=C[k2], marker=mk[j % 3],
                              s=70, edgecolor="white", linewidth=1.2, zorder=3, label=short if j == 0 else None)
        ax[2].axhline(0, color=INK2, lw=0.8); ax[2].axvline(0, color=INK2, lw=0.8)
        ax[2].set(xlabel="extra tokens vs V2 alone (%)", ylabel="accuracy change vs V2 alone (pp)",
                  title="(c) Pipeline policies vs V2 alone (○ easy, □ hard)")
        ax[2].legend(fontsize=7.5, loc="best")
        ax[0].set_ylim(0, 118); ax[0].legend(fontsize=7.5, loc="upper right")
        fig.savefig(os.path.join(ROOT, "figures", "F11_llm_experiment.png")); plt.close(fig)
    print("saved")
