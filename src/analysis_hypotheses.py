"""Pre-specified hypothesis tests for the randomized-display experiments (all within-item, paired).

H1 anchoring        : a WRONG display moves the verdict toward it more often than away
                      (exact McNemar on blind vs shown verdict, items where the display is wrong).
H1b correction      : a CORRECT display moves the verdict toward it (same test, display right).
H2 disagreement tax : tokens(shown)/tokens(blind) > 1 when the display contradicts V2's own blind verdict.
H3 free-riding      : tokens(shown)/tokens(blind) < 1 when the display agrees with V2's own blind verdict.
H4 compute price    : (a) priced blind tokens < unpriced blind tokens; (b) under price, agreement ratio < 1.
H5 thinking         : wrong-display follow-rate is higher with thinking OFF than ON (paired by item).
H6 rationale        : relative to a bare INCORRECT verdict, a TRUE error-step pointer (a) raises accuracy on
                      flawed items and (b) lowers tokens there; (c) a DECOY pointer does not raise accuracy.
Wilcoxon signed-rank on per-item log token ratios; exact binomial McNemar for verdict changes; Holm
correction across the family; item-bootstrap 95% CIs for effect sizes. Truncated outputs (hit the token
cap) are excluded in the primary analysis; the sensitivity analysis keeps them with tokens = cap.
Writes results/hypothesis_tests.json and results/hypothesis_tests.md."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results")
rng = np.random.default_rng(0)
FILES = {"Qwen3-8B easy": "llm_qwen3_8b_math.jsonl", "Qwen3-8B hard": "llm_qwen3_8b_hard.jsonl",
         "Qwen3-8B code": "llm_qwen3_8b_code.jsonl",
         "DeepSeek-R1-8B hard": "llm_dsr1_8b_hard.jsonl", "DeepSeek-R1-8B code": "llm_dsr1_8b_code.jsonl"}


def load(fn, keep_truncated=False):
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
    rows = [r for r in rows if "error" not in r and r.get("eval_count")]
    if not keep_truncated:
        rows = [r for r in rows if r.get("verdict") is not None and r.get("done_reason") != "length"]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    V = df.pivot_table(index="id", columns="arm", values="verdict", aggfunc="first")
    T = df.pivot_table(index="id", columns="arm", values="eval_count", aggfunc="first")
    y = df.groupby("id")["truth"].first()
    # keep_truncated: an item whose every arm was truncated has no verdict at all and drops out of V; align on V's items
    T = T.reindex(V.index); y = y.reindex(V.index)
    return V, T, y


def boot(f, n, B=2000):
    vals = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        v = f(i)
        if np.isfinite(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def mcnemar_toward(V, y, blind, shows, display_right):
    """counts of items where the verdict moves TOWARD the display (b) vs AWAY from it (c)."""
    toward = away = 0
    for arm, val in shows:
        if arm not in V or blind not in V:
            continue
        m = V[[blind, arm]].notna().all(axis=1)
        b = V.loc[m, blind].astype(int); s = V.loc[m, arm].astype(int); yy = y.loc[m].astype(int)
        right = (yy == val)
        sel = right if display_right else ~right
        toward += int(((b != val) & (s == val) & sel).sum())
        away += int(((b == val) & (s != val) & sel).sum())
    n = toward + away
    p = binomtest(toward, n, 0.5, alternative="greater").pvalue if n else np.nan
    return toward, away, p


def ratio_test(V, T, blind, shows, agree, alternative):
    logs = []
    for arm, val in shows:
        if arm not in V or blind not in V:
            continue
        m = V[[blind, arm]].notna().all(axis=1) & T[[blind, arm]].notna().all(axis=1)
        a = (V.loc[m, blind].astype(int) == val)
        sel = a if agree else ~a
        lr = np.log(T.loc[m, arm][sel] / T.loc[m, blind][sel]).values
        logs.append(lr)
    lr = np.concatenate(logs) if logs else np.array([])
    if len(lr) < 6:
        return None
    p = wilcoxon(lr, alternative=alternative).pvalue
    lo, hi = boot(lambda i: np.exp(np.mean(lr[i])), len(lr))
    return dict(n=int(len(lr)), ratio=float(np.exp(lr.mean())), lo=lo, hi=hi, p=float(p))


def follow_rate(V, y, blind, shows):
    num = den = 0
    for arm, val in shows:
        if arm not in V:
            continue
        m = V[arm].notna()
        wrong = (y.loc[m].astype(int) != val)
        num += int((V.loc[m, arm][wrong].astype(int) == val).sum()); den += int(wrong.sum())
    return num, den


def run(keep_truncated=False):
    out = {}
    for name, fn in FILES.items():
        L = load(fn, keep_truncated)
        if L is None:
            continue
        V, T, y = L
        res = {}
        think = [("show_correct", 1), ("show_incorrect", 0)]
        fast = [("fast_show_correct", 1), ("fast_show_incorrect", 0)]
        priced = [("priced_show_correct", 1), ("priced_show_incorrect", 0)]
        for tag, blind, shows in [("thinking", "blind", think), ("non-thinking", "v1_fast", fast), ("priced", "priced_blind", priced)]:
            if blind not in V or not all(a in V for a, _ in shows):
                continue
            t, a_, p = mcnemar_toward(V, y, blind, shows, display_right=False)
            t2, a2, p2 = mcnemar_toward(V, y, blind, shows, display_right=True)
            fnum, fden = follow_rate(V, y, blind, shows)
            res[tag] = dict(
                H1_wrong_display=dict(toward=t, away=a_, p=p),
                H1b_correct_display=dict(toward=t2, away=a2, p=p2),
                follow_wrong=dict(k=fnum, n=fden, rate=fnum / fden if fden else np.nan),
                H2_disagree=ratio_test(V, T, blind, shows, agree=False, alternative="greater"),
                H3_agree=ratio_test(V, T, blind, shows, agree=True, alternative="less"))
        if "priced_blind" in T and "blind" in T:
            m = T[["priced_blind", "blind"]].notna().all(axis=1)
            lr = np.log(T.loc[m, "priced_blind"] / T.loc[m, "blind"]).values
            if len(lr) >= 6:
                lo, hi = boot(lambda i: np.exp(np.mean(lr[i])), len(lr))
                res["H4a_price_effect"] = dict(n=int(len(lr)), ratio=float(np.exp(lr.mean())), lo=lo, hi=hi,
                                               p=float(wilcoxon(lr, alternative="less").pvalue))
        if "v1_fast" in V and "fast_show_incorrect" in V and "show_incorrect" in V:
            # H5: per-item wrong-display follow, thinking vs non-thinking (paired over item-displays)
            pairs = []
            for (ta, val), (fa, _) in zip(think, fast):
                m = V[[ta, fa]].notna().all(axis=1)
                wrong = (y.loc[m].astype(int) != val)
                ft = (V.loc[m, ta][wrong].astype(int) == val).astype(int).values
                ff = (V.loc[m, fa][wrong].astype(int) == val).astype(int).values
                pairs.append(np.c_[ft, ff])
            P = np.vstack(pairs) if pairs else np.zeros((0, 2))
            b = int(((P[:, 1] == 1) & (P[:, 0] == 0)).sum()); c = int(((P[:, 1] == 0) & (P[:, 0] == 1)).sum())
            res["H5_thinking_reduces_anchoring"] = dict(n=int(len(P)), follow_think=float(P[:, 0].mean()) if len(P) else np.nan,
                                                       follow_nothink=float(P[:, 1].mean()) if len(P) else np.nan,
                                                       discordant_nothink_only=b, discordant_think_only=c,
                                                       p=float(binomtest(b, b + c, 0.5, alternative="greater").pvalue) if b + c else np.nan)
        if all(a in V for a in ["show_incorrect", "show_incorrect_ptr", "show_incorrect_decoy"]):
            flawed = y.astype(int) == 0
            def acc_on(arm, mask):
                m = V[arm].notna() & mask
                return (V.loc[m, arm].astype(int) == y.loc[m].astype(int)).values, m
            out6 = {}
            for k, arm in [("ptr", "show_incorrect_ptr"), ("decoy", "show_incorrect_decoy")]:
                m = V[["show_incorrect", arm]].notna().all(axis=1) & flawed
                base = (V.loc[m, "show_incorrect"].astype(int) == 0).astype(int).values
                new = (V.loc[m, arm].astype(int) == 0).astype(int).values
                b = int(((new == 1) & (base == 0)).sum()); c = int(((new == 0) & (base == 1)).sum())
                lrt = np.log(T.loc[m, arm] / T.loc[m, "show_incorrect"]).values
                out6[k] = dict(n=int(m.sum()), acc_bare=float(base.mean()), acc_arm=float(new.mean()), gained=b, lost=c,
                               p_acc=float(binomtest(b, b + c, 0.5, alternative="greater").pvalue) if b + c else np.nan,
                               token_ratio=float(np.exp(lrt.mean())) if len(lrt) else np.nan,
                               p_tokens_less=float(wilcoxon(lrt, alternative="less").pvalue) if len(lrt) >= 6 else np.nan)
                # on fully correct items the pointer is misleading: false rejections
                mc = V[["blind", arm]].notna().all(axis=1) & ~flawed
                out6[k]["false_reject_correct_items"] = float((V.loc[mc, arm].astype(int) == 0).mean()) if mc.sum() else np.nan
                out6[k]["false_reject_bare_verdict"] = float((V.loc[mc, "show_incorrect"].astype(int) == 0).mean()) if mc.sum() else np.nan
            res["H6_rationale"] = out6
        out[name] = res
    return out


def holm(pvals):
    items = sorted([(p, k) for k, p in pvals.items() if p == p])
    m = len(items); adj = {}; running = 0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p)); adj[k] = running
    return adj


if __name__ == "__main__":
    prim = run(False); sens = run(True)
    # family of primary p-values
    fam = {}
    for d, res in prim.items():
        for tag in ("thinking", "non-thinking", "priced"):
            if tag in res:
                fam[f"{d}|{tag}|H1"] = res[tag]["H1_wrong_display"]["p"]
                for h in ("H2_disagree", "H3_agree"):
                    if res[tag][h]:
                        fam[f"{d}|{tag}|{h}"] = res[tag][h]["p"]
        for h in ("H4a_price_effect", "H5_thinking_reduces_anchoring"):
            if h in res:
                fam[f"{d}|{h}"] = res[h]["p"]
        if "H6_rationale" in res:
            for k in ("ptr", "decoy"):
                fam[f"{d}|H6_{k}_acc"] = res["H6_rationale"][k]["p_acc"]
                fam[f"{d}|H6_{k}_tokens"] = res["H6_rationale"][k]["p_tokens_less"]
    adj = holm(fam)
    json.dump(dict(primary=prim, sensitivity_truncated_kept=sens, holm_adjusted=adj), open(os.path.join(R, "hypothesis_tests.json"), "w"), indent=1, default=float)
    lines = ["| Test | estimate | n | p (raw) | p (Holm) |", "|---|---|---|---|---|"]
    def fmtp(p):
        return "–" if p != p else ("<0.001" if p < 0.001 else f"{p:.3f}")
    for d, res in prim.items():
        for tag in ("thinking", "non-thinking", "priced"):
            if tag not in res:
                continue
            r = res[tag]; h1 = r["H1_wrong_display"]; fw = r["follow_wrong"]
            lines.append(f"| {d} · {tag} · H1 wrong display moves verdict toward it | follow-rate {fw['rate']*100:.1f}% ({fw['k']}/{fw['n']}); toward {h1['toward']} vs away {h1['away']} | {fw['n']} | {fmtp(h1['p'])} | {fmtp(adj.get(f'{d}|{tag}|H1', np.nan))} |")
            for h, lab in (("H2_disagree", "H2 tokens when display disagrees"), ("H3_agree", "H3 tokens when display agrees")):
                x = r[h]
                if x:
                    lines.append(f"| {d} · {tag} · {lab} | ×{x['ratio']:.2f} [{x['lo']:.2f}, {x['hi']:.2f}] | {x['n']} | {fmtp(x['p'])} | {fmtp(adj.get(f'{d}|{tag}|{h}', np.nan))} |")
        if "H4a_price_effect" in res:
            x = res["H4a_price_effect"]
            lines.append(f"| {d} · H4a price instruction lowers blind tokens | ×{x['ratio']:.2f} [{x['lo']:.2f}, {x['hi']:.2f}] | {x['n']} | {fmtp(x['p'])} | {fmtp(adj.get(f'{d}|H4a_price_effect', np.nan))} |")
        if "H5_thinking_reduces_anchoring" in res:
            x = res["H5_thinking_reduces_anchoring"]
            lines.append(f"| {d} · H5 wrong-display follow: thinking off vs on | {x['follow_nothink']*100:.1f}% vs {x['follow_think']*100:.1f}% | {x['n']} | {fmtp(x['p'])} | {fmtp(adj.get(f'{d}|H5_thinking_reduces_anchoring', np.nan))} |")
        if "H6_rationale" in res:
            for k, lab in (("ptr", "true error-step pointer"), ("decoy", "decoy pointer")):
                x = res["H6_rationale"][k]
                lines.append(f"| {d} · H6 {lab} vs bare INCORRECT (flawed items): accuracy | {x['acc_bare']*100:.1f}% → {x['acc_arm']*100:.1f}% | {x['n']} | {fmtp(x['p_acc'])} | {fmtp(adj.get(f'{d}|H6_{k}_acc', np.nan))} |")
                lines.append(f"| {d} · H6 {lab}: tokens vs bare verdict | ×{x['token_ratio']:.2f} | {x['n']} | {fmtp(x['p_tokens_less'])} | {fmtp(adj.get(f'{d}|H6_{k}_tokens', np.nan))} |")
                lines.append(f"| {d} · H6 {lab}: false rejections of correct items | {x['false_reject_correct_items']*100:.1f}% (bare verdict {x['false_reject_bare_verdict']*100:.1f}%) | – | – | – |")
    md = "\n".join(lines)
    open(os.path.join(R, "hypothesis_tests.md"), "w", encoding="utf-8").write(md)
    print(md)
