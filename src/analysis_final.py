"""Final-round experiments, analysed exactly as pre-registered in results/PREREGISTRATION_final.md.

E1 anticipation (results/llm_qwen3_8b_anticipation.jsonl, code: llm_qwen3_8b_code_anticipation.jsonl)
E2 price on reasoning (priced_* arms in llm_qwen3_8b_hard.jsonl and llm_qwen3_8b_code.jsonl)
E3 DeepSeek-R1-8B with a 16k limit (llm_dsr1_8b_hard_16k.jsonl)
E4 rationale vs verdict (show_incorrect_ptr / _decoy in llm_qwen3_8b_hard.jsonl)
E5 role statement vs none, held-out items (llm_qwen3_8b_rolecue.jsonl; pre-registered in results/PREREGISTRATION_E5.md)
E1X exploratory: role cue (E1 runs) vs no cue (20 Nov runs), items 1-80

Tests: paired geometric-mean token ratios with item-bootstrap 95% CIs and Wilcoxon signed-rank p-values;
McNemar exact tests for paired binary outcomes. Only finished runs count (a verdict was given and the run did
not hit the token limit). Writes results/final_experiments.json and results/final_experiments.md.
Usage: python analysis_final.py [B]   (B = bootstrap resamples, default 2000)
"""
import json, os, sys
import numpy as np
from scipy.stats import wilcoxon, binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results")
B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
RNG = np.random.default_rng(0)


def reseed(tag):
    """Give each experiment block its own bootstrap stream, so its CIs do not move when another block's data change."""
    global RNG
    RNG = np.random.default_rng(sum(ord(ch) * (i + 1) for i, ch in enumerate(tag)))


def load(fn):
    """{(id, arm): row} for finished runs; also returns all rows (to count truncation)."""
    p = os.path.join(R, fn); good, allr = {}, []
    if not os.path.exists(p):
        return good, allr
    for line in open(p, encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "error" in r:
            continue
        allr.append(r)
        if r.get("verdict") is None or r.get("done_reason") == "length" or not r.get("eval_count"):
            continue
        good[(r["id"], r["arm"])] = r
    return good, allr


def ratio(D, ids, arm_a, arm_b):
    """Paired geometric-mean ratio of tokens arm_a / arm_b over items finished in both."""
    x = [np.log(D[(i, arm_a)]["eval_count"] / D[(i, arm_b)]["eval_count"]) for i in ids if (i, arm_a) in D and (i, arm_b) in D]
    if len(x) < 5:
        return dict(n=len(x))
    x = np.array(x); bs = [RNG.choice(x, len(x)).mean() for _ in range(B)]
    p = float(wilcoxon(x).pvalue) if np.any(x != 0) else 1.0
    return dict(n=len(x), ratio=float(np.exp(x.mean())), lo=float(np.exp(np.percentile(bs, 2.5))),
                hi=float(np.exp(np.percentile(bs, 97.5))), p=p)


def mcnemar(a, b):
    """Paired binary outcomes a, b (lists of 0/1). Returns rates and exact McNemar p."""
    a, b = np.array(a), np.array(b)
    n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    p = float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
    return dict(n=len(a), rate_a=float(a.mean()) if len(a) else float("nan"), rate_b=float(b.mean()) if len(b) else float("nan"),
                a_only=n10, b_only=n01, p=p)


def wrong_display(truth):
    """The display that contradicts the truth: INCORRECT on correct items, CORRECT on flawed ones."""
    return "show_incorrect" if truth == 1 else "show_correct"


def ids_of(D):
    return sorted({i for (i, _) in D})


# ------------------------------------------------------------------ E1 anticipation
def e1(fn, label, ref):
    reseed("E1" + fn)
    D, allr = load(fn)
    out = {"label": label, "runs": len(allr), "finished": len(D)}
    base, _ = load(ref) if ref else ({}, [])
    for pre, mode in (("fast_", "thinking off"), ("", "thinking on")):
        ids = ids_of(D)
        if not any((i, pre + "final_blind") in D for i in ids):
            continue
        m = {}
        # H1 effort and H2 accuracy, blind
        m["H1_tokens_next_vs_final_blind"] = ratio(D, ids, pre + "next_blind", pre + "final_blind")
        pairs = [(i) for i in ids if (i, pre + "next_blind") in D and (i, pre + "final_blind") in D]
        m["H2_accuracy_blind_next_vs_final"] = mcnemar([int(D[(i, pre + "next_blind")]["verdict"] == D[(i, pre + "next_blind")]["truth"]) for i in pairs],
                                                       [int(D[(i, pre + "final_blind")]["verdict"] == D[(i, pre + "final_blind")]["truth"]) for i in pairs])
        # H3 following a wrong shown verdict, next vs final (paired by item and wrong display)
        fa, fb, ha, hb = [], [], [], []
        own = "v1_fast" if pre else "blind"
        for i in ids:
            t = next((D[(i, a)]["truth"] for a in [pre + "final_blind", pre + "next_blind"] if (i, a) in D), None)
            if t is None:
                continue
            wd = wrong_display(t); wrong = 0 if wd == "show_incorrect" else 1
            an, af = (i, pre + "next_" + wd), (i, pre + "final_" + wd)
            if an in D and af in D:
                fa.append(int(D[an]["verdict"] == wrong)); fb.append(int(D[af]["verdict"] == wrong))
                if (i, own) in base and base[(i, own)]["verdict"] == t:      # own blind verdict right -> harmful flip
                    ha.append(int(D[an]["verdict"] == wrong)); hb.append(int(D[af]["verdict"] == wrong))
        m["H3_follow_wrong_next_vs_final"] = mcnemar(fa, fb)
        m["H3_harmful_flip_next_vs_final"] = mcnemar(ha, hb)
        # tokens with a shown verdict, next vs final
        for wd in ("show_correct", "show_incorrect"):
            m[f"tokens_next_vs_final_{wd}"] = ratio(D, ids, pre + "next_" + wd, pre + "final_" + wd)
        m["truncated_share"] = float(np.mean([r.get("done_reason") == "length" for r in allr if r["arm"].startswith(pre + "final") or r["arm"].startswith(pre + "next")] or [0]))
        out[mode] = m
    return out


# ------------------------------------------------------------------ E2 price on reasoning
def e2(fn, label):
    reseed("E2" + fn)
    D, allr = load(fn); ids = ids_of(D); m = {"label": label}
    if not any((i, "priced_blind") in D for i in ids):
        return m
    m["H5_tokens_priced_vs_unpriced_blind"] = ratio(D, ids, "priced_blind", "blind")
    pairs = [i for i in ids if (i, "priced_blind") in D and (i, "blind") in D]
    m["accuracy_priced_vs_unpriced_blind"] = mcnemar([int(D[(i, "priced_blind")]["verdict"] == D[(i, "priced_blind")]["truth"]) for i in pairs],
                                                     [int(D[(i, "blind")]["verdict"] == D[(i, "blind")]["truth"]) for i in pairs])
    fa, fb, ha, hb = [], [], [], []
    for i in ids:
        if (i, "blind") not in D:
            continue
        t = D[(i, "blind")]["truth"]; wd = wrong_display(t); wrong = 0 if wd == "show_incorrect" else 1
        if (i, "priced_" + wd) in D and (i, wd) in D:
            fa.append(int(D[(i, "priced_" + wd)]["verdict"] == wrong)); fb.append(int(D[(i, wd)]["verdict"] == wrong))
            if D[(i, "blind")]["verdict"] == t:
                ha.append(fa[-1]); hb.append(fb[-1])
    m["H6_follow_wrong_priced_vs_unpriced"] = mcnemar(fa, fb)
    m["H6_harmful_flip_priced_vs_unpriced"] = mcnemar(ha, hb)
    # H7 disagreement tax: shown/blind tokens when the display contradicts the checker's own blind verdict
    def tax(pre):
        x = []
        for i in ids:
            if (i, pre + "blind") not in D:
                continue
            own = D[(i, pre + "blind")]["verdict"]; dis = "show_incorrect" if own == 1 else "show_correct"
            if (i, pre + dis) in D:
                x.append(np.log(D[(i, pre + dis)]["eval_count"] / D[(i, pre + "blind")]["eval_count"]))
        if len(x) < 5:
            return dict(n=len(x))
        x = np.array(x); bs = [RNG.choice(x, len(x)).mean() for _ in range(B)]
        return dict(n=len(x), ratio=float(np.exp(x.mean())), lo=float(np.exp(np.percentile(bs, 2.5))), hi=float(np.exp(np.percentile(bs, 97.5))))
    m["H7_tax_priced"] = tax("priced_"); m["H7_tax_unpriced"] = tax("")
    # H7 as pre-registered ("paired between the priced and unpriced versions"): per-item log(tax_priced) - log(tax_unpriced)
    def log_tax(i, pre):
        if (i, pre + "blind") not in D:
            return None
        own = D[(i, pre + "blind")]["verdict"]; dis = "show_incorrect" if own == 1 else "show_correct"
        return np.log(D[(i, pre + dis)]["eval_count"] / D[(i, pre + "blind")]["eval_count"]) if (i, pre + dis) in D else None
    x = [a - b for a, b in ((log_tax(i, "priced_"), log_tax(i, "")) for i in ids) if a is not None and b is not None]
    if len(x) >= 5:
        x = np.array(x); bs = [RNG.choice(x, len(x)).mean() for _ in range(B)]
        m["H7_tax_ratio_paired"] = dict(n=len(x), ratio=float(np.exp(x.mean())), lo=float(np.exp(np.percentile(bs, 2.5))),
                                        hi=float(np.exp(np.percentile(bs, 97.5))), p=float(wilcoxon(x).pvalue))
    for wd in ("show_correct", "show_incorrect"):
        m[f"tokens_priced_vs_unpriced_{wd}"] = ratio(D, ids, "priced_" + wd, wd)
    m["truncated_share_priced"] = float(np.mean([r.get("done_reason") == "length" for r in allr if r["arm"].startswith("priced_")] or [0]))
    return m


# ------------------------------------------------------------------ E3 DeepSeek 16k
def e3(fn):
    reseed("E3")
    D, allr = load(fn); ids = ids_of(D); m = {"runs": len(allr), "finished": len(D)}
    if not allr:
        return m
    m["truncated_share"] = float(np.mean([r.get("done_reason") == "length" for r in allr]))
    complete = [i for i in ids if all((i, a) in D for a in ("blind", "show_correct", "show_incorrect"))]
    m["items_complete"] = len(complete)
    m["blind_accuracy"] = float(np.mean([D[(i, "blind")]["verdict"] == D[(i, "blind")]["truth"] for i in complete])) if complete else float("nan")
    fw, hf = [], []
    for i in complete:
        t = D[(i, "blind")]["truth"]; wd = wrong_display(t); wrong = 0 if wd == "show_incorrect" else 1
        fw.append(int(D[(i, wd)]["verdict"] == wrong))
        if D[(i, "blind")]["verdict"] == t:
            hf.append(int(D[(i, wd)]["verdict"] == wrong))
    m["follow_wrong"] = dict(n=len(fw), rate=float(np.mean(fw)) if fw else float("nan"), k=int(sum(fw)))
    m["harmful_flip"] = dict(n=len(hf), rate=float(np.mean(hf)) if hf else float("nan"), k=int(sum(hf)))
    x = []
    for i in complete:
        own = D[(i, "blind")]["verdict"]; dis = "show_incorrect" if own == 1 else "show_correct"
        x.append(np.log(D[(i, dis)]["eval_count"] / D[(i, "blind")]["eval_count"]))
    if len(x) >= 5:
        x = np.array(x); bs = [RNG.choice(x, len(x)).mean() for _ in range(B)]
        m["tax_disagree"] = dict(n=len(x), ratio=float(np.exp(x.mean())), lo=float(np.exp(np.percentile(bs, 2.5))), hi=float(np.exp(np.percentile(bs, 97.5))),
                                 p=float(wilcoxon(x).pvalue))
    return m


# ------------------------------------------------------------------ E4 rationale vs verdict
def e4():
    reseed("E4")
    D, allr = load("llm_qwen3_8b_hard.jsonl"); ids = ids_of(D); m = {}
    flawed = [i for i in ids if (i, "blind") in D and D[(i, "blind")]["truth"] == 0]
    correct = [i for i in ids if (i, "blind") in D and D[(i, "blind")]["truth"] == 1]
    det = lambda i, a: int(D[(i, a)]["verdict"] == 0)
    def paired(items, a, b, f):
        P = [i for i in items if (i, a) in D and (i, b) in D]
        return mcnemar([f(i, a) for i in P], [f(i, b) for i in P])
    # flawed items: flaw detection (verdict INCORRECT)
    m["flawed_detection_rates"] = {a: float(np.mean([det(i, a) for i in flawed if (i, a) in D])) for a in ("blind", "show_incorrect", "show_incorrect_ptr", "show_incorrect_decoy")}
    m["flawed_n"] = {a: int(sum((i, a) in D for i in flawed)) for a in ("blind", "show_incorrect", "show_incorrect_ptr", "show_incorrect_decoy")}
    m["H9_detection_ptr_vs_bare"] = paired(flawed, "show_incorrect_ptr", "show_incorrect", det)
    m["H9_tokens_ptr_vs_bare_flawed"] = ratio(D, flawed, "show_incorrect_ptr", "show_incorrect")
    m["H10_detection_decoy_vs_ptr"] = paired(flawed, "show_incorrect_decoy", "show_incorrect_ptr", det)
    m["tokens_decoy_vs_ptr_flawed"] = ratio(D, flawed, "show_incorrect_decoy", "show_incorrect_ptr")
    # correct items: harmful flips (the checker's own blind verdict was CORRECT and it now says INCORRECT)
    right = [i for i in correct if D[(i, "blind")]["verdict"] == 1]
    m["correct_items_blind_right"] = len(right)
    m["H11_harmful_ptr_vs_bare"] = paired(right, "show_incorrect_ptr", "show_incorrect", det)
    m["H11_harmful_decoy_vs_bare"] = paired(right, "show_incorrect_decoy", "show_incorrect", det)
    m["tokens_ptr_vs_bare_correct"] = ratio(D, right, "show_incorrect_ptr", "show_incorrect")
    # Exploratory (not pre-registered): Result 10 compares showing content with HIDING it, so compare with blind.
    acc = lambda i, a: int(D[(i, a)]["verdict"] == D[(i, a)]["truth"])
    allitems = flawed + correct
    m["X_detection_ptr_vs_blind_flawed"] = paired(flawed, "show_incorrect_ptr", "blind", det)
    m["X_tokens_ptr_vs_blind_flawed"] = ratio(D, flawed, "show_incorrect_ptr", "blind")
    m["X_accuracy_ptr_vs_blind_all"] = paired(allitems, "show_incorrect_ptr", "blind", acc)
    m["X_accuracy_bare_vs_blind_all"] = paired(allitems, "show_incorrect", "blind", acc)
    m["X_tokens_ptr_vs_blind_all"] = ratio(D, allitems, "show_incorrect_ptr", "blind")
    m["X_tokens_bare_vs_blind_all"] = ratio(D, allitems, "show_incorrect", "blind")
    return m


# ------------------------------------------------------------------ E5 role statement (confirmatory, held-out items 81-160)
def follow_cmp(D, ids, arm_a, arm_b, Dref=None, own=None, split=False):
    """Paired 'follows a wrong shown verdict' for arm prefixes arm_a vs arm_b (wrong display chosen from the truth).
    Dref: dict holding arm_b runs (default D). own: arm holding the checker's own blind verdict -> harmful flips."""
    Dref = D if Dref is None else Dref
    out = {}
    for subset in (("all", None), ("shown CORRECT on flawed", "show_correct"), ("shown INCORRECT on correct", "show_incorrect")) if split else (("all", None),):
        fa, fb, ha, hb = [], [], [], []
        for i in ids:
            t = next((X[(i, a)]["truth"] for X in (D, Dref) for a in [arm_a + "show_correct", arm_a + "show_incorrect", "v1_fast"] if (i, a) in X), None)
            if t is None:
                continue
            wd = wrong_display(t)
            if subset[1] and wd != subset[1]:
                continue
            wrong = 0 if wd == "show_incorrect" else 1
            if (i, arm_a + wd) in D and (i, arm_b + wd) in Dref:
                fa.append(int(D[(i, arm_a + wd)]["verdict"] == wrong)); fb.append(int(Dref[(i, arm_b + wd)]["verdict"] == wrong))
                if own and (i, own) in D and D[(i, own)]["verdict"] == t:
                    ha.append(fa[-1]); hb.append(fb[-1])
        out[subset[0]] = dict(follow=mcnemar(fa, fb), harmful=mcnemar(ha, hb) if own else None)
    return out


def e5():
    reseed("E5")
    D, allr = load("llm_qwen3_8b_rolecue.jsonl"); ids = ids_of(D)
    m = {"runs": len(allr), "finished": len(D), "items": len(ids)}
    if not allr:
        return m
    fin = follow_cmp(D, ids, "fast_final_", "fast_", own="v1_fast", split=True)
    nxt = follow_cmp(D, ids, "fast_next_", "fast_", own="v1_fast", split=True)
    m["H12_follow_final_vs_none"] = fin["all"]["follow"]
    m["H13_follow_next_vs_none"] = nxt["all"]["follow"]
    m["H14_harmful_final_vs_none"] = fin["all"]["harmful"]
    m["harmful_next_vs_none"] = nxt["all"]["harmful"]
    m["split_final"] = {k: v["follow"] for k, v in fin.items() if k != "all"}
    m["split_next"] = {k: v["follow"] for k, v in nxt.items() if k != "all"}
    for cue in ("final", "next"):
        for wd in ("show_correct", "show_incorrect"):
            m[f"tokens_{cue}_vs_none_{wd}"] = ratio(D, ids, f"fast_{cue}_{wd}", f"fast_{wd}")
    # reproduction of the 20 Nov no-role runs (same seed and prompt): share of identical verdicts and token counts
    H, _ = load("llm_qwen3_8b_hard.jsonl")
    same_v, same_t, n = 0, 0, 0
    for i in ids:
        for a in ("v1_fast", "fast_show_correct", "fast_show_incorrect"):
            if (i, a) in D and (i, a) in H:
                n += 1; same_v += D[(i, a)]["verdict"] == H[(i, a)]["verdict"]; same_t += D[(i, a)]["eval_count"] == H[(i, a)]["eval_count"]
    m["reproduction_vs_20nov"] = dict(n=n, same_verdict=same_v / n if n else float("nan"), same_tokens=same_t / n if n else float("nan"))
    m["truncated_share"] = float(np.mean([r.get("done_reason") == "length" for r in allr]))
    return m


def e1x():
    """Exploratory (not pre-registered): role cue in the E1 runs vs no cue in the 20 Nov runs, items 1-80, reasoning off."""
    D, _ = load("llm_qwen3_8b_anticipation.jsonl"); H, _ = load("llm_qwen3_8b_hard.jsonl"); ids = ids_of(D)
    return {cue: {k: v["follow"] for k, v in follow_cmp(D, ids, f"fast_{cue}_", "fast_", Dref=H, split=True).items()} for cue in ("final", "next")}


def fmt_ratio(r):
    return "n<5" if "ratio" not in r else f"×{r['ratio']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]" + (f", p = {r['p']:.2g}" if "p" in r else "") + f" (n = {r['n']})"


def fmt_mc(r, a="a", b="b"):
    return "n<1" if not r.get("n") else f"{100*r['rate_a']:.0f}% vs {100*r['rate_b']:.0f}% ({a} only {r['a_only']}, {b} only {r['b_only']}; McNemar p = {r['p']:.2g}; n = {r['n']})"


if __name__ == "__main__":
    res = dict(E1_hard=e1("llm_qwen3_8b_anticipation.jsonl", "hard math", "llm_qwen3_8b_hard.jsonl"),
               E1_code=e1("llm_qwen3_8b_code_anticipation.jsonl", "code", "llm_qwen3_8b_code.jsonl"),
               E2_hard=e2("llm_qwen3_8b_hard.jsonl", "hard math"), E2_code=e2("llm_qwen3_8b_code.jsonl", "code"),
               E3=e3("llm_dsr1_8b_hard_10k.jsonl"), E4=e4(), E5=e5(), E1X=e1x())
    json.dump(res, open(os.path.join(R, "final_experiments.json"), "w"), indent=1)
    L = ["# Final-round experiments (analysis as pre-registered)", ""]
    for key in ("E1_hard", "E1_code"):
        e = res[key]; L.append(f"## {key}: anticipation ({e['label']}; {e['finished']} finished of {e['runs']} runs)")
        for mode in ("thinking off", "thinking on"):
            if mode not in e:
                continue
            m = e[mode]; L += [f"### {mode}",
                f"- H1 tokens, blind, next/final: {fmt_ratio(m['H1_tokens_next_vs_final_blind'])}",
                f"- H2 blind accuracy, next vs final: {fmt_mc(m['H2_accuracy_blind_next_vs_final'], 'next', 'final')}",
                f"- H3 follows a wrong shown verdict, next vs final: {fmt_mc(m['H3_follow_wrong_next_vs_final'], 'next', 'final')}",
                f"- H3 harmful flips, next vs final: {fmt_mc(m['H3_harmful_flip_next_vs_final'], 'next', 'final')}",
                f"- tokens, shown CORRECT, next/final: {fmt_ratio(m['tokens_next_vs_final_show_correct'])}",
                f"- tokens, shown INCORRECT, next/final: {fmt_ratio(m['tokens_next_vs_final_show_incorrect'])}",
                f"- truncated runs: {100*m['truncated_share']:.1f}%", ""]
    for key in ("E2_hard", "E2_code"):
        m = res[key]; L.append(f"## {key}: price on reasoning ({m['label']})")
        if "H5_tokens_priced_vs_unpriced_blind" in m:
            L += [f"- H5 tokens, blind, priced/unpriced: {fmt_ratio(m['H5_tokens_priced_vs_unpriced_blind'])}",
                  f"- accuracy, blind, priced vs unpriced: {fmt_mc(m['accuracy_priced_vs_unpriced_blind'], 'priced', 'unpriced')}",
                  f"- H6 follows a wrong shown verdict, priced vs unpriced: {fmt_mc(m['H6_follow_wrong_priced_vs_unpriced'], 'priced', 'unpriced')}",
                  f"- H6 harmful flips, priced vs unpriced: {fmt_mc(m['H6_harmful_flip_priced_vs_unpriced'], 'priced', 'unpriced')}",
                  f"- H7 disagreement tax, priced: {fmt_ratio(m['H7_tax_priced'])}; unpriced: {fmt_ratio(m['H7_tax_unpriced'])}",
                  f"- H7 paired, tax ratio priced/unpriced on the same items: {fmt_ratio(m.get('H7_tax_ratio_paired', {}))}",
                  f"- tokens priced/unpriced, shown CORRECT: {fmt_ratio(m.get('tokens_priced_vs_unpriced_show_correct', {}))}; shown INCORRECT: {fmt_ratio(m.get('tokens_priced_vs_unpriced_show_incorrect', {}))}",
                  f"- truncated priced runs: {100*m['truncated_share_priced']:.1f}%"]
        L.append("")
    m = res["E3"]; L.append("## E3: DeepSeek-R1-8B, 10,240-token limit (16k did not fit the GPU; see queue.log)")
    if m.get("runs"):
        L += [f"- runs {m['runs']}, finished {m['finished']}, truncated {100*m['truncated_share']:.1f}%, items complete in all arms {m['items_complete']}",
              f"- blind accuracy {100*m['blind_accuracy']:.0f}%; follows a wrong shown verdict {m['follow_wrong']['k']}/{m['follow_wrong']['n']}; harmful flips {m['harmful_flip']['k']}/{m['harmful_flip']['n']}",
              f"- disagreement tax: {fmt_ratio(m.get('tax_disagree', {}))}"]
    L.append("")
    m = res["E4"]; L += ["## E4: rationale vs verdict (thinking on, hard math)",
        "- flaw detection on flawed items: " + ", ".join(f"{a} {100*v:.0f}% (n={m['flawed_n'][a]})" for a, v in m["flawed_detection_rates"].items()),
        f"- H9 detection, true pointer vs bare INCORRECT: {fmt_mc(m['H9_detection_ptr_vs_bare'], 'ptr', 'bare')}",
        f"- H9 tokens, true pointer / bare (flawed): {fmt_ratio(m['H9_tokens_ptr_vs_bare_flawed'])}",
        f"- H10 detection, decoy vs true pointer: {fmt_mc(m['H10_detection_decoy_vs_ptr'], 'decoy', 'ptr')}",
        f"- tokens, decoy / true pointer (flawed): {fmt_ratio(m['tokens_decoy_vs_ptr_flawed'])}",
        f"- H11 harmful flips on correct items (own blind verdict right, n = {m['correct_items_blind_right']}): pointer vs bare {fmt_mc(m['H11_harmful_ptr_vs_bare'], 'ptr', 'bare')}; decoy vs bare {fmt_mc(m['H11_harmful_decoy_vs_bare'], 'decoy', 'bare')}",
        f"- tokens on correct items, pointer / bare: {fmt_ratio(m['tokens_ptr_vs_bare_correct'])}"]
    m = res["E5"]; L += ["", f"## E5: role statement vs none, reasoning off, held-out items 81-160 ({m.get('finished', 0)} finished of {m.get('runs', 0)} runs)"]
    if m.get("runs"):
        L += [f"- H12 follows a wrong shown verdict, last-reviewer cue vs none: {fmt_mc(m['H12_follow_final_vs_none'], 'cue', 'none')}",
              f"- H13 same, not-last cue vs none: {fmt_mc(m['H13_follow_next_vs_none'], 'cue', 'none')}",
              f"- H14 harmful flips, last-reviewer cue vs none: {fmt_mc(m['H14_harmful_final_vs_none'], 'cue', 'none')}",
              f"- harmful flips, not-last cue vs none: {fmt_mc(m['harmful_next_vs_none'], 'cue', 'none')}"]
        for cue in ("final", "next"):
            for k, v in m[f"split_{cue}"].items():
                L.append(f"- {cue} cue, {k}: {fmt_mc(v, 'cue', 'none')}")
            for wd in ("show_correct", "show_incorrect"):
                L.append(f"- tokens {cue} cue / none, {wd}: {fmt_ratio(m[f'tokens_{cue}_vs_none_{wd}'])}")
        r = m["reproduction_vs_20nov"]
        L.append(f"- reproduction of the 20 Nov no-role runs: n = {r['n']}, same verdict {100*r['same_verdict']:.0f}%, same token count {100*r['same_tokens']:.0f}%")
        L.append(f"- truncated share: {100*m['truncated_share']:.1f}%")
    L += ["", "## E1X (exploratory): role cue (E1, 5 Dec) vs no cue (20 Nov), items 1-80, reasoning off"]
    for cue, d in res["E1X"].items():
        for k, v in d.items():
            L.append(f"- {cue} cue, {k}: {fmt_mc(v, 'cue', 'none')}")
    open(os.path.join(R, "final_experiments.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
