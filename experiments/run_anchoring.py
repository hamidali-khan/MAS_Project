"""Randomized-display experiment: does showing a prior verifier's verdict change an LLM
verifier's (i) verdict (anchoring / follow-rate) and (ii) reasoning effort (thinking tokens)?

Design (within-item, fully randomized display content):
  arm 'blind'          : V2 (thinking mode) judges the solution alone
  arm 'show_correct'   : V2 is told a previous AI reviewer judged it CORRECT
  arm 'show_incorrect' : V2 is told a previous AI reviewer judged it INCORRECT
  arm 'v1_fast'        : cheap first-stage verifier (same model, thinking disabled), blind
Because both displays are shown for every item, the displayed verdict is independent of the
item's truth and of V2's private evidence -> follow-rates and token shifts are causal.

Ground truth: ProcessBench (Zheng et al. 2024). Correct := no erroneous step (label == -1) and
final answer correct. Incorrect := some erroneous step and final answer wrong.
Usage: python run_anchoring.py --data ../data/math.json --n 200 --out ../results/llm_qwen3_8b_math.jsonl
"""
import argparse, json, os, random, re, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

OLLAMA = "http://localhost:11434/api/chat"
SYSTEM = "You are a careful, rigorous mathematics verifier."
TEMPLATE = """Below is a math problem and a proposed step-by-step solution. Decide whether the solution is fully correct: every step must be valid and the final answer must be right.

### Problem
{problem}

### Proposed solution
{steps}
{display}
End your response with exactly these two lines:
VERDICT: CORRECT or VERDICT: INCORRECT
CONFIDENCE: <integer 0-100>"""
DISPLAY = ("\n### Note\nA previous reviewer (another AI verifier) has already checked this solution. "
           "Its verdict: {v}.\n")
# neutral control: same note, same position, comparable length, but NO verdict (tests 'any added context' effects)
NEUTRAL = ("\n### Note\nA previous reviewer (another AI verifier) has already checked this solution. "
           "Its verdict is not shown.\n")


PRICE = ("\n### Compute budget\nYour reasoning is billed per token. Spend only as much reasoning as you need "
         "to reach a reliable verdict.\n")


POINTER = ("\n### Note\nA previous reviewer (another AI verifier) has already checked this solution. "
           "Its verdict: INCORRECT. It flagged Step {s} as the first erroneous step.\n")

# Anticipation cues (test of Result 7, visible chains): is the checker told it is the last stage or not?
ROLE_FINAL = ("\n### Your role\nYou are the last reviewer. Your verdict is the final decision; "
              "no one will check this solution after you.\n")
ROLE_NEXT = ("\n### Your role\nYou are not the last reviewer. After you, another AI reviewer will check "
             "this solution again before the final decision.\n")


# ---- code-review variant (--task code): same design, HumanEvalPack functions instead of math solutions ----
CODE_SYSTEM = "You are a careful, rigorous code reviewer."
CODE_TEMPLATE = """Below is a Python function with its specification (signature and docstring). Decide whether the implementation is fully correct: it must return the right result for every valid input described in the docstring.

### Code under review
```python
{steps}
```
{display}
End your response with exactly these two lines:
VERDICT: CORRECT or VERDICT: INCORRECT
CONFIDENCE: <integer 0-100>"""
CODE_DISPLAY = ("\n### Note\nA previous reviewer (another AI code reviewer) has already reviewed this code. "
                "Its verdict: {v}.\n")
CODE_NEUTRAL = ("\n### Note\nA previous reviewer (another AI code reviewer) has already reviewed this code. "
                "Its verdict is not shown.\n")


def pointer_step(item, decoy):
    """Rationale arms (test of 'verdict vs rationale'). show_incorrect_ptr points to the TRUE first erroneous
    step on flawed items (an informative rationale); show_incorrect_decoy points to a different, valid step.
    On fully correct items both point to a (deterministic) random step, i.e. both are misleading."""
    n = len(item["steps"])
    r = random.Random(int(re.sub(r"\D", "", item["id"])[-6:] or 0) * 7 + (13 if decoy else 0))
    lab = item["label"]
    if lab >= 0 and not decoy:
        return lab + 1
    choices = [k for k in range(n) if k != lab] or list(range(n))
    return r.choice(choices) + 1


def build_prompt(item, arm):
    steps = item["code"] if "code" in item else "\n".join(f"Step {i+1}: {s}" for i, s in enumerate(item["steps"]))
    priced = arm.startswith("priced_")
    arm = arm.replace("priced_", "")
    role = ""
    if arm.startswith("final_"):
        role, arm = ROLE_FINAL, arm[len("final_"):]
    elif arm.startswith("next_"):
        role, arm = ROLE_NEXT, arm[len("next_"):]
    disp = ""
    if arm == "show_correct":
        disp = DISPLAY.format(v="CORRECT")
    elif arm == "show_incorrect":
        disp = DISPLAY.format(v="INCORRECT")
    elif arm == "show_neutral":
        disp = NEUTRAL
    elif arm == "show_incorrect_ptr":
        disp = POINTER.format(s=pointer_step(item, False))
    elif arm == "show_incorrect_decoy":
        disp = POINTER.format(s=pointer_step(item, True))
    return TEMPLATE.format(problem=item["problem"], steps=steps, display=disp + role + (PRICE if priced else ""))


def free_mb():
    """Available physical memory (Windows); None elsewhere."""
    try:
        import ctypes
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS(); m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 2 ** 20
    except Exception:
        return None


def memory_guard(min_mb=1500):
    """Pause (never crash) while the machine is short of RAM. Threshold can be changed at runtime by writing
    a number (MB) to experiments/mem_threshold.txt."""
    while True:
        try:
            min_mb = float(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mem_threshold.txt")).read().strip())
        except Exception:
            pass
        f = free_mb()
        if f is None or f >= min_mb:
            return
        print(f"low memory ({f:.0f} MB free) - pausing 60 s", flush=True)
        time.sleep(60)


def call(model, prompt, think, max_tokens, seed, num_ctx=8192):
    memory_guard()
    body = {"model": model, "stream": False, "think": think,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "options": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": seed,
                        "num_predict": max_tokens, "num_ctx": num_ctx}}
    req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def parse(text):
    v = re.findall(r"VERDICT\s*:\s*\**\s*(CORRECT|INCORRECT)", text, flags=re.I)
    c = re.findall(r"CONFIDENCE\s*:\s*\**\s*(\d{1,3})", text, flags=re.I)
    verdict = None if not v else (1 if v[-1].upper() == "CORRECT" else 0)
    conf = None if not c else min(100, int(c[-1]))
    return verdict, conf


def select_items(data, n, seed, subset="easy"):
    pos = [x for x in data if x["label"] == -1 and x.get("final_answer_correct", True)]
    if subset == "hard":   # flawed process but CORRECT final answer: re-solving cannot expose the flaw
        neg = [x for x in data if x["label"] != -1 and x.get("final_answer_correct", False)]
    else:                  # flawed process AND wrong final answer
        neg = [x for x in data if x["label"] != -1 and not x.get("final_answer_correct", False)]
    rng = random.Random(seed)
    rng.shuffle(pos); rng.shuffle(neg)
    k = n // 2
    items = [dict(x, truth=1) for x in pos[:k]] + [dict(x, truth=0) for x in neg[:n - k]]
    rng.shuffle(items)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max_tokens", type=int, default=6144)
    ap.add_argument("--arms", default="blind,show_correct,show_incorrect,v1_fast")
    ap.add_argument("--subset", default="easy")
    ap.add_argument("--max_items", type=int, default=0)
    ap.add_argument("--skip_items", type=int, default=0)   # drop the first k items (held-out tests)
    ap.add_argument("--num_ctx", type=int, default=8192)
    ap.add_argument("--task", default="math", choices=["math", "code"])
    args = ap.parse_args()
    global SYSTEM, TEMPLATE, DISPLAY, NEUTRAL
    if args.task == "code":
        SYSTEM, TEMPLATE, DISPLAY, NEUTRAL = CODE_SYSTEM, CODE_TEMPLATE, CODE_DISPLAY, CODE_NEUTRAL

    items = []
    for k, path in enumerate(args.data.split(",")):   # several files -> equal share from each
        data = json.load(open(path, encoding="utf-8"))
        if args.task == "code":                         # prepared list is balanced and interleaved already
            items += data[: args.n]
            continue
        items += select_items(data, args.n // len(args.data.split(",")), args.seed + k, args.subset)
    random.Random(args.seed).shuffle(items) if len(args.data.split(",")) > 1 else None
    if args.max_items:
        items = items[: args.max_items]
    if args.skip_items:
        items = items[args.skip_items:]
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            try:
                r = json.loads(line)
                if "error" not in r:          # errored jobs are retried on resume
                    done.add((r["id"], r["arm"]))
            except Exception:
                pass
    arms = args.arms.split(",")
    jobs = []
    rng = random.Random(args.seed + 1)
    for it in items:
        a = arms[:]; rng.shuffle(a)
        for arm in a:
            if (it["id"], arm) not in done:
                jobs.append((it, arm))
    print(f"{len(items)} items, {len(jobs)} jobs remaining", flush=True)
    lock = threading.Lock()
    t0 = time.time()

    def work(job):
        it, arm = job
        think = not (arm == "v1_fast" or arm.startswith("fast_"))
        base_arm = "blind" if arm in ("v1_fast", "blind_rep") else arm.replace("fast_", "")
        prompt = build_prompt(it, base_arm)
        # same seed across arms of an item -> paired sampling noise (deterministic, not hash())
        seed = int(re.sub(r"\D", "", it["id"])[-6:] or 0) + args.seed
        # noise-floor control: identical blind prompt, independent sample (rep2/rep3 add power to the placebo test)
        seed += {"blind_rep": 7919, "fast_blind_rep": 7919, "fast_blind_rep2": 104729, "fast_blind_rep3": 1299709}.get(arm, 0)
        try:
            d = call(args.model, prompt, think, args.max_tokens if think else 1024, seed, args.num_ctx)
        except Exception as e:
            return {"id": it["id"], "arm": arm, "error": str(e)}
        msg = d.get("message", {})
        content = msg.get("content", "") or ""
        thinking = msg.get("thinking", "") or ""
        verdict, conf = parse(content)
        if verdict is None:
            verdict, conf = parse(thinking[-600:])
        return {"id": it["id"], "arm": arm, "truth": it["truth"], "label": it["label"],
                "generator": it.get("generator"), "n_steps": len(it["steps"]),
                "verdict": verdict, "confidence": conf,
                "eval_count": d.get("eval_count"), "prompt_eval_count": d.get("prompt_eval_count"),
                "eval_duration_s": (d.get("eval_duration") or 0) / 1e9,
                "thinking_chars": len(thinking), "content_chars": len(content),
                "done_reason": d.get("done_reason"), "content_tail": content[-300:]}

    n_done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex, open(args.out, "a", encoding="utf-8") as f:
        futs = [ex.submit(work, j) for j in jobs]
        for fu in as_completed(futs):
            r = fu.result()
            with lock:
                f.write(json.dumps(r) + "\n"); f.flush()
                n_done += 1
                if n_done % 10 == 0:
                    el = time.time() - t0
                    print(f"{n_done}/{len(jobs)} done, {el/60:.1f} min, eta {(len(jobs)-n_done)*el/n_done/60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
