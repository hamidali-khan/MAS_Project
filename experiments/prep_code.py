"""Code-review items from HumanEvalPack (Muennighoff et al. 2023, Python split): each of the 164 HumanEval tasks has
the canonical solution and a human-written buggy solution (labelled bug type). One version per task (independent
items), balanced 82 correct / 82 buggy, interleaved so any prefix of the list stays balanced.
Writes data/code_humanevalpack.json. Item fields mirror the math items: id, steps (code lines), truth, label."""
import json, os, random
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
d = pd.read_parquet(os.path.join(ROOT, "data", "humanevalpack", "python.parquet"))
rng = random.Random(0)
idx = list(range(len(d))); rng.shuffle(idx)
half = len(idx) // 2
good, bad = idx[:half], idx[half:]
items = []
for g, b in zip(good, bad):
    for k, truth in ((g, 1), (b, 0)):
        r = d.iloc[k]
        code = (r["prompt"] + (r["canonical_solution"] if truth else r["buggy_solution"])).strip("\n")
        items.append(dict(id=f"humaneval-{int(r['task_id'].split('/')[1])}", truth=truth, label=-1 if truth else 0,
                          final_answer_correct=bool(truth), problem="", code=code, steps=code.split("\n"),
                          bug_type=None if truth else r["bug_type"], entry_point=r["entry_point"]))
json.dump(items, open(os.path.join(ROOT, "data", "code_humanevalpack.json"), "w", encoding="utf-8"), indent=1)
print(len(items), "items;", sum(i["truth"] for i in items), "correct;",
      "median lines", sorted(len(i["steps"]) for i in items)[len(items) // 2])
