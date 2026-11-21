"""Download the public datasets used in this project into data/.

  ProcessBench (Zheng et al., ACL 2025)       -> data/{math,olympiadbench,omnimath,gsm8k}.json
  Weaver MATH-500 judge verdicts (hazyresearch) -> data/weaver_math500_llama70b.parquet
  HumanEvalPack, Python split (bigcode)       -> data/humanevalpack/python.parquet
and then builds data/code_humanevalpack.json (82 correct + 82 buggy functions) with experiments/prep_code.py.

Usage:  python data/download_data.py            (about 55 MB; needs `pip install huggingface_hub`)
"""
import os, shutil, subprocess, sys
from huggingface_hub import hf_hub_download

DATA = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(DATA)
FILES = [
    ("Qwen/ProcessBench", "math.json", "math.json"),
    ("Qwen/ProcessBench", "olympiadbench.json", "olympiadbench.json"),
    ("Qwen/ProcessBench", "omnimath.json", "omnimath.json"),
    ("Qwen/ProcessBench", "gsm8k.json", "gsm8k.json"),
    ("hazyresearch/MATH500_with_Llama_3.1_70B_Instruct_v1", "data/data-00000-of-00001.parquet", "weaver_math500_llama70b.parquet"),
    ("bigcode/humanevalpack", "python/test-00000-of-00001.parquet", os.path.join("humanevalpack", "python.parquet")),
]


def main(out=DATA):
    for repo, remote, local in FILES:
        dst = os.path.join(out, local)
        if os.path.exists(dst):
            print("exists ", local); continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(hf_hub_download(repo_id=repo, filename=remote, repo_type="dataset"), dst)
        print("fetched", local)
    if out == DATA:
        subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "prep_code.py")], check=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DATA)
