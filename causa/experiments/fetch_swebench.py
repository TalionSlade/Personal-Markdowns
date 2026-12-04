"""Materialise a SWE-bench JSONL cache that `causa.evaluation.swebench` can load.

`data/cache/swe-bench` did not exist in this checkout, so every "real SWE-bench"
number previously reported came from a cache that is no longer present and cannot
be reproduced. This script rebuilds it from the published dataset.

    python experiments/fetch_swebench.py --split test --limit 1000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

FIELDS = ("instance_id", "repo", "base_commit", "problem_statement", "hints_text", "created_at")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="princeton-nlp/SWE-bench",
                    help="princeton-nlp/SWE-bench (2294 test) or _Lite (300) or _Verified (500)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--out", default="data/cache/swe-bench/swebench.jsonl")
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset(args.dataset, split=args.split)
    print(f"{args.dataset} [{args.split}]: {len(ds)} instances available")

    n = min(args.limit, len(ds))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for i in range(n):
            rec = ds[i]
            fh.write(json.dumps({k: rec.get(k, "") for k in FIELDS}) + "\n")
    print(f"wrote {n} instances -> {out}  ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
