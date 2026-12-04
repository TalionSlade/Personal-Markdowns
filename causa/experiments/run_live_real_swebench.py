"""Live GPT-4o-mini evaluation on REAL SWE-bench Lite issues.

Unlike run_live_fast.py (synthetic task grid), this loads actual SWE-bench
Lite instances from HuggingFace and converts them via causa.evaluation.swebench.load_iter.
This changes the *input feature distribution* (real error-type/codebase-size mix
instead of the uniform synthetic grid) but NOT the tool-outcome simulation --
causa.adapters.tools.stubs is still a hash-based stub regardless of task source;
there is no real code-execution/patch-application harness yet.

Usage
-----
    cd causa
    python experiments/run_live_real_swebench.py --n-tasks 20 --provider openai \
        --arm-concurrency 3 --task-parallelism 6
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from baseline_experiment import ArmResult, run_arm  # noqa: E402
from causa.cli.runtime import AgentArm  # noqa: E402
from causa.config.settings import CausaSettings  # noqa: E402
from causa.evaluation.swebench import load_iter  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--n-tasks", type=int, default=20)
    parser.add_argument("--arm-concurrency", type=int, default=3)
    parser.add_argument("--task-parallelism", type=int, default=6)
    args = parser.parse_args()

    cache = Path(__file__).parent.parent / "data" / "cache" / "swe-bench" / "swebench.jsonl"
    if cache.exists():
        print(f"Loading real SWE-bench from cache: {cache}", flush=True)
        from causa.evaluation.swebench import load_swebench_tasks
        tasks = load_swebench_tasks(path=cache, limit=args.n_tasks)
    else:
        print("Cache absent; loading SWE-bench Lite from HuggingFace...", flush=True)
        from datasets import load_dataset
        ds = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
        tasks = load_iter([dict(ds[i]) for i in range(min(args.n_tasks, len(ds)))])
    print(f"Loaded {len(tasks)} real SWE-bench instances -> DebuggingTask objects")

    from collections import Counter
    buckets = Counter(tuple(sorted(t.initial_state.items())) for t in tasks)
    print(f"Distinct feature buckets: {len(buckets)} of 72 possible "
          f"(tool payoffs are now task-specific, so effective n = {len(tasks)})")
    print(f"Example: {tasks[0].task_id}  axes={tasks[0].partition_axes}  state={tasks[0].initial_state}\n")

    settings = CausaSettings(
        llm_provider=args.provider,
        warm_start_prior_size=1600,
        dowhy_min_history=10,
        step_budget=12,
        random_seed=42,
        success_threshold=0.9,
    )

    arms = [
        AgentArm.CAUSAL,
        AgentArm.LLM_SCORER,
        AgentArm.REACT,
        AgentArm.COT,
        AgentArm.NO_MEMORY,
    ]

    print(f"Provider          : {settings.llm_provider.value}")
    print(f"Tasks             : {len(tasks)} (real SWE-bench Lite)")
    print(f"Arm concurrency   : {args.arm_concurrency}")
    print(f"Task parallelism  : {args.task_parallelism}\n", flush=True)

    t0 = time.perf_counter()
    results_by_arm: dict[str, ArmResult] = {}

    def _run_one_arm(arm: AgentArm) -> tuple[AgentArm, ArmResult]:
        _t0 = time.perf_counter()
        r = run_arm(arm, tasks, settings=settings, parallelism=args.task_parallelism)
        print(f"  [{time.perf_counter()-t0:7.1f}s elapsed]  {arm.value:22s} done  "
              f"success={r.success_rate*100:5.1f}%  arm_wall={time.perf_counter()-_t0:.1f}s",
              flush=True)
        return arm, r

    with ThreadPoolExecutor(max_workers=args.arm_concurrency) as pool:
        futures = [pool.submit(_run_one_arm, arm) for arm in arms]
        for fut in as_completed(futures):
            arm, r = fut.result()
            results_by_arm[arm.value] = r

    wall = time.perf_counter() - t0
    print(f"\nAll 6 arms done in {wall:.1f}s wall-clock")

    ordered_results = [results_by_arm[a.value] for a in arms]
    print(f"\n{'Arm':22s} {'Success %':>10s} {'Mean Steps':>11s} {'Time(s)':>9s}")
    for r in ordered_results:
        steps = f"{r.mean_steps_to_success:.2f}" if r.mean_steps_to_success else "-"
        print(f"{r.arm:22s} {r.success_rate*100:10.1f} {steps:>11s} {r.elapsed_seconds:9.1f}")

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"baseline_{settings.llm_provider.value}_{stamp}_real_swebench.json"
    out_path.write_text(json.dumps({
        "timestamp": stamp,
        "provider": settings.llm_provider.value,
        "model": settings.llm_model,
        "task_source": "real_swebench_lite",
        "n_tasks": len(tasks),
        "arm_concurrency": args.arm_concurrency,
        "task_parallelism": args.task_parallelism,
        "wall_clock_seconds": wall,
        "settings": settings.model_dump(mode="json"),
        "results": [asdict(r) for r in ordered_results],
    }, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
