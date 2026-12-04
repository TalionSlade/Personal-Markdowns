"""Fast concurrent live-LLM experiment runner.

Reuses the exact same run_arm() pipeline as baseline_experiment.py (same
settings shape, same JSON output format) but runs arms concurrently AND
uses task-level parallelism within each arm, now that
PandasObservationHistory is thread-safe (see adapters/history/pandas_history.py).

Usage
-----
    cd causa
    python experiments/run_live_fast.py --n-tasks 20 --provider openai \
        --arm-concurrency 3 --task-parallelism 6

Output
------
    experiments/results/baseline_openai_<timestamp>_fast.json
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

from baseline_experiment import ArmResult, make_synthetic_tasks, run_arm  # noqa: E402
from causa.cli.runtime import AgentArm  # noqa: E402
from causa.config.settings import CausaSettings  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--n-tasks", type=int, default=20)
    parser.add_argument("--arm-concurrency", type=int, default=3,
                         help="How many arms to run at once")
    parser.add_argument("--task-parallelism", type=int, default=6,
                         help="How many tasks to run concurrently within one arm")
    args = parser.parse_args()

    settings = CausaSettings(
        llm_provider=args.provider,
        warm_start_prior_size=1600,
        dowhy_min_history=10,
        step_budget=12,
        random_seed=42,
        success_threshold=0.9,
    )

    all_tasks = make_synthetic_tasks()
    tasks = all_tasks[: args.n_tasks]

    arms = [
        AgentArm.CAUSAL,
        AgentArm.LLM_SCORER,
        AgentArm.REACT,
        AgentArm.COT,
        AgentArm.NO_MEMORY,
    ]

    print(f"Provider          : {settings.llm_provider.value}")
    print(f"Model             : {settings.llm_model}")
    print(f"Tasks             : {len(tasks)}")
    print(f"Arm concurrency   : {args.arm_concurrency}")
    print(f"Task parallelism  : {args.task_parallelism}  (per arm)")
    print(f"Max concurrent API calls in flight (approx): "
          f"{args.arm_concurrency * args.task_parallelism}\n", flush=True)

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
    print(f"\nAll 6 arms done in {wall:.1f}s wall-clock "
          f"(vs {sum(r.elapsed_seconds for r in results_by_arm.values()):.0f}s if fully serial)")

    ordered_results = [results_by_arm[a.value] for a in arms]

    print(f"\n{'Arm':22s} {'Success %':>10s} {'Mean Steps':>11s} {'Time(s)':>9s}")
    for r in ordered_results:
        steps = f"{r.mean_steps_to_success:.2f}" if r.mean_steps_to_success else "-"
        print(f"{r.arm:22s} {r.success_rate*100:10.1f} {steps:>11s} {r.elapsed_seconds:9.1f}")

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"baseline_{settings.llm_provider.value}_{stamp}_fast.json"
    out_path.write_text(json.dumps({
        "timestamp": stamp,
        "provider": settings.llm_provider.value,
        "model": settings.llm_model,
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
