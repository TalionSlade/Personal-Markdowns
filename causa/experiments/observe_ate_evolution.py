"""Instruments how DoWhy's ATE estimates for each tool evolve as real
observations accumulate on top of the synthetic warm-start prior.

Directly demonstrates the diagnosis in MID_SEM_REPORT_Arpan_Ghosh.md §7.3.2:
the warm-start prior carries no real tool-quality signal, so the ATE ranking
should be close to noise right after warm-up, and should (or should not)
sharpen as genuine observations accumulate.

Runs CAUSAL sequentially (not concurrently) over N real
SWE-bench Lite tasks so checkpoints have an unambiguous, reproducible
observation count. Snapshots the per-tool ATE ranking after: warm-start only,
then after each batch of tasks.

Usage
-----
    cd causa
    python experiments/observe_ate_evolution.py --n-tasks 20 --provider openai
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from causa.adapters.history.pandas_history import PandasObservationHistory  # noqa: E402
from causa.cli.runtime import AgentArm, build_agent, build_estimator  # noqa: E402
from causa.config.settings import CausaSettings  # noqa: E402
from causa.domain.scm_debugging import (  # noqa: E402
    build_debugging_scm,
    debugging_action_levels,
    debugging_observation_schema,
)
from causa.evaluation.swebench import load_iter  # noqa: E402
from causa.planning.dowhy_scorer import DoWhyActionScorer  # noqa: E402
from causa.ports.scorer import ActionCandidate  # noqa: E402


def snapshot(scorer: DoWhyActionScorer, history: PandasObservationHistory, label: str) -> dict:
    candidates = [ActionCandidate(name=t) for t in debugging_action_levels()]
    scores = scorer.score(candidates, state={}, history=history.as_dataframe())
    ranked = sorted(scores, key=lambda s: -s.score)
    print(f"\n--- {label}  (n_observations={history.n_observations}) ---")
    for s in ranked:
        print(f"  {s.action.name:22s} ATE={s.score:.3f}")
    return {"label": label, "n_observations": history.n_observations,
            "scores": {s.action.name: round(s.score, 4) for s in scores}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-tasks", type=int, default=20)
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--batch-size", type=int, default=5,
                         help="Take a snapshot every this many tasks")
    args = parser.parse_args()

    print("Loading real SWE-bench Lite...", flush=True)
    from datasets import load_dataset
    ds = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    raw = [dict(ds[i]) for i in range(args.n_tasks)]
    tasks = load_iter(raw)
    print(f"Loaded {len(tasks)} real tasks\n", flush=True)

    settings = CausaSettings(
        llm_provider=args.provider,
        warm_start_prior_size=1600,
        dowhy_min_history=10,
        step_budget=12,
        random_seed=42,
        success_threshold=0.9,
    )
    scm = build_debugging_scm()
    history = PandasObservationHistory(schema=debugging_observation_schema())

    # build_agent() seeds the 40-row warm-start prior into `history` as a side effect.
    agent = build_agent(AgentArm.CAUSAL, settings=settings, scm=scm, history=history)

    # Independent read-only scorer for snapshotting -- same estimator config,
    # does not mutate history, safe to call at any point.
    snap_scorer = DoWhyActionScorer(scm=scm, estimator=build_estimator(settings))

    trajectory = [snapshot(snap_scorer, history, "After warm-start only (0 real tasks)")]

    t0 = time.perf_counter()
    for i, task in enumerate(tasks, start=1):
        agent.run(task)
        if i % args.batch_size == 0 or i == len(tasks):
            trajectory.append(
                snapshot(snap_scorer, history, f"After {i} real task(s)  ({time.perf_counter()-t0:.1f}s elapsed)")
            )

    df = history.as_dataframe()
    counts = df["tool_selected"].value_counts().to_dict()
    print("\ntool_selected counts across full history (warm-start + real):")
    for tool in debugging_action_levels():
        print(f"  {tool:22s} {counts.get(tool, 0)}")

    out_path = Path(__file__).parent / "results" / "ate_evolution.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps({"trajectory": trajectory, "tool_selected_counts": counts}, indent=2))
    print(f"\nSaved trajectory: {out_path}")


if __name__ == "__main__":
    main()
