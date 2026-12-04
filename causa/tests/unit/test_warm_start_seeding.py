"""The warm-start prior must be seeded exactly once per history.

Regression cover for a contamination bug: `EvaluationRunner` calls its
agent_factory once per task, `run_arm` closes that factory over a single shared
history, and `build_agent` seeded unconditionally — so an N-task run accumulated
N x warm_start_prior_size synthetic rows. At the configured 1600 that is 32,000
prior rows against at most 240 real observations (0.74% real), which silently
turns "an agent that learns from experience" into "an agent reading a synthetic
prior". Every arm sharing a history was affected, and the distortion scales with
task count, so larger evaluations were MORE contaminated.
"""

from __future__ import annotations

from causa.adapters.history.pandas_history import PandasObservationHistory
from causa.cli.runtime import AgentArm, build_agent, seed_warm_start
from causa.config.settings import CausaSettings
from causa.domain.scm_debugging import build_debugging_scm, debugging_observation_schema


PRIOR = 50


def _settings(**over):
    base = dict(
        llm_provider="mock", warm_start_prior_size=PRIOR, dowhy_min_history=10,
        step_budget=12, random_seed=42, success_threshold=0.9,
    )
    base.update(over)
    return CausaSettings(**base)


def _history():
    return PandasObservationHistory(schema=debugging_observation_schema())


def test_seed_warm_start_is_idempotent():
    scm, hist, st = build_debugging_scm(), _history(), _settings()
    seed_warm_start(history=hist, scm=scm, settings=st)
    assert hist.n_observations == PRIOR
    for _ in range(5):
        seed_warm_start(history=hist, scm=scm, settings=st)
    assert hist.n_observations == PRIOR, "prior was re-seeded into a non-empty history"


def test_repeated_build_agent_does_not_regrow_the_prior():
    """The exact call pattern EvaluationRunner uses: one build_agent per task."""
    scm, hist, st = build_debugging_scm(), _history(), _settings()
    for _ in range(20):
        build_agent(AgentArm.CAUSAL, settings=st, scm=scm, history=hist)
    assert hist.n_observations == PRIOR, (
        f"20 tasks produced {hist.n_observations} prior rows, expected {PRIOR}; "
        "the prior is being re-seeded per task and will drown real observations"
    )


def test_real_observations_are_not_drowned_by_the_prior():
    """The property that actually matters: real rows must remain a real share."""
    scm, hist, st = build_debugging_scm(), _history(), _settings()
    for _ in range(20):
        build_agent(AgentArm.CAUSAL, settings=st, scm=scm, history=hist)
    hist.append_many([
        {"error_message_type": "type_error", "tool_selected": "static_analyzer",
         "information_gained": 0.5, "tests_passed": 0.7}
        for _ in range(240)
    ])
    real_share = 240 / hist.n_observations
    assert real_share > 0.5, (
        f"real observations are only {real_share*100:.2f}% of history"
    )


def test_zero_prior_size_seeds_nothing():
    scm, hist = build_debugging_scm(), _history()
    seed_warm_start(history=hist, scm=scm, settings=_settings(warm_start_prior_size=0))
    assert hist.n_observations == 0
