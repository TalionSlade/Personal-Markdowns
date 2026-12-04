"""Tests for the do-calculus action scorer's context conditioning.

Regression cover for the defect that made the causal arm lose to a plain
LLM scorer 30% to 65%: :meth:`DoWhyActionScorer.score` accepted ``state`` and
never read it.  Every candidate got the context-*averaged* effect
E[Y | do(X=a)], so the ranking was identical for every task and every step,
and the agent picked one fixed tool forever.

The domain's reward is dominated by a tool x error-type affinity term, so a
context-averaged ranking cannot express the winning policy no matter how good
the estimator or the prior is.
"""

from __future__ import annotations

import pandas as pd

from causa.adapters.estimators.linear_regression import LinearRegressionEstimator
from causa.domain.scm_debugging import build_debugging_scm, debugging_action_levels
from causa.planning.dowhy_scorer import DoWhyActionScorer
from causa.planning.warm_start import SyntheticWarmStart
from causa.ports.scorer import ActionCandidate


def _scorer(**kwargs):
    return DoWhyActionScorer(
        scm=build_debugging_scm(), estimator=LinearRegressionEstimator(), **kwargs,
    )


def _history(n: int = 1600) -> pd.DataFrame:
    return pd.DataFrame(SyntheticWarmStart(seed=42).generate(build_debugging_scm(), n))


def _candidates() -> list[ActionCandidate]:
    return [ActionCandidate(name=t, metadata={}) for t in debugging_action_levels()]


def _state(error_type: str, **over) -> dict:
    base = {
        "error_message_type": error_type,
        "codebase_structure": "small_flat",
        "context_available": "rich",
        "hypothesis_space": "wrong_type",
    }
    base.update(over)
    return base


def _ranking(scorer, state, history) -> list[str]:
    scored = scorer.score(_candidates(), state=state, history=history)
    return [s.action.name for s in sorted(scored, key=lambda s: -s.score)]


# ── the defect ──────────────────────────────────────────────────────────────


def test_ranking_responds_to_current_state():
    """The core regression: different contexts must rank tools differently."""
    scorer, hist = _scorer(), _history()
    rankings = {
        e: tuple(_ranking(scorer, _state(e), hist))
        for e in ("type_error", "runtime_error", "import_error")
    }
    assert len(set(rankings.values())) > 1, (
        "scorer returned an identical ranking for every context — it is "
        f"ignoring `state` again: {rankings}"
    )


def test_affinity_tool_ranks_above_its_non_affinity_baseline():
    """log_inspector's affinity is runtime_error; it should score higher there."""
    scorer, hist = _scorer(), _history()
    cands = _candidates()

    def score_of(tool: str, error_type: str) -> float:
        scored = scorer.score(cands, state=_state(error_type), history=hist)
        return next(s.score for s in scored if s.action.name == tool)

    assert score_of("log_inspector", "runtime_error") > score_of("log_inspector", "type_error")


def test_rationale_records_the_conditioning_set():
    """Auditability: the trace must show what the estimate was conditioned on."""
    scorer, hist = _scorer(), _history()
    scored = scorer.score(_candidates(), state=_state("type_error"), history=hist)
    assert "error_message_type='type_error'" in scored[0].rationale


# ── the coarsening cascade ──────────────────────────────────────────────────


def test_falls_back_to_context_averaged_when_history_is_thin():
    """A thin history must coarsen, not produce a garbage stratum estimate."""
    scorer, hist = _scorer(), _history(n=30)
    scored = scorer.score(_candidates(), state=_state("type_error"), history=hist)
    assert "C=∅ (context-averaged)" in scored[0].rationale


def test_conditioning_prefers_the_most_exogenous_variables():
    """The cascade sheds the most downstream variable first."""
    scorer = _scorer()
    assert scorer._conditioning[0] == "error_message_type"
    assert "tool_selected" not in scorer._conditioning, "never condition on the treatment"
    assert "tests_passed" not in scorer._conditioning, "never condition on the outcome"
    assert "information_gained" not in scorer._conditioning, (
        "conditioning on a post-treatment mediator would block the causal path"
    )


def test_never_conditions_on_descendants_of_the_action():
    """Stratifying on a mediator or the outcome would break identification."""
    scm = build_debugging_scm()
    descendants = scm.graph.descendants("tool_selected")
    assert not (set(_scorer()._conditioning) & descendants)
