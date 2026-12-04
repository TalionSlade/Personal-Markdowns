"""Tests for the M-bias collider SCM — the graph on which do-calculus is not vacuous.

The whole study rests on three structural facts. If any of them stops holding,
the result is void and the failure must be loud rather than silent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from causa.core.identifiability import _is_backdoor_set
from causa.domain.scm_collider import (
    CODEBASE_STRUCTURES,
    ERROR_TYPES,
    TOOLS,
    ColliderDGP,
    build_collider_scm,
    true_outcome_mean,
)

GRAPH = frozenset({"error_message_type", "codebase_structure"})
TEMPORAL = frozenset({"error_message_type", "codebase_structure", "context_available"})


# ── the structural claims ───────────────────────────────────────────────────


def test_graph_aware_set_is_admissible():
    g = build_collider_scm().graph
    assert _is_backdoor_set(g, "tool_selected", "tests_passed", set(GRAPH))


def test_conditioning_on_the_collider_is_NOT_admissible():
    """The entire premise: the temporal-ordering heuristic opens a bias path."""
    g = build_collider_scm().graph
    assert not _is_backdoor_set(g, "tool_selected", "tests_passed", set(TEMPORAL)), (
        "adjusting for context_available must be inadmissible — if it is valid, "
        "there is no collider and the study measures nothing"
    )


def test_graph_arm_uses_a_strict_subset_of_the_temporal_arm():
    """The anti-gerrymander property: the winner sees strictly less information."""
    assert GRAPH < TEMPORAL


def test_context_available_is_a_collider_not_a_cause_of_the_outcome():
    g = build_collider_scm().graph
    assert {"dev_thoroughness", "repo_instrumentation"} == g.parents("context_available")
    assert "tests_passed" not in g.descendants("context_available")


def test_latents_are_absent_from_the_sampled_data():
    """An estimator must never see dev_thoroughness or repo_instrumentation."""
    _, cols = ColliderDGP(seed=0).sample(500)
    assert "dev_thoroughness" not in cols
    assert "repo_instrumentation" not in cols


# ── the generative process ──────────────────────────────────────────────────


def test_ground_truth_matches_the_structural_equation():
    gt = ColliderDGP().ground_truth()
    expected = float(np.mean([true_outcome_mean("patch_generator", e, c)
                              for e in ERROR_TYPES for c in CODEBASE_STRUCTURES]))
    assert abs(gt["patch_generator"] - expected) < 1e-12


def test_kappa_zero_removes_the_collider_association():
    """The pre-registered null control, at the level of the data itself."""
    _, cols = ColliderDGP(kappa=0.0, seed=7).sample(20000)
    df = pd.DataFrame(cols)
    ctx = df.context_available.map({"none": 0, "partial": 1, "rich": 2}).astype(float)
    # With kappa=0 the collider carries no signal from either latent, so
    # conditioning on it cannot induce association between tool and outcome.
    within = df.assign(ctx=ctx).groupby("ctx").tests_passed.mean()
    assert within.max() - within.min() < 0.05


def test_behaviour_policy_is_not_a_randomised_trial():
    """If tool choice were independent of the latent, there is nothing to confound."""
    _, cols = ColliderDGP(kappa=0.8, seed=3).sample(20000)
    counts = pd.Series(cols["tool_selected"]).value_counts(normalize=True)
    assert counts.max() - counts.min() > 0.05, "logging policy looks uniform (an RCT)"


def test_margin_parameter_sets_the_decision_margin():
    for m in (0.10, 0.04, 0.01):
        gt = sorted(ColliderDGP(margin=m).ground_truth().values(), reverse=True)
        assert abs((gt[0] - gt[1]) - m) < 1e-9


def test_adverse_flag_flips_the_bias_direction():
    """Both directions must be runnable, so the sign cannot be chosen post hoc."""
    a = ColliderDGP(kappa=0.8, seed=5, adverse=False).sample(4000)[1]["tool_selected"]
    b = ColliderDGP(kappa=0.8, seed=5, adverse=True).sample(4000)[1]["tool_selected"]
    assert list(a) != list(b)


def test_all_tools_retain_positive_support():
    """Positivity: an effect cannot be estimated for a tool that is never logged."""
    _, cols = ColliderDGP(kappa=0.8, seed=11).sample(20000)
    seen = set(cols["tool_selected"])
    assert seen == set(TOOLS), f"missing support for {set(TOOLS) - seen}"
