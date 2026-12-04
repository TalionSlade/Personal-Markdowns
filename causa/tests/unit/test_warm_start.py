"""Tests for the synthetic warm-start prior generator."""

from __future__ import annotations

from causa.domain.scm_debugging import build_debugging_scm
from causa.planning.warm_start import SyntheticWarmStart


def test_generate_zero_rows_returns_empty():
    scm = build_debugging_scm()
    rows = SyntheticWarmStart(seed=0).generate(scm, n=0)
    assert rows == []


def test_generated_rows_cover_all_scm_variables():
    scm = build_debugging_scm()
    rows = SyntheticWarmStart(seed=0).generate(scm, n=5)
    var_names = set(scm.variables)
    for row in rows:
        assert set(row) == var_names


def test_categorical_values_drawn_from_levels():
    scm = build_debugging_scm()
    rows = SyntheticWarmStart(seed=0).generate(scm, n=50)
    error_levels = set(scm.variables["error_message_type"].levels)
    for row in rows:
        assert row["error_message_type"] in error_levels


def test_continuous_values_in_unit_interval():
    scm = build_debugging_scm()
    rows = SyntheticWarmStart(seed=0).generate(scm, n=50)
    for row in rows:
        for var in ("information_gained", "patch_quality"):
            assert 0.0 <= row[var] <= 1.0


def test_seed_reproducibility():
    scm = build_debugging_scm()
    a = SyntheticWarmStart(seed=42).generate(scm, n=10)
    b = SyntheticWarmStart(seed=42).generate(scm, n=10)
    assert a == b


# ── signal propagation ──────────────────────────────────────────────────────
#
# The tests above all pass on a prior that is structurally perfect and
# informationally empty. That is exactly what shipped: `root_cause_identified`
# was sampled as a coin flip ignoring its parent, so the tool-quality signal
# TOOL_INFO_PRIORS injects into `information_gained` never reached
# `tests_passed` (measured corr: -0.007). DoWhy then had nothing to learn from
# and the causal arm ranked tools by noise. Assert the chain *carries signal*,
# not merely that the columns exist.


def _prior_frame(n: int = 2000):
    import pandas as pd
    scm = build_debugging_scm()
    df = pd.DataFrame(SyntheticWarmStart(seed=42).generate(scm, n=n))
    df["passed"] = (df["tests_passed"] == "pass").astype(float)
    df["rci"] = (df["root_cause_identified"] == "yes").astype(float)
    return df


def test_information_gained_depends_on_tool_selected():
    """TOOL_INFO_PRIORS must actually shape the mediator."""
    df = _prior_frame()
    by_tool = df.groupby("tool_selected")["information_gained"].mean()
    assert by_tool.idxmax() == "patch_generator", (
        "patch_generator has the highest prior range and must lead"
    )
    assert by_tool.max() - by_tool.min() > 0.10


def test_causal_chain_is_not_severed_at_root_cause_identified():
    """The regression that hid the whole defect."""
    df = _prior_frame()
    corr = df["information_gained"].corr(df["rci"])
    assert corr > 0.25, (
        f"information_gained -> root_cause_identified corr={corr:+.3f}; "
        "the mid-chain node is ignoring its parent again"
    )


def test_tool_signal_survives_all_the_way_to_the_outcome():
    """End-to-end: this is the only signal the DoWhy scorer can learn from."""
    df = _prior_frame()
    corr = df["information_gained"].corr(df["passed"])
    assert corr > 0.20, (
        f"information_gained -> tests_passed corr={corr:+.3f}; the prior "
        "teaches DoWhy nothing about which tool works"
    )
    by_tool = df.groupby("tool_selected")["passed"].mean()
    assert by_tool.idxmax() == "patch_generator"
    assert by_tool.max() - by_tool.min() > 0.15


def test_affinity_signal_present_in_prior():
    """Tool x error-type affinity is what the real reward turns on."""
    df = _prior_frame()
    sub = df[df["tool_selected"] == "static_analyzer"]
    by_error = sub.groupby("error_message_type")["information_gained"].mean()
    assert by_error.idxmax() == "type_error", (
        "static_analyzer's affinity error type must yield the most information"
    )
