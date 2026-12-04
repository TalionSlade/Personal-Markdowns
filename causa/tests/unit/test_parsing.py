"""Tests for tolerant LLM-payload parsing.

Regression cover for the §7.3.5 defect: `json_mode=True` maps to OpenAI's
``response_format={"type": "json_object"}``, which forbids a top-level array,
so the model wraps the requested array under a key of its own choosing.
Parsers that accepted only a bare list returned nothing against every real
provider while passing every mock-backed test — the mock emits bare arrays.

The wrapped-shape cases below are the ones the suite previously lacked.
"""

from __future__ import annotations

from causa.parsing import extract_records
from causa.planning.llm_scorer import LLMActionScorer


RECORD_KEYS = ("action", "estimated_outcome")


# ── shape tolerance ─────────────────────────────────────────────────────────


def test_extracts_bare_array():
    content = '[{"action": "a", "estimated_outcome": 0.7}]'
    assert extract_records(content, required_keys=RECORD_KEYS) == [
        {"action": "a", "estimated_outcome": 0.7},
    ]


def test_extracts_from_wrapper_key_results():
    """The exact shape GPT-4o-mini returns under json_object mode."""
    content = '{"results": [{"action": "a", "estimated_outcome": 0.7}]}'
    assert extract_records(content, required_keys=RECORD_KEYS) == [
        {"action": "a", "estimated_outcome": 0.7},
    ]


def test_extracts_from_any_wrapper_key():
    """The wrapper key is model-chosen and unconstrained — none may be assumed."""
    for key in ("estimates", "actions", "data", "counterfactuals", "output"):
        content = '{"%s": [{"action": "a", "estimated_outcome": 0.7}]}' % key
        assert extract_records(content, required_keys=RECORD_KEYS) == [
            {"action": "a", "estimated_outcome": 0.7},
        ], f"failed for wrapper key {key!r}"


def test_extracts_lone_unwrapped_record():
    content = '{"action": "a", "estimated_outcome": 0.7}'
    assert extract_records(content, required_keys=RECORD_KEYS) == [
        {"action": "a", "estimated_outcome": 0.7},
    ]


def test_skips_wrapper_lists_that_are_not_records():
    """A commentary field must not shadow the real payload."""
    content = (
        '{"reasoning": ["thought one", "thought two"], '
        '"estimates": [{"action": "a", "estimated_outcome": 0.7}]}'
    )
    assert extract_records(content, required_keys=RECORD_KEYS) == [
        {"action": "a", "estimated_outcome": 0.7},
    ]


def test_filters_records_missing_required_keys():
    content = '{"estimates": [{"action": "a"}, {"action": "b", "estimated_outcome": 0.5}]}'
    assert extract_records(content, required_keys=RECORD_KEYS) == [
        {"action": "b", "estimated_outcome": 0.5},
    ]


def test_malformed_json_yields_empty_not_raise():
    assert extract_records("not json at all", required_keys=RECORD_KEYS) == []
    assert extract_records("", required_keys=RECORD_KEYS) == []


# ── the two call sites ──────────────────────────────────────────────────────


def test_scorer_parses_wrapped_response_under_novel_key():
    """Previously handled only the literal key "actions"."""
    content = (
        '{"ranking": [{"action": "grep_codebase", "score": 0.7, "rationale": "r"}]}'
    )
    parsed = LLMActionScorer._parse(content)
    assert parsed["grep_codebase"]["score"] == 0.7


def test_scorer_still_parses_bare_array():
    content = '[{"action": "grep_codebase", "score": 0.7, "rationale": "r"}]'
    assert LLMActionScorer._parse(content)["grep_codebase"]["score"] == 0.7
