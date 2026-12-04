"""Tolerant extraction of record lists from LLM JSON payloads.

Every Causa component that asks an LLM for "a JSON array of objects" has to
survive a provider-side constraint: OpenAI's ``response_format={"type":
"json_object"}`` (what ``json_mode=True`` maps to) **forbids a top-level
array**.  The model must therefore wrap the array in an object, and it picks
the wrapper key itself — ``{"results": [...]}``, ``{"actions": [...]}``,
``{"estimates": [...]}`` — with nothing in the request pinning that choice.

A parser that accepts only a bare list silently yields zero records against a
real provider while passing every mock-backed test (the mock returns bare
arrays).  That failure mode is invisible: the component degrades to its
"no data" branch rather than raising, so a whole evaluation campaign can report
a confidently wrong number.  It has already cost this project one retracted
result (report §7.3.5).

:func:`extract_records` accepts all three shapes so the wrapper key never
matters again.
"""

from __future__ import annotations

import json
from typing import Any


def extract_records(
    content: str,
    *,
    required_keys: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Return the record list in ``content``, whatever wrapper it arrived in.

    Accepts three shapes, in priority order:

    1. a bare array — ``[{...}, {...}]`` (mock clients, Anthropic, and any
       provider without a JSON-object constraint);
    2. an object wrapping the array under *any* key — ``{"results": [...]}``;
    3. a lone record returned unwrapped — ``{"action": "x", ...}``.

    Parameters
    ----------
    content:
        Raw response text.  Malformed JSON yields ``[]`` rather than raising —
        callers treat an empty result as "no usable estimate", which is the
        documented failure mode (§L4).
    required_keys:
        Keys a dict must carry to count as a record.  Used both to filter
        junk entries and to identify the right list when the wrapper object
        holds several (e.g. a stray ``{"reasoning": [...]}`` alongside the
        payload).

    Returns
    -------
    list[dict]
        Every record carrying all of ``required_keys``; empty if none match.
    """
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return []
    return _records_from(parsed, required_keys)


def _records_from(parsed: Any, required_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    if isinstance(parsed, list):
        return _matching(parsed, required_keys)

    if isinstance(parsed, dict):
        # A lone record returned without a wrapper.
        if _is_record(parsed, required_keys):
            return [parsed]
        # Wrapper object: take the first value that is a list of records.
        # Insertion order follows the model's output, so the payload the
        # model considered primary wins over trailing commentary fields.
        for value in parsed.values():
            if isinstance(value, list):
                matches = _matching(value, required_keys)
                if matches:
                    return matches
    return []


def _matching(items: list[Any], required_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    return [item for item in items if _is_record(item, required_keys)]


def _is_record(item: Any, required_keys: tuple[str, ...]) -> bool:
    return isinstance(item, dict) and all(k in item for k in required_keys)
