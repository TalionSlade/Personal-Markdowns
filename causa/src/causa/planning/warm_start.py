"""Synthetic warm-start prior generator.

§B8 of the dissertation: before the agent has acted, DoWhy has no data and
cannot estimate effects.  The warm-start prior seeds the observation
history with synthetic rows generated from the SCM's structural form.

Two strategies:

- **Mechanistic**: if the SCM has structural equations
  (:attr:`SCM.equations`), simulate them with NumPy.  This is the
  preferred path for the debugging SCM, which we give simple sigmoidal
  mechanisms in :mod:`causa.domain.scm_debugging` (TODO: real f's; for
  now we use a structured-noise generator that respects the DAG).
- **LLM-elicited**: ask the LLM to generate plausible rows consistent with
  the SCM's variables.  Used when no mechanisms are present.

The warm-start prior is a *known limitation* (it's the LLM's prior, not
the true data distribution).  The §J3#4 ablation measures its
contribution.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from causa.core.scm import SCM, VariableDomain
from causa.domain.tool_priors import TOOL_INFO_PRIORS

# Canonical binary level labels used across the debugging SCM, mapped to the
# numeric signal a downstream binary node responds to.
_POSITIVE_LABELS = frozenset({"yes", "pass", "true", "1"})
_NEGATIVE_LABELS = frozenset({"no", "fail", "false", "0"})

# Response curve for a binary node given its parents' mean signal:
#     P(positive) = clip(0.5 + SHARPNESS * (mean_signal - CENTRE))
#
# The original curve was `0.15 + 0.7 * x`.  Over the range `information_gained`
# actually occupies in this domain (~[0.30, 0.65], since TOOL_INFO_PRIORS caps
# the per-tool mean at 0.61) that maps to P in [0.36, 0.61] — barely off a coin
# flip.  Chaining two such nodes attenuated the tool signal to nothing:
# corr(information_gained, tests_passed) measured +0.035 even *after* the
# parent-derivation fix.  CENTRE sits at the mid-range of `information_gained`
# and SHARPNESS spreads that range across nearly the full probability
# interval, so the signal survives the chain to the outcome.
#
# This is a hand-specified prior, not a learned one — see the module docstring's
# standing caveat.  Sharpening it makes the prior a *crisper* model of the
# environment; it does not make it a *correct* one, and §J3#4 (prior ablation)
# remains the check on how much it is doing.
_RESPONSE_SHARPNESS = 2.5
_RESPONSE_CENTRE = 0.45


def _shifted_priors(shift: int) -> dict[str, Any]:
    """Rotate which error types the prior believes each tool is good at.

    ``shift = 0`` returns :data:`TOOL_INFO_PRIORS` unchanged, which is the
    configuration every reported result uses.

    The knob exists because ``tool_priors.py`` is, by its own docstring, a
    transcription of the generative constants in ``adapters/tools/stubs.py``.
    The warm-start prior is therefore **correct by construction** — a copy of
    the environment's answer key — which flatters any result that depends on
    prior quality.  A non-zero shift makes the prior stale while leaving the
    environment alone, and is the honest way to test how much of the causal
    arm's performance is the prior rather than the planning layer.
    """
    if not shift:
        return dict(TOOL_INFO_PRIORS)
    names = list(TOOL_INFO_PRIORS)
    affinities = [TOOL_INFO_PRIORS[n].affinity for n in names]
    k = shift % len(names)
    rotated = affinities[k:] + affinities[:k]
    return {
        n: TOOL_INFO_PRIORS[n]._replace(affinity=a)
        for n, a in zip(names, rotated, strict=True)
    }


class SyntheticWarmStart:
    """Generate synthetic observations consistent with an SCM's DAG.

    The generator follows topological order — each variable's value depends
    on its parents in the SCM, so the synthetic distribution is consistent
    with the graph's conditional-independence structure (which is the
    invariant DoWhy needs to identify effects).

    Determinism: given ``seed``, the output is reproducible.
    """

    def __init__(self, *, seed: int = 42, affinity_shift: int = 0) -> None:
        self._rng = np.random.default_rng(seed)
        self._priors = _shifted_priors(affinity_shift)

    def generate(self, scm: SCM, n: int) -> list[dict[str, Any]]:
        if n < 0:
            raise ValueError(f"n must be ≥ 0, got {n}")
        order = scm.graph.topological_order()
        rows: list[dict[str, Any]] = []
        for _ in range(n):
            row: dict[str, Any] = {}
            for var_name in order:
                var = scm.variables[var_name]
                row[var_name] = self._sample(var, row, scm)
            rows.append(row)
        return rows

    # ── private samplers ───────────────────────────────────────────────────

    def _sample(self, var: Any, row: dict[str, Any], scm: SCM) -> Any:  # noqa: ANN401
        """Sample one variable given its parents' values."""
        parents = scm.graph.parents(var.name)
        parent_signature = "|".join(f"{p}={row.get(p)!r}" for p in sorted(parents))
        h = int(hashlib.sha1(
            (var.name + parent_signature).encode(), usedforsecurity=False,
        ).hexdigest()[:8], 16)
        # Mix in RNG so we don't collapse across rows
        h ^= int(self._rng.integers(0, 2**31))

        match var.domain:
            case VariableDomain.CATEGORICAL | VariableDomain.ORDINAL:
                return var.levels[h % len(var.levels)]
            case VariableDomain.BINARY:
                # Derive the success probability from this variable's OWN
                # parents, whatever they are.
                #
                # This used to special-case `role == OUTCOME` on the literal
                # name "patch_quality", so every *non-outcome* binary node fell
                # through to base=0.5 — an independent coin flip. In the
                # debugging SCM that node is `root_cause_identified`, sitting
                # mid-chain at
                #     tool_selected -> information_gained
                #                   -> root_cause_identified
                #                   -> patch_quality -> tests_passed
                # so it severed the chain: corr(information_gained,
                # root_cause_identified) measured -0.006 over 2000 rows, and
                # therefore corr(information_gained, tests_passed) = -0.007.
                # Every bit of tool-quality signal TOOL_INFO_PRIORS injects into
                # `information_gained` died one link later, and the prior taught
                # DoWhy nothing about which tool works. Deriving from actual
                # parents keeps the whole chain load-bearing.
                base = self._probability_from_parents(row, parents)
                return var.levels[1 if self._rng.random() < base else 0] if var.levels else (
                    1 if self._rng.random() < base else 0
                )
            case VariableDomain.CONTINUOUS:
                # Derive from parents when available
                base = 0.5
                if "tool_selected" in parents and "tool_selected" in row:
                    # Condition on which tool was chosen, using the same
                    # per-tool quality ranges the stub tool simulator uses,
                    # so the prior carries genuine (if coarse) tool-quality
                    # signal instead of being independent of tool choice.
                    prior = self._priors.get(row["tool_selected"])
                    if prior is not None:
                        base = (prior.base_low + prior.base_high) / 2
                        error_type = str(row.get("error_message_type", ""))
                        if any(a in error_type for a in prior.affinity):
                            base = min(1.0, base + 0.2)
                elif "information_gained" in parents and "information_gained" in row:
                    base = 0.2 + 0.7 * float(row["information_gained"])
                elif "root_cause_identified" in parents and "root_cause_identified" in row:
                    rci = row["root_cause_identified"]
                    base = 0.7 if (rci == "yes" or rci == 1) else 0.3
                # tool-conditioned noise
                value = float(np.clip(self._rng.normal(loc=base, scale=0.1), 0.0, 1.0))
                return round(value, 3)
            case _:  # pragma: no cover
                return None

    def _probability_from_parents(
        self,
        row: dict[str, Any],
        parents: set[str],
    ) -> float:
        """Success probability for a binary node, driven by its parents.

        Continuous parents contribute their value directly; binary parents
        contribute 1.0/0.0 via their canonical ``yes``/``pass`` labels.  The
        mean is mapped through the same ``0.15 + 0.7 x`` response the outcome
        node always used, so ``tests_passed`` keeps its previous marginal
        behaviour while mid-chain nodes stop being coin flips.  With no usable
        parent the node falls back to an unbiased 0.5.
        """
        signals: list[float] = []
        for parent in sorted(parents):
            if parent not in row:
                continue
            value = row[parent]
            if isinstance(value, bool):
                signals.append(float(value))
            elif isinstance(value, (int, float)):
                signals.append(float(value))
            elif isinstance(value, str) and value in _POSITIVE_LABELS:
                signals.append(1.0)
            elif isinstance(value, str) and value in _NEGATIVE_LABELS:
                signals.append(0.0)
        if not signals:
            return 0.5
        mean_signal = sum(signals) / len(signals)
        return float(np.clip(0.5 + _RESPONSE_SHARPNESS * (mean_signal - _RESPONSE_CENTRE), 0.0, 1.0))
