"""Do-calculus action scorer — the heart of Causa.

For each candidate action `a`, this scorer:

1. Identifies the back-door adjustment set for ``P(outcome | do(action=a))``
   using :func:`causa.core.identifiability.identify_effect`.  This is
   *graph-only* — does not touch data — so the result is cached per graph.
2. Runs the configured :class:`CausalEstimator` against the current
   observation history with that adjustment set, returning
   :math:`\\hat{E}[outcome \\mid do(action=a)]`.
3. Wraps the numerical estimate in an :class:`ActionScore` carrying the
   provenance the auditable trace needs (the adjustment set used and the
   numerical method).

This is what makes the agent *interventional* — every score in the agent's
argmax is :math:`P(Y \\mid do(X))`, not :math:`P(Y \\mid X)`.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from causa.core.identifiability import IdentificationResult, identify_effect
from causa.core.scm import SCM, VariableDomain
from causa.ports.estimator import CausalEstimator
from causa.ports.scorer import ActionCandidate, ActionScore, ActionScorer


class DoWhyActionScorer(ActionScorer):
    """Interventional scoring via back-door adjustment.

    Parameters
    ----------
    scm:
        The SCM whose graph defines the back-door set and whose ACTION
        variable defines the do-target.
    estimator:
        The numerical estimator (linear regression / propensity score / …).
    conditioning_variables:
        Ordered context variables to stratify on, most exogenous first.
        Defaults to every pre-treatment discrete variable in the SCM, in
        topological order — see :meth:`_default_conditioning`.
    min_stratum:
        Smallest stratum the scorer will estimate from before coarsening.
        This is a bias/variance dial, and it wants to be comfortably larger
        than the number of treatment levels: the estimator fits one effect per
        candidate action, so a stratum of 30 spread over 7 tools leaves ~4 rows
        each and the ranking becomes noise.  The default targets roughly 20
        rows per tool.  Raising it prefers *fewer* conditioning variables with
        more data behind each estimate, which is usually the better trade when
        only one or two context variables genuinely modify the effect.
    """

    name: str = "dowhy_backdoor"

    def __init__(
        self,
        *,
        scm: SCM,
        estimator: CausalEstimator,
        conditioning_variables: tuple[str, ...] | None = None,
        min_stratum: int = 120,
        prior_row_count: int = 0,
        prior_effective_n: int | None = None,
    ) -> None:
        scm.validate()
        self._scm = scm
        self._estimator = estimator
        self._action_var = scm.action_variable.name
        self._outcome_var = scm.outcome_variable.name
        self._identification: IdentificationResult | None = None  # cached
        self._conditioning = (
            conditioning_variables
            if conditioning_variables is not None
            else self._default_conditioning(scm)
        )
        self._min_stratum = min_stratum
        self._prior_row_count = prior_row_count
        self._prior_effective_n = prior_effective_n

    # ── public API ─────────────────────────────────────────────────────────

    def score(
        self,
        candidates: list[ActionCandidate],
        *,
        state: dict[str, Any],
        history: pd.DataFrame,
    ) -> list[ActionScore]:
        ident = self._identify_once()
        if not ident.identifiable:
            # The agent should never have reached here, but fall back to
            # uniform scoring so the loop still produces a usable action.
            return [ActionScore(c, 0.5, rationale="effect not identifiable") for c in candidates]

        # Restrict to the stratum matching the current context, so what comes
        # back is the *conditional* effect E[Y | do(X=a), C=c] rather than the
        # context-averaged one.  See _stratify for why this is load-bearing.
        stratum, conditioned_on = self._stratify(history, state)

        # Filter the history to columns the estimator actually needs.
        needed = [self._action_var, self._outcome_var, *sorted(ident.adjustment_set)]
        present_cols = [c for c in needed if c in stratum.columns]
        sub = stratum[present_cols] if present_cols else stratum

        cond_note = (
            f" | C={{{', '.join(f'{c}={state[c]!r}' for c in conditioned_on)}}}"
            if conditioned_on else " | C=∅ (context-averaged)"
        )
        weights = self._prior_weights(sub)
        results: list[ActionScore] = []
        for cand in candidates:
            est = self._estimator.estimate(
                data=sub,
                treatment=self._action_var,
                outcome=self._outcome_var,
                treatment_value=cand.name,
                adjustment_set=ident.adjustment_set,
                sample_weight=weights,
            )
            rationale = (
                f"E[{self._outcome_var} | do({self._action_var}={cand.name})"
                f"{cond_note}] "
                f"≈ {est.value:.3f} via back-door on Z={sorted(ident.adjustment_set)} "
                f"({est.method}, n={est.n_observations})"
            )
            results.append(ActionScore(
                action=cand,
                score=est.value if est.value == est.value else 0.0,  # NaN-safe
                confidence=(1.0 / est.standard_error) if est.standard_error else None,
                rationale=rationale,
                adjustment_set=ident.adjustment_set,
            ))
        return results

    # ── helpers ────────────────────────────────────────────────────────────

    def _default_conditioning(self, scm: SCM) -> tuple[str, ...]:
        """Context variables to condition on, most-exogenous first.

        Any variable that is neither the action, the outcome, nor a
        *descendant* of the action is safe to condition on: it is
        pre-treatment, so it cannot be a mediator or a collider on the
        causal path, and stratifying on it leaves back-door identification
        intact.  Returned in the SCM's topological order so the cascade in
        :meth:`_stratify` sheds the most downstream (least exogenous)
        variable first.

        Only stratifiable (discrete) variables qualify — conditioning on a
        continuous variable by equality would match almost nothing.
        """
        descendants = scm.graph.descendants(self._action_var)
        stratifiable = {VariableDomain.CATEGORICAL, VariableDomain.ORDINAL, VariableDomain.BINARY}
        return tuple(
            name for name in scm.graph.topological_order()
            if name not in descendants
            and name not in (self._action_var, self._outcome_var)
            and scm.variables[name].domain in stratifiable
        )

    def _stratify(
        self,
        history: pd.DataFrame,
        state: dict[str, Any],
    ) -> tuple[pd.DataFrame, tuple[str, ...]]:
        """Restrict ``history`` to rows matching the current context.

        Why this exists: :meth:`score` previously accepted ``state`` and never
        read it.  Every candidate's score was the context-*averaged* effect
        E[Y | do(X=a)], so the ranking was byte-identical for every task and
        every step — measured across three maximally different states, the
        scorer returned one ranking and always picked the same tool.

        That cannot express the policy this domain rewards.  Tool payoff is
        dominated by a tool x error-type affinity term (+0.25
        ``information_gained`` when they match, against a base range whose top
        is 0.60 — i.e. the affinity bonus is the difference between reachable
        and unreachable success).  Averaging over error types integrates that
        signal away entirely.  The LLM scorer, which simply sees the state in
        its prompt, beat the causal arm 65% to 30% for exactly this reason.

        Conditioning restores it: stratify on the context, estimate within the
        stratum.  When a full-context stratum is too thin to estimate from, drop
        the most downstream conditioning variable and retry — a coarsening
        cascade that trades context specificity for sample size, ending at the
        old context-averaged behaviour rather than at a garbage estimate.
        """
        usable = [
            c for c in self._conditioning
            if c in history.columns and c in state and state[c] is not None
        ]
        for depth in range(len(usable), 0, -1):
            cols = usable[:depth]
            mask = pd.Series(True, index=history.index)
            for col in cols:
                mask &= history[col] == state[col]
            stratum = history[mask]
            if len(stratum) >= self._min_stratum:
                return stratum, tuple(cols)
        return history, ()

    def _prior_weights(self, stratum: pd.DataFrame) -> pd.Series | None:
        """Down-weight warm-start rows to a bounded effective sample size.

        The warm-start prior is appended before any real observation, so prior
        rows occupy the first ``prior_row_count`` positions of the history and
        keep their index through stratification.

        Why this is needed: with an empty adjustment set the estimate for a tool
        is arithmetically the mean outcome of that tool's rows in the stratum.
        At a 1600-row prior each tool is backed by roughly 29 prior rows, so one
        real or counterfactual observation moves the estimate by about 0.009
        against decision margins of 0.095 to 0.31 — a shortfall of roughly 33x.
        No prompt, threshold or sample-count change can close an arithmetic gap;
        the prior simply outvotes evidence by construction.

        Treating the prior as a fixed number of *pseudo-observations* rather
        than as 1600 equally-weighted data points restores the semantics the
        design intended — seed the estimator, then let evidence override it.
        ``prior_effective_n`` is that pseudo-count, spread across the prior rows
        present in this stratum.  ``None`` disables weighting entirely and
        reproduces the previous behaviour exactly.
        """
        if self._prior_effective_n is None or self._prior_row_count <= 0 or stratum.empty:
            return None
        is_prior = stratum.index < self._prior_row_count
        n_prior_here = int(is_prior.sum())
        if n_prior_here == 0:
            return None
        w = pd.Series(1.0, index=stratum.index)
        w[is_prior] = min(1.0, self._prior_effective_n / n_prior_here)
        return w

    def _identify_once(self) -> IdentificationResult:
        if self._identification is None:
            self._identification = identify_effect(
                self._scm.graph, self._action_var, self._outcome_var,
            )
        return self._identification

    @property
    def adjustment_set(self) -> frozenset[str]:
        return self._identify_once().adjustment_set

    @property
    def conditioning_variables(self) -> tuple[str, ...]:
        """The pre-treatment context this scorer stratifies on, most exogenous first."""
        return self._conditioning
