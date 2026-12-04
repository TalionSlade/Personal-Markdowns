"""The proposed system: CausalPlanningAgent.

Wires the dissertation's components into the decision loop:

    Component 1 (Causal Graph Extractor)  →  hand-authored debugging SCM
                                              for the primary experiment;
                                              :class:`LLMGraphExtractor` for
                                              novel-domain transfer (§N3).
    Component 2 (Causal Planning Layer)   →  :class:`ActionScorer` —
                                              do-calculus over the SCM.

The agent is the only place these components are *composed*.  Every other
module is independently testable.

Why the agent does *not* extend the SCM at runtime:
    The SCM's graph is fixed at experiment start; the agent updates **only
    the data** the SCM sees, never the structural edges.  This is the
    load-bearing distinction between Causa's notion of "learning" and
    structure-learning approaches (§A6).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from causa.agents.base import (
    AgentChoice,
    AgentStep,
    BaseAgent,
    DecisionContext,
)
from causa.domain.tasks import DebuggingTask
from causa.ports.history import ObservationHistory
from causa.ports.scorer import ActionCandidate, ActionScorer
from causa.ports.tool import DebuggingTool


class CausalPlanningAgent(BaseAgent):
    """The dissertation's proposed agent.

    Parameters
    ----------
    scorer:
        Any :class:`ActionScorer` — the canonical configuration is the
        :class:`HybridActionScorer` (cold-start LLM → DoWhy steady-state).
        Swapping this is how §J3#2 ablates the do-calculus arm.
    history:
        The observation history the components read/write.
    tools, step_budget, action_variable, outcome_variable:
        Forwarded to :class:`BaseAgent`.
    epsilon:
        Probability of picking a uniformly random candidate instead of the
        scorer's argmax (§7.3.4: pure argmax never revisits a tool that
        scored low early, so a noisy prior's misjudgement can never
        self-correct). ``0.0`` (default) preserves the original behaviour.
    rng_seed:
        Seed for the exploration RNG; independent of any scorer/estimator
        randomness so exploration is reproducible on its own.
    name:
        Telemetry identifier; defaults to ``"causa.causal"`` but the eval
        runner overrides this for ablation variants so the result rows
        carry a self-describing arm label.
    """

    def __init__(
        self,
        *,
        scorer: ActionScorer,
        history: ObservationHistory,
        tools: dict[str, DebuggingTool],
        step_budget: int,
        action_variable: str,
        outcome_variable: str,
        success_threshold: float = 1.0,
        epsilon: float = 0.0,
        rng_seed: int = 42,
        name: str = "causa.causal",
    ) -> None:
        super().__init__(
            name=name,
            tools=tools,
            step_budget=step_budget,
            action_variable=action_variable,
            outcome_variable=outcome_variable,
            success_threshold=success_threshold,
        )
        self._scorer = scorer
        self._history = history
        self._epsilon = epsilon
        self._explore_rng = np.random.default_rng(rng_seed)

    # ── policy ────────────────────────────────────────────────────────────

    def _choose_action(
        self,
        *,
        candidates: list[ActionCandidate],
        context: DecisionContext,
        task: DebuggingTask,  # noqa: ARG002
    ) -> AgentChoice:
        df = self._history.as_dataframe()
        scored = self._scorer.score(candidates, state=context.state, history=df)
        if not scored:
            raise RuntimeError(
                f"{self.name}: scorer returned no scores for step "
                f"{context.step_index}; refusing to invent an action.",
            )
        if self._epsilon > 0.0 and self._explore_rng.random() < self._epsilon:
            best = scored[self._explore_rng.integers(0, len(scored))]
        else:
            best = max(scored, key=lambda s: s.score)
        return AgentChoice(action=best.action, all_scores=scored)

    # ── bookkeeping ───────────────────────────────────────────────────────

    def _after_step(
        self,
        *,
        step: AgentStep,
        task: DebuggingTask,  # noqa: ARG002
        state: dict[str, Any],  # noqa: ARG002
    ) -> None:
        # Append the real observation to the history — the data DoWhy will
        # see at the next step.
        self._history.append(step.observation)

    # ── helpers ───────────────────────────────────────────────────────────

    def _history_size(self) -> int:
        return self._history.n_observations
