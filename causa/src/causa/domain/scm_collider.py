"""The M-bias debugging SCM — the graph on which do-calculus is not vacuous.

Why this module exists
----------------------
The canonical debugging SCM in :mod:`causa.domain.scm_debugging` contains **no
back-door path** from ``tool_selected`` to ``tests_passed``.  Its admissible
adjustment set is empty, and — verified against this package's own
``_is_backdoor_set`` — so is *every* subset of pre-treatment variables,
including the DAG-free heuristic "adjust for every pre-treatment covariate you
logged".  On that graph ``E[Y | do(X)] ≡ E[Y | X]``, the causal machinery is
provably redundant with temporal ordering, and no experiment run on it can
demonstrate a benefit from identification.

This module supplies the smallest realistic modification under which that stops
being true: a **pre-treatment collider**.

    dev_thoroughness  ──►  tool_selected  ──►  tests_passed
            │                                       ▲
            ▼                                       │
    context_available  ◄──  repo_instrumentation ───┘

``dev_thoroughness`` and ``repo_instrumentation`` are latent — never logged, and
absent from the data handed to any estimator.  The path

    tool_selected ← dev_thoroughness → context_available ← repo_instrumentation → tests_passed

is **blocked at the collider** ``context_available`` and therefore transmits no
association.  Conditioning on ``context_available`` *opens* it, so an estimator
that adjusts for every pre-treatment covariate becomes biased, while one that
consults the graph does not.

Why this is not a benchmark built to make the method win
-------------------------------------------------------
1. **The graph-aware arm uses strictly LESS information.**  It conditions on
   ``{error_message_type, codebase_structure}``; the temporal-ordering arm
   conditions on that set *plus* ``context_available``.  A benchmark cannot be
   rigged in favour of a method that sees a strict subset of the data.  The
   graph's contribution here is negative knowledge — knowing what *not* to
   condition on — which is precisely what temporal ordering cannot supply.

2. **No mechanism was deleted to make room for the collider.**  The original SCM
   declares ``context_available → information_gained``, but the tool simulator
   never implemented it: measured mean ``information_gained`` by context level is
   0.4653 / 0.4631 / 0.4634, a spread of 0.0023 against a per-tool range of 0.40.
   ``context_available`` entered only as hash salt.  The edge was an assertion the
   simulator never honoured, so removing it removes a claim, not a behaviour.

3. **The confounding structure is independently motivated.**  A developer's
   thoroughness plausibly drives both which tool they reach for and how much
   context ends up in the ticket; repository instrumentation quality plausibly
   drives both the available context and whether the suite passes.  Both would be
   written down by anyone modelling this domain before knowing which estimator
   they favour.

4. **κ = 0 is a pre-registered null control.**  At zero collider strength the two
   arms must agree to numerical tolerance.  If they do not, the effect is not the
   collider and the design is void.

The outcome mechanism deliberately keeps the tool × error-type affinity
structure of the original domain, so decision margins remain comparable and the
question "does the bias exceed the margin?" stays meaningful.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from causa.core.scm import SCM, SCMBuilder, VariableDomain

COLLIDER_SCM_NAME = "debugging_scm_collider_v2"

ERROR_TYPES = (
    "type_error", "value_error", "ref_error", "import_error",
    "attribute_error", "assertion_error", "logic_error", "runtime_error",
)
CODEBASE_STRUCTURES = ("small_flat", "medium_modular", "large_layered")
CONTEXT_LEVELS = ("none", "partial", "rich")
TOOLS = (
    "code_search", "static_analyzer", "test_runner", "log_inspector",
    "documentation_lookup", "patch_generator", "regression_checker",
)

# Tool × error-type affinity, carried over unchanged from the original domain.
AFFINITY: dict[str, tuple[str, ...]] = {
    "code_search": ("ref_error", "import_error"),
    "static_analyzer": ("type_error",),
    "test_runner": ("assertion_error", "logic_error"),
    "log_inspector": ("runtime_error",),
    "documentation_lookup": ("attribute_error", "import_error"),
    "patch_generator": (),
    "regression_checker": (),
}
BASE_QUALITY: dict[str, float] = {
    "code_search": 0.40, "static_analyzer": 0.40, "test_runner": 0.40,
    "log_inspector": 0.40, "documentation_lookup": 0.40,
    "patch_generator": 0.60, "regression_checker": 0.40,
}
AFFINITY_BONUS = 0.25
CODEBASE_PENALTY = {"small_flat": 0.05, "medium_modular": 0.0, "large_layered": -0.05}

# Strength of repo_instrumentation -> tests_passed. This is what the opened
# collider path smuggles into the estimate.
INSTRUMENTATION_EFFECT = 0.30

# The observed pre-treatment variables, in the order a practitioner would log them.
OBSERVED_PRETREATMENT = ("error_message_type", "codebase_structure", "context_available")
LATENT = ("dev_thoroughness", "repo_instrumentation")


def build_collider_scm() -> SCM:
    """The M-bias variant of the debugging SCM (latents included as nodes)."""
    b = SCMBuilder(COLLIDER_SCM_NAME)
    b.observational("dev_thoroughness", VariableDomain.CONTINUOUS,
                    description="LATENT. How systematically the developer works.")
    b.observational("repo_instrumentation", VariableDomain.CONTINUOUS,
                    description="LATENT. Logging/CI quality of the repository.")
    b.observational("error_message_type", VariableDomain.CATEGORICAL, levels=ERROR_TYPES,
                    description="The kind of error encountered.")
    b.observational("codebase_structure", VariableDomain.CATEGORICAL, levels=CODEBASE_STRUCTURES,
                    description="Structural classification of the repository.")
    b.observational("context_available", VariableDomain.ORDINAL, levels=CONTEXT_LEVELS,
                    description="COLLIDER. Context in the ticket: caused by developer "
                                "thoroughness and by repository instrumentation.")
    b.action("tool_selected", VariableDomain.CATEGORICAL, levels=TOOLS,
             description="The tool invoked. The do-variable.")
    b.outcome("tests_passed", VariableDomain.CONTINUOUS,
              description="Outcome score in [0,1].")

    b.edge("dev_thoroughness", "tool_selected", "thorough developers reach for different tools")
    b.edge("dev_thoroughness", "context_available", "thorough developers write fuller tickets")
    b.edge("repo_instrumentation", "context_available", "instrumented repos surface more context")
    b.edge("repo_instrumentation", "tests_passed", "instrumented repos are easier to fix correctly")
    b.edge("error_message_type", "tests_passed", "error kind shapes what a fix requires")
    b.edge("codebase_structure", "tests_passed", "structure shapes fix difficulty")
    b.edge("tool_selected", "tests_passed", "the tool determines what is learned")
    return b.build()


def true_outcome_mean(tool: str, error_type: str, codebase: str,
                      quality: dict[str, float] | None = None) -> float:
    """E[tests_passed | do(tool), error_type, codebase], exogenous noise averaged out."""
    q = (quality or BASE_QUALITY)[tool]
    if error_type in AFFINITY[tool]:
        q += AFFINITY_BONUS
    return float(np.clip(q + CODEBASE_PENALTY[codebase], 0.0, 1.0))


@dataclass(frozen=True)
class ColliderDGP:
    """Generative process for the M-bias SCM.

    Parameters
    ----------
    kappa:
        Strength of BOTH edges into the collider ``context_available``.  At
        ``0.0`` the collider has no parents in effect, the M-bias path carries
        nothing, and the two adjustment strategies must coincide — the
        pre-registered null control.
    policy_strength:
        How strongly the logging policy's tool choice depends on the latent
        ``dev_thoroughness``.  Zero would make the observational log a
        randomised trial.
    seed:
        Reproducibility.
    """

    kappa: float = 0.8
    policy_strength: float = 1.2
    seed: int = 42
    adverse: bool = False
    """Direction of the collider bias relative to the best action.

    The bias induced by conditioning on the collider is systematic, not random,
    so whether it *matters* depends on which tool it inflates. With
    ``adverse=False`` the logging policy associates the genuinely best tool with
    low ``dev_thoroughness``; conditioning on the collider then inflates that
    tool's estimate, and the bias is rank-PRESERVING — the biased estimator still
    picks correctly. With ``adverse=True`` the association is reversed, so the
    bias deflates the best tool and works against the decision.

    Both directions are reported. A study that only ran the adverse direction
    would be choosing the sign after seeing which one favours the method."""

    margin: float | None = None
    """Decision margin between the best tool and the runner-up.

    ``None`` keeps the domain's natural margin (0.1375). Setting it rescales
    ``patch_generator``'s quality so the gap to the runner-up equals this value,
    which is how the boundary — the point at which collider bias becomes large
    enough to flip the selected action — is located."""

    def _quality(self) -> dict[str, float]:
        if self.margin is None:
            return BASE_QUALITY
        q = dict(BASE_QUALITY)
        # runner-up mean across the exogenous grid, with patch_generator excluded
        runner = max(
            float(np.mean([true_outcome_mean(t, e, c)
                           for e in ERROR_TYPES for c in CODEBASE_STRUCTURES]))
            for t in TOOLS if t != "patch_generator"
        )
        base_pg = float(np.mean([true_outcome_mean("patch_generator", e, c)
                                 for e in ERROR_TYPES for c in CODEBASE_STRUCTURES]))
        q["patch_generator"] = BASE_QUALITY["patch_generator"] + (runner + self.margin - base_pg)
        return q

    def sample(self, n: int) -> "tuple[np.ndarray, dict[str, np.ndarray]]":
        rng = np.random.default_rng(self.seed)
        u_dev = rng.normal(size=n)
        u_repo = rng.normal(size=n)
        err = rng.choice(ERROR_TYPES, size=n)
        cb = rng.choice(CODEBASE_STRUCTURES, size=n)

        # COLLIDER: both latents feed context_available.
        ctx_latent = self.kappa * u_dev + self.kappa * u_repo + rng.normal(scale=0.5, size=n)
        ctx = np.where(ctx_latent < -0.6, "none",
                       np.where(ctx_latent < 0.6, "partial", "rich"))

        # Behaviour policy: which tool got logged depends on developer thoroughness.
        # Thorough developers skew toward diagnostic tools, hurried ones toward
        # patch_generator. This is what makes the log observational, not an RCT.
        order = np.array(TOOLS)
        logits = np.zeros((n, len(TOOLS)))
        sign = -1.0 if self.adverse else 1.0
        for j, t in enumerate(order):
            tilt = 1.0 if t in ("code_search", "static_analyzer", "log_inspector") else -1.0
            if t == "patch_generator":
                tilt = -1.5
            logits[:, j] = self.policy_strength * (sign * tilt) * u_dev
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        cum = probs.cumsum(axis=1)
        draws = rng.random((n, 1))
        tool = order[(draws < cum).argmax(axis=1)]

        qual = self._quality()
        base = np.array([true_outcome_mean(t, e, c, qual)
                         for t, e, c in zip(tool, err, cb, strict=True)])
        y = np.clip(base + INSTRUMENTATION_EFFECT * u_repo + rng.normal(scale=0.10, size=n), 0.0, 1.0)

        return y, {
            "error_message_type": err,
            "codebase_structure": cb,
            "context_available": ctx,
            "tool_selected": tool,
            "tests_passed": y,
        }

    def ground_truth(self) -> dict[str, float]:
        """Exact E[tests_passed | do(tool = t)], marginal over error type and codebase.

        ``do(tool = t)`` severs ``dev_thoroughness → tool_selected``, and
        ``repo_instrumentation`` has mean zero, so the interventional mean is
        just the average of the structural mean over the (uniform) exogenous
        distribution of error type and codebase structure.
        """
        qual = self._quality()
        return {
            t: float(np.mean([true_outcome_mean(t, e, c, qual)
                              for e in ERROR_TYPES for c in CODEBASE_STRUCTURES]))
            for t in TOOLS
        }
