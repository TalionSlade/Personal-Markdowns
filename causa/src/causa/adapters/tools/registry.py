"""Tool registry — default debugging tool set."""

from __future__ import annotations

from causa.adapters.tools.stubs import (
    StubCodeSearchTool,
    StubDocumentationLookupTool,
    StubLogInspectorTool,
    StubPatchGeneratorTool,
    StubRegressionCheckerTool,
    StubStaticAnalyzerTool,
    StubTestRunnerTool,
)
from causa.ports.tool import DebuggingTool


def make_tool_registry() -> dict[str, DebuggingTool]:
    """Return the canonical 7-tool debugging action space.

    The environment's tool/error-type affinities are deliberately NOT
    configurable.  Shifting them would also invalidate the domain knowledge a
    real LLM brings to the counterfactual query, leaving Component 3 no
    better-informed source than the prior it is meant to correct.  The
    prior-environment mismatch experiment shifts the *prior* instead — see
    :func:`causa.planning.warm_start._shifted_priors`.
    """
    tools: list[DebuggingTool] = [
        StubCodeSearchTool(),
        StubStaticAnalyzerTool(),
        StubTestRunnerTool(),
        StubLogInspectorTool(),
        StubDocumentationLookupTool(),
        StubPatchGeneratorTool(),
        StubRegressionCheckerTool(),
    ]
    return {t.name: t for t in tools}
