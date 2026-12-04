"""Shared domain knowledge about each tool's expected information yield.

This mirrors the per-tool ranges hard-coded in
:mod:`causa.adapters.tools.stubs` (the deterministic tool-execution
simulator). It exists as its own domain-level module, not imported *from*
the adapter, so that :mod:`causa.planning.warm_start` (planning layer) can
condition its synthetic prior on genuine tool-quality knowledge without a
planning -> adapter dependency.

Prior to this module, ``SyntheticWarmStart`` sampled ``information_gained``
independent of ``tool_selected`` (see dissertation report §7.3.2/§7.3.4) --
every warm-start row carried zero tool-quality signal. Fixing that requires
*some* notion of which tools tend to be better, and the only such notion
that exists in the codebase is this affinity table, so it is deliberately
duplicated here rather than derived. If the stub tool parameters in
``adapters/tools/stubs.py`` change, update this table to match.
"""

from __future__ import annotations

from typing import NamedTuple


class ToolInfoPrior(NamedTuple):
    base_low: float
    base_high: float
    affinity: tuple[str, ...]  # error types this tool is particularly good for


TOOL_INFO_PRIORS: dict[str, ToolInfoPrior] = {
    "code_search":          ToolInfoPrior(0.20, 0.60, ("ref_error", "import_error")),
    "static_analyzer":      ToolInfoPrior(0.20, 0.60, ("type_error",)),
    "test_runner":          ToolInfoPrior(0.20, 0.60, ("assertion_error", "logic_error")),
    "log_inspector":        ToolInfoPrior(0.20, 0.60, ("runtime_error",)),
    "documentation_lookup": ToolInfoPrior(0.20, 0.60, ("attribute_error", "import_error")),
    "patch_generator":      ToolInfoPrior(0.35, 0.85, ()),
    "regression_checker":   ToolInfoPrior(0.25, 0.55, ()),
}
