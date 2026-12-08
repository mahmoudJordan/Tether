"""Exception hierarchy for Tether.

Every exception raised by Tether itself derives from :class:`TetherError`, so callers
can catch one base class. Exceptions raised by the Anthropic SDK (rate limits,
authentication failures, ...) are *not* wrapped: they propagate unchanged so that the
SDK's typed error classes stay usable.
"""

from __future__ import annotations


class TetherError(Exception):
    """Base class for all Tether errors."""


class ToolError(TetherError):
    """Raised inside a tool to report a failure the model should see.

    The agent converts it into an ``is_error`` tool result instead of aborting the run,
    so the model can recover (retry with different arguments, pick another tool, or
    explain the problem to the user).
    """


class ToolDefinitionError(TetherError):
    """A tool was defined incorrectly (bad signature, duplicate name, missing docstring)."""


class PolicyError(TetherError):
    """A policy file is malformed or references something that does not exist."""


class BudgetExceeded(TetherError):
    """A run crossed one of its :class:`~tether.budget.Budget` limits.

    Attributes:
        kind: Which limit was crossed, e.g. ``"max_cost_usd"`` or ``"max_turns"``.
        limit: The configured ceiling.
        actual: The value that crossed it.
    """

    def __init__(self, kind: str, limit: float, actual: float) -> None:
        self.kind = kind
        self.limit = limit
        self.actual = actual
        super().__init__(f"budget exceeded: {kind} limit {limit:g}, reached {actual:g}")


class CassetteMiss(TetherError):
    """A replayed run issued a model request the cassette has no recording for."""


class ReplayError(TetherError):
    """A cassette file is malformed or incompatible with this version."""
