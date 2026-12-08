"""Hard limits on what one agent run may consume.

A :class:`Budget` is declarative: it only holds the ceilings. The :class:`Agent` creates
a :class:`BudgetTracker` per run, feeds it every model response and tool call, and stops
the run gracefully (``RunResult.stop_reason == "budget_exceeded"``) the moment a limit
is crossed. No tool is executed once the budget is blown.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field

from anthropic.types import Usage

from tether.errors import BudgetExceeded
from tether.pricing import ModelPrice, estimate_cost


@dataclass(frozen=True, slots=True)
class Budget:
    """Ceilings for a single run. ``None`` disables that particular limit.

    Attributes:
        max_turns: Maximum number of model calls in the loop.
        max_tool_calls: Maximum number of tool invocations (denied calls do not count).
        max_input_tokens: Cumulative uncached input tokens.
        max_output_tokens: Cumulative output tokens.
        max_total_tokens: Cumulative input + output tokens (cache tokens included).
        max_cost_usd: Cumulative estimated cost in USD.
        max_seconds: Wall-clock time from the first model call.
        prices: Optional override of the pricing table used for cost estimates.
    """

    max_turns: int | None = 50
    max_tool_calls: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_total_tokens: int | None = None
    max_cost_usd: float | None = None
    max_seconds: float | None = None
    prices: dict[str, ModelPrice] | None = None

    @classmethod
    def unlimited(cls) -> Budget:
        """A budget with every limit disabled (still records usage and cost)."""
        return cls(max_turns=None)


@dataclass(slots=True)
class UsageTotals:
    """Running totals accumulated over one run."""

    turns: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cost_usd: float = 0.0
    elapsed_seconds: float = 0.0

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_creation_input_tokens
            + self.cache_read_input_tokens
        )

    def to_dict(self) -> dict[str, float | int]:
        return {
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }


@dataclass(slots=True)
class BudgetTracker:
    """Accumulates usage for one run and checks it against a :class:`Budget`."""

    budget: Budget
    totals: UsageTotals = field(default_factory=UsageTotals)
    _started_at: float | None = field(default=None, repr=False)

    def start(self) -> None:
        if self._started_at is None:
            self._started_at = time.monotonic()

    def _refresh_elapsed(self) -> None:
        if self._started_at is not None:
            self.totals.elapsed_seconds = time.monotonic() - self._started_at

    def check_before_turn(self) -> None:
        """Raise :class:`BudgetExceeded` if another model call is not allowed."""
        self.start()
        self._refresh_elapsed()
        limits = self.budget
        if limits.max_turns is not None and self.totals.turns >= limits.max_turns:
            raise BudgetExceeded("max_turns", limits.max_turns, self.totals.turns + 1)
        if limits.max_seconds is not None and self.totals.elapsed_seconds > limits.max_seconds:
            raise BudgetExceeded("max_seconds", limits.max_seconds, self.totals.elapsed_seconds)

    def record_model_call(self, model: str, usage: Usage) -> float:
        """Add one response's usage, return its estimated cost, and enforce token/cost limits."""
        self.start()
        cost = estimate_cost(model, usage, self.budget.prices)
        t = self.totals
        t.turns += 1
        t.input_tokens += usage.input_tokens
        t.output_tokens += usage.output_tokens
        t.cache_creation_input_tokens += usage.cache_creation_input_tokens or 0
        t.cache_read_input_tokens += usage.cache_read_input_tokens or 0
        t.cost_usd += cost
        self._refresh_elapsed()

        limits = self.budget
        if limits.max_input_tokens is not None and t.input_tokens > limits.max_input_tokens:
            raise BudgetExceeded("max_input_tokens", limits.max_input_tokens, t.input_tokens)
        if limits.max_output_tokens is not None and t.output_tokens > limits.max_output_tokens:
            raise BudgetExceeded("max_output_tokens", limits.max_output_tokens, t.output_tokens)
        if limits.max_total_tokens is not None and t.total_tokens > limits.max_total_tokens:
            raise BudgetExceeded("max_total_tokens", limits.max_total_tokens, t.total_tokens)
        if limits.max_cost_usd is not None and t.cost_usd > limits.max_cost_usd:
            raise BudgetExceeded("max_cost_usd", limits.max_cost_usd, t.cost_usd)
        return cost

    def record_tool_call(self) -> None:
        """Count one executed tool call and enforce ``max_tool_calls``."""
        self.totals.tool_calls += 1
        limit = self.budget.max_tool_calls
        if limit is not None and self.totals.tool_calls > limit:
            raise BudgetExceeded("max_tool_calls", limit, self.totals.tool_calls)

    def snapshot(self) -> UsageTotals:
        self._refresh_elapsed()
        return dataclasses.replace(self.totals)
