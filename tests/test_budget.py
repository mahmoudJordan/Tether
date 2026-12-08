from __future__ import annotations

import pytest
import tether.budget as budget_module
from anthropic.types import Usage
from tether import Budget, BudgetExceeded, BudgetTracker
from tether.pricing import DEFAULT_PRICES, ModelPrice, estimate_cost, resolve_price


def usage(inp: int, out: int, cache_read: int = 0, cache_write: int = 0) -> Usage:
    return Usage(
        input_tokens=inp,
        output_tokens=out,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_write,
    )


def test_resolve_price_prefix_and_unknown():
    assert resolve_price("claude-opus-5-5") is DEFAULT_PRICES["claude-opus-5-5"]
    assert resolve_price("claude-opus-5-5-20260101") is DEFAULT_PRICES["claude-opus-5-5"]
    # longest prefix: opus-5-5 beats opus-5
    assert resolve_price("claude-opus-5-5x") == DEFAULT_PRICES["claude-opus-5-5"]
    assert resolve_price("claude-opus-5") == DEFAULT_PRICES["claude-opus-5"]
    assert resolve_price("gpt-9") is None


def test_estimate_cost_matches_price_table():
    # Opus 5.5: $4 in, $20 out, cache read $0.20, cache write 1.25x input = $5
    cost = estimate_cost("claude-opus-5-5", usage(1_000_000, 1_000_000, 1_000_000, 1_000_000))
    assert cost == pytest.approx(4 + 20 + 0.20 + 5)


def test_estimate_cost_unknown_model_is_zero():
    assert estimate_cost("mystery", usage(10, 10)) == 0.0


def test_custom_price_table():
    prices = {"custom": ModelPrice(1.0, 2.0)}
    assert estimate_cost("custom", usage(1_000_000, 500_000), prices) == pytest.approx(2.0)
    assert ModelPrice(1.0, 2.0).effective_cache_read == pytest.approx(0.1)
    assert ModelPrice(1.0, 2.0, cache_read=0.05).effective_cache_read == 0.05


def test_tracker_accumulates_and_reports_cost():
    tracker = BudgetTracker(Budget())
    cost = tracker.record_model_call("claude-haiku-5-5", usage(1_000_000, 0))
    assert cost == pytest.approx(0.10)
    tracker.record_model_call("claude-haiku-5-5", usage(0, 1_000_000, cache_read=10))
    totals = tracker.snapshot()
    assert totals.turns == 2
    assert totals.input_tokens == 1_000_000
    assert totals.output_tokens == 1_000_000
    assert totals.cache_read_input_tokens == 10
    assert totals.total_tokens == 2_000_010
    assert totals.cost_usd == pytest.approx(0.60, rel=1e-3)
    assert totals.to_dict()["turns"] == 2


def test_max_turns_checked_before_turn():
    tracker = BudgetTracker(Budget(max_turns=1))
    tracker.check_before_turn()
    tracker.record_model_call("claude-haiku-5-5", usage(1, 1))
    with pytest.raises(BudgetExceeded) as info:
        tracker.check_before_turn()
    assert info.value.kind == "max_turns"
    assert info.value.limit == 1
    assert "budget exceeded" in str(info.value)


def test_cost_limit():
    tracker = BudgetTracker(Budget(max_cost_usd=0.05))
    with pytest.raises(BudgetExceeded) as info:
        tracker.record_model_call("claude-opus-5-5", usage(100_000, 0))  # $0.40
    assert info.value.kind == "max_cost_usd"


@pytest.mark.parametrize(
    "budget, kind",
    [
        (Budget(max_input_tokens=5), "max_input_tokens"),
        (Budget(max_output_tokens=5), "max_output_tokens"),
        (Budget(max_total_tokens=15), "max_total_tokens"),
    ],
)
def test_token_limits(budget: Budget, kind: str):
    tracker = BudgetTracker(budget)
    with pytest.raises(BudgetExceeded) as info:
        tracker.record_model_call("claude-haiku-5-5", usage(10, 10))
    assert info.value.kind == kind


def test_tool_call_limit():
    tracker = BudgetTracker(Budget(max_tool_calls=1))
    tracker.record_tool_call()
    with pytest.raises(BudgetExceeded):
        tracker.record_tool_call()


def test_time_limit(monkeypatch: pytest.MonkeyPatch):
    clock = iter([0.0, 0.0, 100.0, 100.0])
    monkeypatch.setattr(budget_module.time, "monotonic", lambda: next(clock))
    tracker = BudgetTracker(Budget(max_seconds=10))
    tracker.check_before_turn()
    with pytest.raises(BudgetExceeded) as info:
        tracker.check_before_turn()
    assert info.value.kind == "max_seconds"


def test_unlimited_budget_never_trips():
    tracker = BudgetTracker(Budget.unlimited())
    for _ in range(100):
        tracker.check_before_turn()
        tracker.record_model_call("claude-opus-5-5", usage(1_000_000, 1_000_000))
        tracker.record_tool_call()
