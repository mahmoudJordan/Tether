"""Token pricing for cost estimation.

Prices are USD per one million tokens and come from Anthropic's public price list.
They are a *convenience* for budgeting and reporting, not an invoice: check the live
pricing page before relying on them for billing decisions. Override or extend the
table by passing your own mapping to :class:`~tether.budget.Budget`.
"""

from __future__ import annotations

from dataclasses import dataclass

from anthropic.types import Usage


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """Per-million-token prices for one model."""

    input: float
    output: float
    cache_write: float | None = None
    cache_read: float | None = None

    @property
    def effective_cache_write(self) -> float:
        """Cache writes cost 1.25x the input price unless the model lists its own rate."""
        return self.cache_write if self.cache_write is not None else self.input * 1.25

    @property
    def effective_cache_read(self) -> float:
        """Cache reads cost 0.1x the input price unless the model lists its own rate."""
        return self.cache_read if self.cache_read is not None else self.input * 0.1


# Longest matching prefix wins, so ``claude-opus-5-5-something`` resolves to Opus 5.5.
DEFAULT_PRICES: dict[str, ModelPrice] = {
    "claude-fable-5-2": ModelPrice(8.00, 40.00, cache_read=0.20),
    "claude-mythos-5-2": ModelPrice(8.00, 40.00, cache_read=0.20),
    "claude-fable-5-1": ModelPrice(10.00, 50.00),
    "claude-mythos-5-1": ModelPrice(10.00, 50.00),
    "claude-fable-5": ModelPrice(10.00, 50.00),
    "claude-opus-5-5": ModelPrice(4.00, 20.00, cache_read=0.20),
    "claude-opus-5": ModelPrice(5.00, 25.00),
    "claude-opus-4-8": ModelPrice(5.00, 25.00),
    "claude-opus-4-7": ModelPrice(5.00, 25.00),
    "claude-opus-4-6": ModelPrice(5.00, 25.00),
    "claude-sonnet-5-5": ModelPrice(2.00, 10.00, cache_read=0.10),
    "claude-sonnet-5": ModelPrice(2.00, 10.00),
    "claude-sonnet-4-6": ModelPrice(3.00, 15.00),
    "claude-haiku-5-5": ModelPrice(0.10, 0.50),
    "claude-haiku-4-5": ModelPrice(1.00, 5.00),
}


def resolve_price(model: str, prices: dict[str, ModelPrice] | None = None) -> ModelPrice | None:
    """Find the price entry for ``model`` by longest prefix match.

    Returns ``None`` when the model is unknown; callers should then report a cost of
    zero and surface the fact rather than guess.
    """
    table = DEFAULT_PRICES if prices is None else prices
    if model in table:
        return table[model]
    candidates = [key for key in table if model.startswith(key)]
    if not candidates:
        return None
    return table[max(candidates, key=len)]


def estimate_cost(
    model: str,
    usage: Usage,
    prices: dict[str, ModelPrice] | None = None,
) -> float:
    """Estimate the USD cost of one API response from its ``usage`` block."""
    price = resolve_price(model, prices)
    if price is None:
        return 0.0
    per_token = 1 / 1_000_000
    cost = usage.input_tokens * price.input + usage.output_tokens * price.output
    cost += (usage.cache_creation_input_tokens or 0) * price.effective_cache_write
    cost += (usage.cache_read_input_tokens or 0) * price.effective_cache_read
    return cost * per_token
