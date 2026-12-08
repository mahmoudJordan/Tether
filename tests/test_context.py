from __future__ import annotations

from tether import ClearOldToolResults


def result_turn(text: str, n: int = 1):
    return {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": f"t{i}", "content": text} for i in range(n)
        ],
    }


def test_prune_keeps_recent_and_small_results():
    strategy = ClearOldToolResults(keep_last=1, min_chars=10)
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t0", "name": "x", "input": {}}],
        },
        result_turn("x" * 50, n=2),
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t0", "name": "x", "input": {}}],
        },
        result_turn("short"),
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t0", "name": "x", "input": {}}],
        },
        result_turn("y" * 50),
    ]
    pruned, cleared = strategy.prune(messages)
    assert cleared == 2
    assert pruned is not messages
    assert messages[2]["content"][0]["content"] == "x" * 50  # original untouched
    assert all(b["content"] == strategy.placeholder for b in pruned[2]["content"])
    assert pruned[4]["content"][0]["content"] == "short"  # below min_chars
    assert pruned[6]["content"][0]["content"] == "y" * 50  # most recent kept
    # idempotent
    again, cleared_again = strategy.prune(pruned)
    assert cleared_again == 0 and again is pruned


def test_prune_nothing_to_do():
    messages = [{"role": "user", "content": "hi"}]
    assert ClearOldToolResults().prune(messages) == (messages, 0)
