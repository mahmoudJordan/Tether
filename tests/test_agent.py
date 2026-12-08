from __future__ import annotations

import asyncio

import pytest
from tether import (
    Action,
    Agent,
    Budget,
    ClearOldToolResults,
    Policy,
    Rule,
    ScriptedModel,
    TetherError,
    text_response,
    tool,
    tool_use_response,
)
from tether.models import ScriptExhausted, build_message
from tether.tracing import (
    APPROVAL_REQUESTED,
    BUDGET_EXCEEDED,
    CONTEXT_PRUNED,
    ERROR,
    POLICY_DECIDED,
    RUN_FINISHED,
    TOOL_FINISHED,
)


def tool_results(result):
    """All tool_result blocks from the transcript, in order."""
    blocks = []
    for message in result.messages:
        if message["role"] == "user" and isinstance(message["content"], list):
            blocks.extend(b for b in message["content"] if b.get("type") == "tool_result")
    return blocks


async def test_text_only_run(add_tool):
    model = ScriptedModel([text_response("Hello!")])
    agent = Agent(model=model, tools=[add_tool], system="be brief")
    chunks: list[str] = []
    result = await agent.run("hi", on_text=chunks.append)
    assert result.ok and result.text == "Hello!"
    assert chunks == ["Hello!"]
    assert result.usage.turns == 1
    assert result.messages[0] == {"role": "user", "content": "hi"}
    assert result.messages[1]["role"] == "assistant"
    # request shape: cached system prompt, tools with eager streaming, adaptive thinking
    request = model.requests[0]
    kwargs = request.to_kwargs()
    assert kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert kwargs["tools"][0]["name"] == "add"
    assert kwargs["tools"][0]["eager_input_streaming"] is True
    assert kwargs["thinking"] == {"type": "adaptive"}
    assert request.model == "claude-opus-5-5"


async def test_tool_call_round_trip(add_tool):
    model = ScriptedModel(
        [tool_use_response(("add", {"a": 2, "b": 3}), text="Let me add."), text_response("5")]
    )
    agent = Agent(model=model, tools=[add_tool])
    result = await agent.run("2+3?")
    assert result.text == "5"
    assert result.usage.turns == 2
    assert result.usage.tool_calls == 1
    blocks = tool_results(result)
    assert len(blocks) == 1 and blocks[0]["content"] == "5" and "is_error" not in blocks[0]
    # second request carries the assistant tool_use and the tool_result
    second = model.requests[1].messages
    assert second[1]["content"][1]["type"] == "tool_use"
    assert second[2]["content"][0]["tool_use_id"] == blocks[0]["tool_use_id"]
    assert [e.data["tool"] for e in result.trace.of_type(TOOL_FINISHED)] == ["add"]


async def test_parallel_tool_calls_run_concurrently():
    order: list[str] = []

    @tool
    async def slow(name: str, delay: float) -> str:
        """Sleep then return.

        Args:
            name: Label.
            delay: Seconds.
        """
        order.append(f"start {name}")
        await asyncio.sleep(delay)
        order.append(f"end {name}")
        return name

    model = ScriptedModel(
        [
            tool_use_response(
                ("slow", {"name": "a", "delay": 0.05}), ("slow", {"name": "b", "delay": 0.0})
            ),
            text_response("done"),
        ]
    )
    result = await Agent(model=model, tools=[slow]).run("go")
    assert result.ok
    # b finished before a, so they overlapped
    assert order.index("end b") < order.index("end a")
    blocks = tool_results(result)
    # results are returned in the model's requested order, as one user message
    assert [b["content"] for b in blocks] == ["a", "b"]
    assert len([m for m in result.messages if m["role"] == "user"]) == 2


async def test_unknown_tool_is_error_result(add_tool):
    model = ScriptedModel([tool_use_response(("nope", {})), text_response("ok")])
    result = await Agent(model=model, tools=[add_tool]).run("x")
    block = tool_results(result)[0]
    assert block["is_error"] is True
    assert "Unknown tool 'nope'" in block["content"]
    assert "add" in block["content"]


async def test_policy_deny_blocks_execution():
    calls = []

    @tool
    def danger(x: int) -> str:
        """Dangerous."""
        calls.append(x)
        return "ran"

    policy = Policy([Rule(tool="danger", action=Action.DENY, reason="not today")])
    model = ScriptedModel([tool_use_response(("danger", {"x": 1})), text_response("fine")])
    result = await Agent(model=model, tools=[danger], policy=policy).run("x")
    assert calls == []
    block = tool_results(result)[0]
    assert block["is_error"] is True and "not today" in block["content"]
    decisions = result.trace.of_type(POLICY_DECIDED)
    assert decisions[0].data["action"] == "deny"
    assert result.usage.tool_calls == 0  # denied calls do not count against the budget


async def test_ask_default_denies_without_approver(add_tool):
    model = ScriptedModel([tool_use_response(("add", {"a": 1, "b": 1})), text_response("hm")])
    result = await Agent(model=model, tools=[add_tool], policy=Policy.ask_all()).run("x")
    block = tool_results(result)[0]
    assert block["is_error"] is True and "declined" in block["content"]
    assert len(result.trace.of_type(APPROVAL_REQUESTED)) == 1


async def test_ask_with_custom_approver(add_tool):
    seen = []

    async def approver(request):
        seen.append((request.tool, dict(request.arguments), request.turn))
        return request.arguments["a"] == 1

    model = ScriptedModel(
        [
            tool_use_response(("add", {"a": 1, "b": 1}), ("add", {"a": 2, "b": 2})),
            text_response("ok"),
        ]
    )
    agent = Agent(model=model, tools=[add_tool], policy=Policy.ask_all(), approval=approver)
    result = await agent.run("x")
    assert seen == [("add", {"a": 1, "b": 1}, 1), ("add", {"a": 2, "b": 2}, 1)]
    blocks = tool_results(result)
    assert blocks[0]["content"] == "2"
    assert blocks[1]["is_error"] is True


async def test_budget_max_turns_stops_gracefully(add_tool):
    responses = [tool_use_response(("add", {"a": 1, "b": 1})) for _ in range(10)]
    model = ScriptedModel(responses)
    result = await Agent(model=model, tools=[add_tool], budget=Budget(max_turns=3)).run("loop")
    assert result.stop_reason == "budget_exceeded"
    assert result.budget_violation is not None and result.budget_violation.kind == "max_turns"
    assert result.usage.turns == 3
    assert model.remaining == 7
    assert result.trace.of_type(BUDGET_EXCEEDED)[0].data["kind"] == "max_turns"
    assert result.trace.of_type(RUN_FINISHED)[0].data["stop_reason"] == "budget_exceeded"


async def test_budget_cost_exceeded_skips_tools(add_tool):
    expensive = tool_use_response(
        ("add", {"a": 1, "b": 1}), input_tokens=1_000_000, output_tokens=0
    )
    model = ScriptedModel([expensive, text_response("never")])
    agent = Agent(
        model=model, model_id="claude-opus-5-5", tools=[add_tool], budget=Budget(max_cost_usd=1.0)
    )
    result = await agent.run("x")
    assert result.stop_reason == "budget_exceeded"
    assert result.budget_violation.kind == "max_cost_usd"
    assert tool_results(result) == []  # the tool never ran
    assert result.usage.cost_usd == pytest.approx(4.0)


async def test_budget_max_tool_calls(add_tool):
    model = ScriptedModel(
        [
            tool_use_response(
                ("add", {"a": 1, "b": 1}), ("add", {"a": 2, "b": 2}), ("add", {"a": 3, "b": 3})
            ),
            text_response("never"),
        ]
    )
    result = await Agent(model=model, tools=[add_tool], budget=Budget(max_tool_calls=1)).run("x")
    assert result.stop_reason == "budget_exceeded"
    blocks = tool_results(result)
    assert len(blocks) == 3
    assert blocks[0]["content"] == "2"
    assert all(b.get("is_error") for b in blocks[1:])
    assert result.usage.tool_calls == 2  # the second call tripped the limit while counting


async def test_max_tokens_with_tool_use_does_not_execute(add_tool):
    calls = []

    @tool
    def spy(x: int) -> str:
        """spy"""
        calls.append(x)
        return "ran"

    model = ScriptedModel([tool_use_response(("spy", {"x": 1}), stop_reason="max_tokens")])
    result = await Agent(model=model, tools=[spy]).run("x")
    assert result.stop_reason == "max_tokens"
    assert calls == []
    assert "truncated" in (result.note or "")


async def test_max_tokens_text_only():
    model = ScriptedModel([text_response("partial...", stop_reason="max_tokens")])
    result = await Agent(model=model).run("x")
    assert result.stop_reason == "max_tokens" and result.text == "partial..."


async def test_refusal_stops_and_reports_details():
    message = build_message([{"type": "text", "text": ""}], stop_reason="refusal")
    model = ScriptedModel([message])
    result = await Agent(model=model).run("x")
    assert result.stop_reason == "refusal"


async def test_pause_turn_continues():
    model = ScriptedModel(
        [text_response("working", stop_reason="pause_turn"), text_response("finished")]
    )
    result = await Agent(model=model).run("x")
    assert result.ok and result.text == "finished"
    assert result.usage.turns == 2
    # the paused assistant turn was echoed back
    assert model.requests[1].messages[1]["role"] == "assistant"


async def test_context_window_exceeded():
    model = ScriptedModel([text_response("", stop_reason="model_context_window_exceeded")])
    result = await Agent(model=model).run("x")
    assert result.stop_reason == "model_context_window_exceeded"


async def test_model_error_is_traced_and_reraised():
    model = ScriptedModel([])
    agent = Agent(model=model)
    with pytest.raises(ScriptExhausted):
        await agent.run("x")
    assert agent.last_trace is not None
    assert agent.last_trace.of_type(ERROR)[0].data["error"].startswith("ScriptExhausted")
    assert agent.last_trace.of_type(RUN_FINISHED)[0].data["stop_reason"] == "error"


async def test_history_and_content_block_prompt(add_tool):
    model = ScriptedModel([text_response("ok")])
    history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "sure"}]
    prompt = [{"type": "text", "text": "now"}]
    result = await Agent(model=model, tools=[add_tool]).run(prompt, history=history)
    assert result.messages[:2] == history
    assert result.messages[2] == {"role": "user", "content": prompt}
    assert model.requests[0].messages[2]["content"] == prompt


async def test_context_pruning_clears_old_results(echo_tool):
    big = "x" * 1000
    model = ScriptedModel(
        [
            tool_use_response(("echo", {"text": big})),
            tool_use_response(("echo", {"text": big})),
            tool_use_response(("echo", {"text": big})),
            text_response("done"),
        ]
    )
    agent = Agent(
        model=model, tools=[echo_tool], context=ClearOldToolResults(keep_last=1, min_chars=100)
    )
    result = await agent.run("x")
    assert result.ok
    pruned = result.trace.of_type(CONTEXT_PRUNED)
    assert [e.data["cleared_blocks"] for e in pruned] == [1, 1]
    # the request for the final turn still holds the latest result intact
    last_request = model.requests[-1].messages
    results = [
        b
        for m in last_request
        if m["role"] == "user" and isinstance(m["content"], list)
        for b in m["content"]
    ]
    assert results[0]["content"].startswith("[tool result cleared")
    assert results[-1]["content"] == big


def test_run_sync_and_loop_guard():
    model = ScriptedModel([text_response("sync ok")])
    assert Agent(model=model).run_sync("x").text == "sync ok"

    async def inside_loop():
        Agent(model=ScriptedModel([])).run_sync("x")

    with pytest.raises(TetherError, match="running event loop"):
        asyncio.run(inside_loop())


def test_thinking_and_effort_options():
    agent = Agent(
        model=ScriptedModel([]), thinking=None, effort="low", cache_system_prompt=False, system="s"
    )
    request = agent._build_request([{"role": "user", "content": "x"}])
    kwargs = request.to_kwargs()
    assert "thinking" not in kwargs
    assert kwargs["output_config"] == {"effort": "low"}
    assert kwargs["system"] == "s"
    with pytest.raises(TetherError):
        Agent(model=ScriptedModel([]), thinking="weird")


async def test_trace_listener_receives_events(add_tool):
    seen = []
    model = ScriptedModel([text_response("hi")])
    await Agent(model=model, trace_listeners=[seen.append]).run("x", run_id="fixed")
    assert seen[0].type == "run.started" and seen[0].run_id == "fixed"
    assert seen[-1].type == "run.finished"
