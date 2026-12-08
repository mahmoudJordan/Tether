"""The agent loop.

:class:`Agent` wires the pieces together: it sends the conversation to a
:class:`~tether.models.ModelClient`, executes the tool calls Claude asks for (in
parallel) after running each through the :class:`~tether.policy.Policy`, enforces the
:class:`~tether.budget.Budget`, and records everything in a :class:`~tether.tracing.Trace`.

The loop is deliberately explicit rather than hidden behind the SDK's tool runner,
because policy gates, human approval, budget stops, and replay all need to sit between
"the model asked for a tool" and "the tool ran".
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from anthropic.types import Message, ToolUseBlock

from tether.budget import Budget, BudgetTracker, UsageTotals
from tether.context import ContextStrategy
from tether.errors import BudgetExceeded, TetherError
from tether.models import (
    DEFAULT_MODEL,
    Effort,
    ModelClient,
    ModelRequest,
    TextCallback,
    resolve_model,
)
from tether.policy import (
    Action,
    ApprovalHandler,
    ApprovalRequest,
    Policy,
    PolicyState,
    deny_all,
)
from tether.pricing import estimate_cost
from tether.tools import Tool, ToolRegistry, ToolResult, truncate
from tether.tracing import (
    APPROVAL_REQUESTED,
    APPROVAL_RESOLVED,
    BUDGET_EXCEEDED,
    CONTEXT_PRUNED,
    ERROR,
    MODEL_CALL_FINISHED,
    MODEL_CALL_STARTED,
    POLICY_DECIDED,
    RUN_FINISHED,
    RUN_STARTED,
    TOOL_FINISHED,
    TOOL_REQUESTED,
    Listener,
    Trace,
    Tracer,
)

StopReason = Literal[
    "end_turn",
    "max_tokens",
    "refusal",
    "budget_exceeded",
    "model_context_window_exceeded",
    "stop_sequence",
    "error",
]

_DEFAULT_THINKING: dict[str, Any] = {"type": "adaptive"}
_USE_DEFAULT = "default"
TRACE_RESULT_CHARS = 4_000


@dataclass(slots=True)
class RunResult:
    """What a finished run produced."""

    text: str
    stop_reason: StopReason
    messages: list[dict[str, Any]]
    usage: UsageTotals
    trace: Trace
    budget_violation: BudgetExceeded | None = None
    stop_details: dict[str, Any] | None = None
    note: str | None = None

    @property
    def ok(self) -> bool:
        """True when the model finished its turn naturally."""
        return self.stop_reason == "end_turn"


@dataclass(slots=True)
class _RunState:
    turn: int = 0
    violation: BudgetExceeded | None = None
    policy_state: PolicyState = field(default_factory=PolicyState)


class Agent:
    """A Claude agent with typed tools, a tool policy, a budget, and a trace.

    Args:
        model: A model id (``"claude-opus-5-5"``) to call the Claude API, or any
            :class:`~tether.models.ModelClient` (scripted, replay, your own).
        model_id: The model name sent in requests and used for pricing when ``model`` is
            a client object. Ignored when ``model`` is a string.
        system: System prompt. Cached with ``cache_control`` by default.
        tools: Tools the model may call.
        policy: Decides allow / deny / ask for each tool call. Default: allow everything
            (pass an explicit policy for anything that touches the outside world).
        budget: Hard limits for one run. Default: 50 turns, nothing else.
        approval: Async callback consulted for ``ask`` decisions. Default denies, so an
            unattended run can never silently execute a gated tool.
        context: Optional client-side context pruning strategy (off by default).
        max_tokens: Output ceiling per model call.
        thinking: ``thinking`` request parameter. Defaults to adaptive thinking; pass
            ``None`` to omit it.
        effort: Optional ``output_config.effort`` level.
        cache_system_prompt: Add a cache breakpoint after the system prompt.
        trace_listeners: Callables that receive every :class:`~tether.tracing.TraceEvent`.
        name: Label recorded at the start of every trace.
    """

    def __init__(
        self,
        *,
        model: str | ModelClient = DEFAULT_MODEL,
        model_id: str | None = None,
        system: str = "",
        tools: Iterable[Tool] = (),
        policy: Policy | None = None,
        budget: Budget | None = None,
        approval: ApprovalHandler | None = None,
        context: ContextStrategy | None = None,
        max_tokens: int = 16_000,
        thinking: dict[str, Any] | str | None = _USE_DEFAULT,
        effort: Effort | None = None,
        cache_system_prompt: bool = True,
        trace_listeners: Iterable[Listener] = (),
        name: str = "agent",
    ) -> None:
        self.client: ModelClient = resolve_model(model)
        self.model_id = model if isinstance(model, str) else (model_id or DEFAULT_MODEL)
        self.system = system
        self.tools = ToolRegistry(tools)
        self.policy = policy or Policy.allow_all()
        self.budget = budget or Budget()
        self.approval: ApprovalHandler = approval or deny_all
        self.context = context
        self.max_tokens = max_tokens
        if isinstance(thinking, str):
            if thinking != _USE_DEFAULT:
                raise TetherError("thinking must be a dict, None, or omitted")
            self.thinking: dict[str, Any] | None = dict(_DEFAULT_THINKING)
        else:
            self.thinking = thinking
        self.effort = effort
        self.cache_system_prompt = cache_system_prompt
        self.name = name
        self._listeners = list(trace_listeners)
        self.last_trace: Trace | None = None

    # ------------------------------------------------------------------ public API

    def run_sync(
        self,
        prompt: str | Sequence[dict[str, Any]],
        *,
        history: Sequence[dict[str, Any]] | None = None,
        on_text: TextCallback | None = None,
        run_id: str | None = None,
    ) -> RunResult:
        """Blocking wrapper around :meth:`run` for scripts and notebooks without a loop."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.run(prompt, history=history, on_text=on_text, run_id=run_id))
        raise TetherError("run_sync() called inside a running event loop; use `await agent.run()`")

    async def run(
        self,
        prompt: str | Sequence[dict[str, Any]],
        *,
        history: Sequence[dict[str, Any]] | None = None,
        on_text: TextCallback | None = None,
        run_id: str | None = None,
    ) -> RunResult:
        """Run the agent loop until the model stops, a budget trips, or an error occurs.

        Args:
            prompt: The user message: a string or a list of content blocks.
            history: Prior messages to prepend (for multi-turn sessions).
            on_text: Called with each streamed text fragment as it arrives.
            run_id: Identifier recorded in the trace; generated when omitted.

        Returns:
            A :class:`RunResult`. Tool failures, denials, and budget stops are reported in
            the result, not raised. API errors from the SDK propagate after the trace is
            finalised.
        """
        tracer = Tracer(run_id, self._listeners)
        tracker = BudgetTracker(self.budget)
        state = _RunState()
        messages: list[dict[str, Any]] = [dict(m) for m in history or ()]
        messages.append(
            {"role": "user", "content": prompt if isinstance(prompt, str) else list(prompt)}
        )
        tracer.emit(
            RUN_STARTED,
            0,
            agent=self.name,
            model=self.model_id,
            tools=self.tools.names,
            policy=self.policy.to_dict(),
            budget={
                f.name: getattr(self.budget, f.name)
                for f in dataclasses.fields(self.budget)
                if f.name != "prices" and getattr(self.budget, f.name) is not None
            },
            prompt=prompt if isinstance(prompt, str) else "[content blocks]",
        )
        try:
            result = await self._loop(messages, tracer, tracker, state, on_text)
        except Exception as exc:
            tracer.emit(ERROR, state.turn, error=f"{type(exc).__name__}: {exc}")
            tracer.emit(
                RUN_FINISHED,
                state.turn,
                stop_reason="error",
                final_text=None,
                usage=tracker.snapshot().to_dict(),
            )
            self.last_trace = tracer.trace
            raise
        self.last_trace = result.trace
        return result

    # ------------------------------------------------------------------ the loop

    async def _loop(
        self,
        messages: list[dict[str, Any]],
        tracer: Tracer,
        tracker: BudgetTracker,
        state: _RunState,
        on_text: TextCallback | None,
    ) -> RunResult:
        last_message: Message | None = None
        while True:
            try:
                tracker.check_before_turn()
            except BudgetExceeded as exc:
                return self._finish_budget(exc, messages, tracer, tracker, state, last_message)

            state.turn += 1
            turn = state.turn
            request = self._build_request(messages)
            tracer.emit(
                MODEL_CALL_STARTED,
                turn,
                model=request.model,
                message_count=len(messages),
                fingerprint=request.fingerprint(),
            )
            started = time.perf_counter()
            message = await self.client.complete(request, on_text=on_text)
            latency_ms = (time.perf_counter() - started) * 1000
            last_message = message

            cost = estimate_cost(self.model_id, message.usage, self.budget.prices)
            violation: BudgetExceeded | None = None
            try:
                tracker.record_model_call(self.model_id, message.usage)
            except BudgetExceeded as exc:
                violation = exc

            tool_uses = [b for b in message.content if isinstance(b, ToolUseBlock)]
            tracer.emit(
                MODEL_CALL_FINISHED,
                turn,
                model=message.model,
                stop_reason=message.stop_reason,
                latency_ms=round(latency_ms, 1),
                usage=message.usage.model_dump(mode="json", exclude_none=True),
                cost_usd=round(cost, 6),
                text=truncate(_text_of(message), TRACE_RESULT_CHARS),
                tool_uses=[{"id": b.id, "name": b.name} for b in tool_uses],
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": [
                        b.model_dump(mode="json", exclude_none=True) for b in message.content
                    ],
                }
            )

            if violation is not None:
                return self._finish_budget(violation, messages, tracer, tracker, state, message)

            stop = message.stop_reason
            if stop == "pause_turn":
                continue
            if stop == "refusal":
                details = (
                    message.stop_details.model_dump(mode="json") if message.stop_details else None
                )
                return self._finish(
                    "refusal", messages, tracer, tracker, state, message, stop_details=details
                )
            if stop == "model_context_window_exceeded":
                return self._finish(
                    "model_context_window_exceeded", messages, tracer, tracker, state, message
                )
            if not tool_uses:
                reason: StopReason = "stop_sequence" if stop == "stop_sequence" else "end_turn"
                if stop == "max_tokens":
                    reason = "max_tokens"
                return self._finish(reason, messages, tracer, tracker, state, message)
            if stop == "max_tokens":
                # Eager-streamed tool input can be cut mid-way and still parse as a valid
                # partial object. Never execute it.
                return self._finish(
                    "max_tokens",
                    messages,
                    tracer,
                    tracker,
                    state,
                    message,
                    note="tool input truncated by max_tokens; tools were not executed",
                )

            results = await asyncio.gather(
                *(self._handle_tool_use(block, turn, tracer, tracker, state) for block in tool_uses)
            )
            messages.append({"role": "user", "content": list(results)})

            if state.violation is not None:
                return self._finish_budget(
                    state.violation, messages, tracer, tracker, state, message
                )

            if self.context is not None:
                messages, cleared = self.context.prune(messages)
                if cleared:
                    tracer.emit(CONTEXT_PRUNED, turn, cleared_blocks=cleared)

    def _build_request(self, messages: list[dict[str, Any]]) -> ModelRequest:
        output_config = {"effort": self.effort} if self.effort else None
        return ModelRequest(
            model=self.model_id,
            messages=messages,
            max_tokens=self.max_tokens,
            system=self.system or None,
            tools=[dict(p) for p in self.tools.to_params(streaming=True)],
            thinking=self.thinking,
            output_config=output_config,
            cache_system_prompt=self.cache_system_prompt,
        )

    # ------------------------------------------------------------------ tools

    async def _handle_tool_use(
        self,
        block: ToolUseBlock,
        turn: int,
        tracer: Tracer,
        tracker: BudgetTracker,
        state: _RunState,
    ) -> dict[str, Any]:
        arguments: dict[str, Any] = dict(block.input) if isinstance(block.input, dict) else {}
        tracer.emit(
            TOOL_REQUESTED, turn, tool=block.name, tool_use_id=block.id, arguments=arguments
        )

        tool = self.tools.get(block.name)
        if tool is None:
            result = ToolResult(
                f"Unknown tool {block.name!r}. "
                f"Available tools: {', '.join(self.tools.names) or 'none'}",
                is_error=True,
            )
            return self._finish_tool(block, result, turn, tracer, latency_ms=0.0)

        decision = self.policy.evaluate(block.name, arguments, state.policy_state)
        tracer.emit(
            POLICY_DECIDED, turn, tool=block.name, tool_use_id=block.id, **decision.to_dict()
        )

        if decision.action is Action.DENY:
            reason = decision.reason or "no reason given"
            result = ToolResult(f"Tool call denied by policy: {reason}", is_error=True)
            return self._finish_tool(block, result, turn, tracer, latency_ms=0.0)

        if decision.action is Action.ASK:
            request = ApprovalRequest(
                tool=block.name,
                arguments=arguments,
                reason=decision.reason,
                rule=decision.rule,
                run_id=tracer.run_id,
                turn=turn,
            )
            tracer.emit(APPROVAL_REQUESTED, turn, tool=block.name, tool_use_id=block.id)
            approved = await self.approval(request)
            tracer.emit(
                APPROVAL_RESOLVED, turn, tool=block.name, tool_use_id=block.id, approved=approved
            )
            if not approved:
                result = ToolResult("Tool call declined by the operator.", is_error=True)
                return self._finish_tool(block, result, turn, tracer, latency_ms=0.0)

        if state.violation is not None:
            result = ToolResult("Not executed: run budget exhausted.", is_error=True)
            return self._finish_tool(block, result, turn, tracer, latency_ms=0.0)
        try:
            tracker.record_tool_call()
        except BudgetExceeded as exc:
            state.violation = exc
            result = ToolResult(f"Not executed: {exc}", is_error=True)
            return self._finish_tool(block, result, turn, tracer, latency_ms=0.0)

        started = time.perf_counter()
        result = await tool.invoke(arguments)
        latency_ms = (time.perf_counter() - started) * 1000
        return self._finish_tool(block, result, turn, tracer, latency_ms=latency_ms)

    def _finish_tool(
        self,
        block: ToolUseBlock,
        result: ToolResult,
        turn: int,
        tracer: Tracer,
        *,
        latency_ms: float,
    ) -> dict[str, Any]:
        tracer.emit(
            TOOL_FINISHED,
            turn,
            tool=block.name,
            tool_use_id=block.id,
            is_error=result.is_error,
            latency_ms=round(latency_ms, 1),
            result=truncate(result.content, TRACE_RESULT_CHARS),
            result_chars=len(result.content),
        )
        return result.to_block(block.id)

    # ------------------------------------------------------------------ finishing

    def _finish(
        self,
        stop_reason: StopReason,
        messages: list[dict[str, Any]],
        tracer: Tracer,
        tracker: BudgetTracker,
        state: _RunState,
        last_message: Message | None,
        *,
        stop_details: dict[str, Any] | None = None,
        note: str | None = None,
        violation: BudgetExceeded | None = None,
    ) -> RunResult:
        text = _text_of(last_message) if last_message is not None else ""
        usage = tracker.snapshot()
        tracer.emit(
            RUN_FINISHED,
            state.turn,
            stop_reason=stop_reason,
            final_text=text,
            usage=usage.to_dict(),
            note=note,
            stop_details=stop_details,
        )
        return RunResult(
            text=text,
            stop_reason=stop_reason,
            messages=messages,
            usage=usage,
            trace=tracer.trace,
            budget_violation=violation,
            stop_details=stop_details,
            note=note,
        )

    def _finish_budget(
        self,
        violation: BudgetExceeded,
        messages: list[dict[str, Any]],
        tracer: Tracer,
        tracker: BudgetTracker,
        state: _RunState,
        last_message: Message | None,
    ) -> RunResult:
        tracer.emit(
            BUDGET_EXCEEDED,
            state.turn,
            kind=violation.kind,
            limit=violation.limit,
            actual=violation.actual,
        )
        return self._finish(
            "budget_exceeded",
            messages,
            tracer,
            tracker,
            state,
            last_message,
            note=str(violation),
            violation=violation,
        )


def _text_of(message: Message) -> str:
    return "\n".join(block.text for block in message.content if block.type == "text").strip()
