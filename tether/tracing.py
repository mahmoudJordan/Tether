"""Structured traces of agent runs.

Every run emits a flat, append-only stream of :class:`TraceEvent` records: model calls
with token usage and cost, tool calls with their arguments and results, policy
decisions, approvals, budget state, and the final outcome. Events are plain JSON so a
trace survives any version of this library and can be loaded by other tooling.

Write traces to a JSONL file with :class:`JsonlSink`, keep them in memory with
:class:`Trace`, or push them anywhere by registering a listener on :class:`Tracer`.
"""

from __future__ import annotations

import json
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

TRACE_FORMAT_VERSION = 1

# Event type names, kept as constants so typos fail loudly.
RUN_STARTED = "run.started"
RUN_FINISHED = "run.finished"
MODEL_CALL_STARTED = "model.call.started"
MODEL_CALL_FINISHED = "model.call.finished"
MODEL_TEXT = "model.text"
TOOL_REQUESTED = "tool.requested"
POLICY_DECIDED = "policy.decided"
APPROVAL_REQUESTED = "approval.requested"
APPROVAL_RESOLVED = "approval.resolved"
TOOL_FINISHED = "tool.finished"
BUDGET_EXCEEDED = "budget.exceeded"
CONTEXT_PRUNED = "context.pruned"
ERROR = "error"


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """One record in a trace. ``data`` is JSON-serialisable and type-specific."""

    type: str
    run_id: str
    turn: int
    seq: int
    ts: float
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "v": TRACE_FORMAT_VERSION,
            "type": self.type,
            "run_id": self.run_id,
            "turn": self.turn,
            "seq": self.seq,
            "ts": self.ts,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TraceEvent:
        return cls(
            type=str(raw["type"]),
            run_id=str(raw["run_id"]),
            turn=int(raw.get("turn", 0)),
            seq=int(raw.get("seq", 0)),
            ts=float(raw.get("ts", 0.0)),
            data=dict(raw.get("data", {})),
        )


Listener = Callable[[TraceEvent], None]


class Tracer:
    """Collects events for one run and fans them out to listeners.

    A single :class:`Tracer` is bound to one run. :class:`~tether.agent.Agent` creates
    one per :meth:`~tether.agent.Agent.run` unless you pass a factory.
    """

    def __init__(self, run_id: str | None = None, listeners: Iterable[Listener] = ()) -> None:
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.events: list[TraceEvent] = []
        self._listeners: list[Listener] = list(listeners)
        self._seq = 0

    def add_listener(self, listener: Listener) -> None:
        self._listeners.append(listener)

    def emit(self, type_: str, turn: int, **data: Any) -> TraceEvent:
        self._seq += 1
        event = TraceEvent(
            type=type_, run_id=self.run_id, turn=turn, seq=self._seq, ts=time.time(), data=data
        )
        self.events.append(event)
        for listener in self._listeners:
            listener(event)
        return event

    @property
    def trace(self) -> Trace:
        return Trace(list(self.events))


class JsonlSink:
    """A listener that appends each event as one JSON line to a file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: IO[str] = self.path.open("a", encoding="utf-8")

    def __call__(self, event: TraceEvent) -> None:
        self._fh.write(json.dumps(event.to_dict(), ensure_ascii=False, default=str))
        self._fh.write("\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> JsonlSink:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@dataclass(slots=True)
class TraceSummary:
    """Headline numbers for a trace, used by the CLI and the HTML report."""

    run_id: str
    turns: int
    model_calls: int
    tool_calls: int
    tool_errors: int
    denied: int
    approvals_requested: int
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int
    cost_usd: float
    duration_seconds: float
    stop_reason: str | None
    tools_used: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "turns": self.turns,
            "model_calls": self.model_calls,
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "denied": self.denied,
            "approvals_requested": self.approvals_requested,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "duration_seconds": round(self.duration_seconds, 3),
            "stop_reason": self.stop_reason,
            "tools_used": dict(self.tools_used),
        }


class Trace:
    """An immutable-ish view over a list of events with query helpers."""

    def __init__(self, events: Iterable[TraceEvent]) -> None:
        self.events: list[TraceEvent] = sorted(events, key=lambda e: e.seq)

    def __iter__(self) -> Iterator[TraceEvent]:
        return iter(self.events)

    def __len__(self) -> int:
        return len(self.events)

    @property
    def run_id(self) -> str:
        return self.events[0].run_id if self.events else ""

    def of_type(self, *types: str) -> list[TraceEvent]:
        wanted = set(types)
        return [e for e in self.events if e.type in wanted]

    def tool_calls(self) -> list[TraceEvent]:
        return self.of_type(TOOL_REQUESTED)

    def model_calls(self) -> list[TraceEvent]:
        return self.of_type(MODEL_CALL_FINISHED)

    def final_text(self) -> str | None:
        finished = self.of_type(RUN_FINISHED)
        if not finished:
            return None
        value = finished[-1].data.get("final_text")
        return str(value) if value is not None else None

    def summary(self) -> TraceSummary:
        model_calls = self.model_calls()
        tools = self.tool_calls()
        finished = self.of_type(TOOL_FINISHED)
        decisions = self.of_type(POLICY_DECIDED)
        usage_keys = (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        )
        usage = dict.fromkeys(usage_keys, 0)
        cost = 0.0
        for event in model_calls:
            for key in usage_keys:
                usage[key] += int((event.data.get("usage") or {}).get(key) or 0)
            cost += float(event.data.get("cost_usd") or 0.0)
        run_finished = self.of_type(RUN_FINISHED)
        stop_reason = str(run_finished[-1].data.get("stop_reason")) if run_finished else None
        duration = (self.events[-1].ts - self.events[0].ts) if self.events else 0.0
        return TraceSummary(
            run_id=self.run_id,
            turns=max((e.turn for e in self.events), default=0),
            model_calls=len(model_calls),
            tool_calls=len(tools),
            tool_errors=sum(1 for e in finished if e.data.get("is_error")),
            denied=sum(1 for e in decisions if e.data.get("action") == "deny"),
            approvals_requested=len(self.of_type(APPROVAL_REQUESTED)),
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            cache_read_input_tokens=usage["cache_read_input_tokens"],
            cache_creation_input_tokens=usage["cache_creation_input_tokens"],
            cost_usd=cost,
            duration_seconds=duration,
            stop_reason=stop_reason,
            tools_used=dict(Counter(str(e.data.get("tool")) for e in tools)),
        )

    def tool_sequence(self) -> list[tuple[str, dict[str, Any]]]:
        """The ordered (tool, arguments) pairs the model requested; the basis for diffs."""
        return [
            (str(e.data.get("tool")), dict(e.data.get("arguments") or {}))
            for e in self.tool_calls()
        ]

    @classmethod
    def load(cls, path: str | Path) -> Trace:
        """Load a JSONL trace file. Blank lines are skipped; bad lines raise ``ValueError``."""
        events: list[TraceEvent] = []
        with Path(path).open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    events.append(TraceEvent.from_dict(json.loads(line)))
                except (json.JSONDecodeError, KeyError) as exc:
                    raise ValueError(f"{path}:{lineno}: malformed trace line: {exc}") from exc
        return cls(events)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            for event in self.events:
                fh.write(json.dumps(event.to_dict(), ensure_ascii=False, default=str) + "\n")


@dataclass(frozen=True, slots=True)
class TraceDiff:
    """Where two runs' tool-call sequences diverge."""

    common_prefix: int
    left_only: list[tuple[str, dict[str, Any]]]
    right_only: list[tuple[str, dict[str, Any]]]

    @property
    def identical(self) -> bool:
        return not self.left_only and not self.right_only


def diff_traces(left: Trace, right: Trace) -> TraceDiff:
    """Compare the tool-call sequences of two traces (name + arguments, in order)."""
    a = left.tool_sequence()
    b = right.tool_sequence()
    prefix = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        prefix += 1
    return TraceDiff(common_prefix=prefix, left_only=a[prefix:], right_only=b[prefix:])
