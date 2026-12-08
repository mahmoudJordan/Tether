# Architecture

Tether is about 1,500 lines of typed Python split into modules that each own one concern.
This page explains the moving parts and the decisions behind them.

## The loop

```
┌──────────────────────────────────────────────────────────────────────┐
│ Agent.run(prompt)                                                    │
│                                                                      │
│   messages = history + [user prompt]                                 │
│   loop:                                                              │
│     budget.check_before_turn()          ─ max_turns / max_seconds    │
│     message = model.complete(request)   ─ streamed, traced           │
│     budget.record_model_call(usage)     ─ tokens / cost              │
│     append assistant content                                          │
│     stop_reason:                                                     │
│       pause_turn  → continue            (server tool paused)         │
│       refusal     → finish              (never run those tools)      │
│       max_tokens  → finish              (tool input may be truncated)│
│       no tool_use → finish                                            │
│     for each tool_use (in parallel):                                 │
│       policy.evaluate(name, args)       ─ allow / deny / ask         │
│       ask → approval handler                                          │
│       budget.record_tool_call()                                      │
│       tool.invoke(args)                 ─ validate → run → package   │
│     append tool_result blocks as one user message                     │
│     context.prune(messages)             (optional)                   │
└──────────────────────────────────────────────────────────────────────┘
```

Every step emits a `TraceEvent`. The loop lives in [`tether/agent.py`](../tether/agent.py)
and is about 200 lines.

### Why not the SDK's tool runner?

The `anthropic` SDK ships a tool runner that hides this loop. It is the right default for
code that just needs tools to work. Tether exists for the cases where something has to
happen *between* the model asking for a tool and the tool running: a policy decision, a
human approval, a budget stop, or a replayed response. The SDK's own documentation
recommends a manual loop for exactly those (human-in-the-loop, custom logging, conditional
execution). Owning the loop also means no beta dependency.

### Streaming and eager tool input

Requests are streamed (`client.messages.stream`) so long outputs never hit HTTP timeouts,
and text fragments reach `on_text` as they arrive. Tools are sent with
`eager_input_streaming: true` so large inputs (file contents, code) stream while generated.
The trade-off: the API no longer validates eager input, so Tether always validates
tool input client-side with pydantic, refuses to run tools from a `max_tokens`-truncated
turn, and re-issues a turn (bounded) when the SDK cannot parse the JSON at all.

### Thinking blocks and history

Assistant content is appended to the transcript exactly as returned (`model_dump` of every
block, `None` fields dropped), so `thinking` blocks and their signatures round-trip
unchanged. Tether never rewrites history unless you opt into
[`ClearOldToolResults`](../tether/context.py), which documents why that is off by default.

## Modules

| Module | Responsibility | Key types |
|---|---|---|
| `tools.py` | Function → schema, validation, execution, result packaging | `tool`, `Tool`, `ToolRegistry`, `ToolResult` |
| `policy.py` | Ordered rules, decisions, approval protocol | `Policy`, `Rule`, `Decision`, `ApprovalHandler` |
| `budget.py` | Limits and running totals | `Budget`, `BudgetTracker`, `UsageTotals` |
| `pricing.py` | Price table and cost estimation | `ModelPrice`, `estimate_cost` |
| `models.py` | The one network seam | `ModelClient`, `ModelRequest`, `AnthropicModel`, `ScriptedModel` |
| `replay.py` | Cassettes | `Cassette`, `RecordingModel`, `ReplayModel` |
| `tracing.py` | Events, sinks, summaries, diffs | `Tracer`, `Trace`, `JsonlSink`, `diff_traces` |
| `report/html.py` | Static HTML rendering | `render_html` |
| `builtin_tools/` | Jailed filesystem, shell with timeout | `filesystem_tools`, `shell_tools` |
| `cli.py` | `tether` command | |

Dependencies point inward: `agent` depends on everything else; nothing depends on `agent`.
`models`, `tools`, `policy`, `budget`, and `tracing` do not import each other.

## The `ModelClient` seam

```python
class ModelClient(Protocol):
    async def complete(self, request: ModelRequest, *, on_text=None) -> anthropic.types.Message: ...
```

`ModelRequest` is plain data (model, messages, tools, system, thinking, ...) with a
`fingerprint()` that hashes its canonical JSON. Because the agent never touches the SDK
directly:

- `ScriptedModel` makes unit tests deterministic and instant.
- `RecordingModel` wraps any client and writes a cassette.
- `ReplayModel` serves a cassette, matched by fingerprint or by sequence.
- A custom client (a proxy, a different vendor, a fault injector) is one method away.

The response type is the SDK's own `Message`, so there is no second schema to keep in step.

## Error philosophy

Two kinds of failure, handled differently:

- **The model or a tool did something wrong** (bad arguments, a tool raised, a path escaped
  the sandbox, a denied call): reported *to the model* as an `is_error` tool result so it
  can recover, and recorded in the trace. The run continues.
- **The harness cannot continue** (SDK error, scripted model exhausted, cassette miss): the
  trace is finalised with an `error` event and the original exception propagates. Tether
  never wraps SDK exceptions, so `anthropic.RateLimitError` stays catchable.

Budget stops are a third thing: not an error, a normal `RunResult` with
`stop_reason == "budget_exceeded"`.

## Trace format

A trace is a list of events, one JSON object per line:

```json
{"v": 1, "type": "tool.requested", "run_id": "3f9c…", "turn": 2, "seq": 7, "ts": 1765190400.1,
 "data": {"tool": "write_file", "tool_use_id": "toolu_01…", "arguments": {"path": "src/a.py", "content": "…"}}}
```

Event types: `run.started`, `model.call.started`, `model.call.finished`, `tool.requested`,
`policy.decided`, `approval.requested`, `approval.resolved`, `tool.finished`,
`budget.exceeded`, `context.pruned`, `error`, `run.finished`. Tool results and model text
in the trace are truncated to 4,000 characters (`result_chars` keeps the true length);
the cassette holds the complete data.

## Security posture

- Tool arguments are validated against the schema; extra fields are rejected.
- Filesystem tools resolve symlinks and refuse any path outside the root.
- The shell tool enforces a timeout and output cap, nothing else: gate it with a policy.
- Tool results are untrusted. The policy decides based on *what the model asks for*, so a
  prompt-injected model still cannot get a denied call executed.
- The default approval handler denies, so an unattended run can never silently execute a
  gated tool.
