<h1 align="center">Tether</h1>

<p align="center">
  <strong>A production-grade harness for Claude agents.</strong><br>
  Typed tools · policy-gated tool calls · hard cost budgets · record/replay traces
</p>

<p align="center">
  <a href="https://github.com/mahmoud-salameh/tether/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/mahmoud-salameh/tether/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="mypy strict" src="https://img.shields.io/badge/mypy-strict-blue">
  <img alt="ruff" src="https://img.shields.io/badge/code%20style-ruff-261230">
  <img alt="License MIT" src="https://img.shields.io/badge/license-MIT-green">
</p>

---

Most agent demos are a `while stop_reason == "tool_use"` loop. Shipping one means answering
four questions the loop does not: **what may this agent do**, **how much may it spend**,
**what did it actually do**, and **how do I test it without burning tokens**. Tether is the
small, typed, well-tested layer that answers them:

| Question | Tether's answer |
|---|---|
| What may it do? | A **policy**: ordered allow / deny / ask rules that match tool names *and arguments* (`write_file` only under `src/**`, never `rm -rf`). `ask` routes to a human or any async approver. |
| How much may it spend? | A **budget**: max turns, tool calls, tokens, USD, wall-clock. The run stops gracefully; no tool executes once a limit trips. |
| What did it do? | A **trace**: every model call (tokens, cost, latency), tool call (arguments, result, decision), approval, and budget event as JSONL, plus a self-contained HTML report and a tool-sequence diff. |
| How do I test it? | **Record/replay cassettes**: record one real run, replay it in CI forever with no network, no key, no cost. |

Built on the official [`anthropic`](https://github.com/anthropics/anthropic-sdk-python) SDK with
streaming, adaptive thinking, eager tool-input streaming with client-side validation, cached
system prompts, and correct handling of `pause_turn`, `refusal`, and truncated tool input.

## Installation

```bash
pip install tether            # library + CLI
pip install "tether[dev]"     # plus test and lint tooling
```

Credentials: run `ant auth login`, or set `ANTHROPIC_API_KEY`. Nothing in the test-suite or
the replay path needs either.

## Sixty-second tour

```python
from tether import Agent, Budget, Policy, tool

@tool
def search_orders(customer_id: str, status: str = "open") -> list[dict]:
    """Find a customer's orders.

    Args:
        customer_id: The customer's account id.
        status: "open", "shipped", or "all".
    """
    return db.orders(customer_id, status)          # your code

@tool
def refund(order_id: str, amount_usd: float) -> str:
    """Issue a refund for an order."""
    return payments.refund(order_id, amount_usd)   # your code

agent = Agent(
    system="You are a support agent for Acme. Be concise.",
    tools=[search_orders, refund],
    policy=Policy.from_yaml("""
        default: deny
        rules:
          - tool: search_orders
            action: allow
          - tool: refund
            match: { amount_usd: "re:^([0-9]|[1-9][0-9])(\\\\.\\\\d+)?$" }   # under $100
            action: allow
          - tool: refund
            action: ask                                                 # a human decides
    """),
    budget=Budget(max_turns=12, max_cost_usd=0.50),
    approval=my_async_approver,          # e.g. post to Slack and await a click
)

result = agent.run_sync("Customer c_8812 says order o_551 arrived broken.")
print(result.text)
print(result.stop_reason, f"${result.usage.cost_usd:.4f}", result.usage.turns, "turns")
result.trace.save("traces/c_8812.jsonl")
```

The schema Claude sees is derived from the signature and docstring. Input is validated with
pydantic *before* your function runs, so a malformed call becomes an `is_error` tool result the
model can recover from, never a crash.

## Policies

```yaml
version: 1
default: ask                  # allow | deny | ask   (applies when no rule matches)
rules:
  - tool: read_file           # tool names are globs: "search_*", "*"
    action: allow
  - tool: write_file
    match: { path: "src/**" } # argument patterns: glob by default, "re:" for regex
    action: allow
  - tool: run_command
    match: { command: "re:^(rm|sudo|curl|wget)\\b" }
    action: deny
    reason: destructive or network command
  - tool: run_command
    match: { command: "git *" }
    action: allow
    max_calls: 20             # per run; the 21st is denied
```

First match wins. Check and dry-run a file from the terminal:

```bash
tether policy check policy.yaml
tether policy test policy.yaml run_command --arg "command=rm -rf /"    # -> deny, exit 1
```

See [docs/policies.md](docs/policies.md) for matching rules, approval handlers, and patterns.

## Budgets

```python
Budget(max_turns=30, max_tool_calls=100, max_cost_usd=2.00, max_seconds=600)
```

Cost is estimated from each response's `usage` block with Anthropic's published per-token
prices (cache reads and writes included); pass your own table for other models or contracts.
When a limit trips the run ends with `stop_reason == "budget_exceeded"`, the violation is on
`result.budget_violation`, and pending tool calls are answered with an error instead of executed.

## Traces and the HTML report

```python
from tether import JsonlSink

agent = Agent(..., trace_listeners=[JsonlSink("run.jsonl")])
```

```bash
tether trace summary run.jsonl           # turns, tokens, cost, denied calls, tools used
tether trace html run.jsonl -o run.html  # one file, no dependencies, dark-mode aware
tether trace diff baseline.jsonl run.jsonl   # where the tool-call sequences diverge (exit 1)
```

Every event is plain JSON with a version field, so traces are safe to keep, grep, and feed to
other tools. The report shows each turn's model call and every tool call with its arguments,
policy decision, result, and latency.

## Record and replay: agent runs as regression tests

```python
from tether import Agent, Cassette, RecordingModel, ReplayModel, AnthropicModel

# once, with credentials
cassette = Cassette("tests/cassettes/triage.json")
agent = Agent(model=RecordingModel(AnthropicModel(), cassette), tools=tools, policy=policy)
agent.run_sync("Triage the open bugs in BUGS.md")

# forever after, in CI, offline
def test_triage_run():
    agent = Agent(model=ReplayModel(Cassette.load("tests/cassettes/triage.json")),
                  tools=tools, policy=policy)
    result = agent.run_sync("Triage the open bugs in BUGS.md")
    assert result.ok
    assert result.trace.tool_sequence()[0][0] == "read_file"
```

Replay matches each request by a hash of the full request (model, system prompt, tools,
transcript so far). If a prompt, tool schema, or earlier tool result changes, replay fails
with a message saying so. That is the point: a cassette is a pinned specification of the
agent's behaviour. Use `mode="sequence"` for lenient matching or `fallback=AnthropicModel()`
to record new interactions while replaying old ones.

The same works from the CLI with `--record cassette.json` and `--replay cassette.json`.

## The CLI

```bash
tether run "Summarise this repo's architecture in ARCHITECTURE.md" \
    --workspace . --tools fs,shell --policy policy.yaml \
    --max-cost 1.00 --trace run.jsonl --html run.html
```

`ask` decisions prompt in the terminal; `--yes` auto-approves (for sandboxes), `--read-only`
drops the write tools, `--quiet` prints only the answer. Non-zero exit codes distinguish a
budget stop or refusal (3) from usage errors (2) and runtime errors (1), so it slots into
scripts.

## Testing your own agents

`ScriptedModel` plays the model so unit tests are fast and deterministic:

```python
from tether import Agent, ScriptedModel, text_response, tool_use_response

async def test_agent_reads_before_writing():
    model = ScriptedModel([
        tool_use_response(("read_file", {"path": "notes.md"})),
        tool_use_response(("write_file", {"path": "notes.md", "content": "..."})),
        text_response("Done."),
    ])
    result = await Agent(model=model, tools=fs_tools, policy=policy).run("Tidy my notes")
    assert [name for name, _ in result.trace.tool_sequence()] == ["read_file", "write_file"]
```

Tether's own suite (110+ tests, ~95% coverage) runs this way: no network, no key.

## Architecture

```mermaid
flowchart LR
    U[prompt] --> A[Agent loop]
    A -->|ModelRequest| M{{ModelClient}}
    M --> AM[AnthropicModel<br/>streaming SDK]
    M --> RM[ReplayModel<br/>cassette]
    M --> SM[ScriptedModel<br/>tests]
    A -->|tool_use| P[Policy<br/>allow / deny / ask]
    P -->|ask| H[Approval handler]
    P -->|allow| T[Tool<br/>validate → run → package]
    A --> B[Budget tracker]
    A --> TR[Tracer] --> J[JSONL] & R[HTML report]
```

The agent only ever talks to a `ModelClient` with one method, which is what makes recording,
replay, and scripted tests trivial. The loop is explicit rather than delegated to the SDK's tool
runner because policy gates, approval, budget stops, and replay all have to sit between "the
model asked for a tool" and "the tool ran". More in [docs/architecture.md](docs/architecture.md).

## Documentation

- [Architecture and design decisions](docs/architecture.md)
- [Writing tools](docs/tools.md)
- [Policies and approvals](docs/policies.md)
- [Tracing, reports, and record/replay](docs/tracing-and-replay.md)
- [Examples](examples/): an offline demo that needs no API key, a file assistant, and a CI
  regression test built from a cassette.

## Status and roadmap

Tether is `0.x`: the API is small and may still move in minor versions (the changelog says
when). Planned next: a `pytest` plugin that turns cassettes into parametrised tests, an
OpenTelemetry trace exporter, server-side context editing passthrough, and an MCP tool adapter.
Contributions welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
