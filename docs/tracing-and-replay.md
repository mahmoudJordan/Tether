# Tracing, reports, and record/replay

## Traces

Every run produces a `Trace`: an ordered list of `TraceEvent`s. Get it from the result
(`result.trace`) or stream it as it happens with listeners:

```python
from tether import Agent, JsonlSink

with JsonlSink("traces/run.jsonl") as sink:
    agent = Agent(..., trace_listeners=[sink, lambda e: metrics.count(e.type)])
    result = agent.run_sync("...")

summary = result.trace.summary()
summary.cost_usd, summary.tool_calls, summary.denied, summary.tools_used
result.trace.tool_sequence()      # [("read_file", {"path": "..."}), ("write_file", {...})]
result.trace.final_text()
```

Events (`type` field): `run.started`, `model.call.started`, `model.call.finished`,
`tool.requested`, `policy.decided`, `approval.requested`, `approval.resolved`,
`tool.finished`, `budget.exceeded`, `context.pruned`, `error`, `run.finished`. Each carries
`run_id`, `turn`, `seq`, `ts`, and a type-specific `data` object. Long text in `data` is
truncated at 4,000 characters; the true length is kept in `result_chars`.

### CLI

```bash
tether trace summary run.jsonl [--json]
tether trace html run.jsonl -o run.html [--title "Nightly triage"]
tether trace diff baseline.jsonl run.jsonl        # exit 1 if the tool sequences differ
```

The HTML report is one file with inline CSS, no scripts, light and dark mode. Each turn
shows the model call (stop reason, tokens, cache reads, cost, latency, text) and every tool
call with its arguments, policy decision, approval outcome, result, and latency. Attach it
to a pull request or a bug report.

### Diffing runs

`diff_traces(a, b)` compares the ordered `(tool, arguments)` sequences and reports the
common prefix plus what each side did differently. It is a behavioural diff: two runs that
read the same files and wrote the same patches are identical even if the model's prose
differed.

## Record and replay

A **cassette** stores every request/response pair of a run. Replaying it drives the agent
through exactly the same decisions with no network access.

```python
from tether import Agent, AnthropicModel, Cassette, RecordingModel, ReplayModel

# Record (needs credentials)
cassette = Cassette("tests/cassettes/weekly_report.json")
agent = Agent(model=RecordingModel(AnthropicModel(), cassette), tools=tools, policy=policy)
agent.run_sync("Write the weekly report from metrics.csv")

# Replay (no credentials, no cost)
agent = Agent(model=ReplayModel(Cassette.load("tests/cassettes/weekly_report.json")),
              tools=tools, policy=policy)
result = agent.run_sync("Write the weekly report from metrics.csv")
```

### Matching

- **`fingerprint`** (default): each request is hashed over its canonical JSON (model,
  system prompt, tools, full transcript, thinking/effort settings). Any divergence raises
  `CassetteMiss` with a message naming the turn. This is strict on purpose: the cassette
  pins the agent's behaviour, and a miss tells you that behaviour changed (a prompt edit, a
  new tool, a tool returning different data).
- **`sequence`**: interactions are returned in recorded order regardless of content. Use it
  when you expect prompt tweaks and only care that the loop still runs end to end.
- **`fallback=`**: a live client to call on a miss; the new interaction is appended to the
  cassette ("record new, replay old").

Tool functions still run during replay, so file-writing tools write files. Point them at a
temporary workspace in tests, as Tether's own CLI tests do.

### What is in a cassette

```json
{
  "version": 1,
  "created_at": 1765190400.0,
  "interactions": [
    {
      "fingerprint": "sha256…",
      "recorded_at": 1765190401.2,
      "request":  { "model": "...", "system": [...], "tools": [...], "messages": [...] },
      "response": { "id": "msg_…", "content": [...], "stop_reason": "tool_use", "usage": {...} }
    }
  ]
}
```

Requests never contain credentials, but they do contain your prompts and the tool results
the model saw. Review a cassette before committing it, the same way you would a fixture.

### Using cassettes as CI regression tests

See [`examples/ci_regression_test.py`](../examples/ci_regression_test.py). The pattern:

1. Record a cassette for each scenario you care about.
2. In tests, replay it and assert on `result.ok`, `result.trace.tool_sequence()`, files
   written, or cost.
3. When behaviour legitimately changes, re-record and review the diff of the cassette and
   of `tether trace diff` output in the pull request.
