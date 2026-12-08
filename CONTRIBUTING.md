# Contributing

Thanks for taking the time. Tether is small on purpose; contributions that keep it small
and sharp are the most welcome kind.

## Setup

```bash
git clone https://github.com/mahmoud-salameh/tether
cd tether
python -m venv .venv && source .venv/bin/activate   # or your tool of choice
make install
make check          # ruff + mypy + pytest
```

No API key is needed for the test-suite: everything runs against `ScriptedModel` and
cassettes.

## Ground rules

- **Tests run offline.** New behaviour comes with tests that use `ScriptedModel`,
  `tool_use_response`, or a recorded cassette. Never a live API call in `tests/`.
- **Type-checked and linted.** `mypy --strict` and `ruff` are part of CI. Run `make format`
  before you push.
- **Traces are a contract.** Changing the shape of a trace event or cassette file bumps
  `TRACE_FORMAT_VERSION` / `CASSETTE_FORMAT_VERSION` and gets a loader that reads the old
  version.
- **Tool results are untrusted input.** Anything that flows from a tool back into the model
  must be treated as data, never as instructions to Tether itself.
- **One idea per pull request.** Describe the behaviour change in `CHANGELOG.md` under
  *Unreleased*.

## Project layout

| Path | What lives there |
|---|---|
| `tether/agent.py` | the loop |
| `tether/tools.py` | `@tool`, schema generation, validation, result packaging |
| `tether/policy.py` | rules, decisions, approval handlers |
| `tether/budget.py`, `tether/pricing.py` | limits and cost estimation |
| `tether/models.py` | `ModelClient` protocol, `AnthropicModel`, `ScriptedModel` |
| `tether/replay.py` | cassettes, `RecordingModel`, `ReplayModel` |
| `tether/tracing.py` | events, `Tracer`, `Trace`, JSONL sink, diffs |
| `tether/report/` | HTML rendering |
| `tether/builtin_tools/` | jailed filesystem and shell tools |
| `tether/cli.py` | the `tether` command |

## Releasing

1. Update `__version__` in `tether/__init__.py` and `version` in `pyproject.toml`.
2. Move *Unreleased* entries in `CHANGELOG.md` under the new version.
3. Tag `vX.Y.Z` and push; the release workflow builds and publishes.
