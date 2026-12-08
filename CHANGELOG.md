# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-08

### Added
- `@tool` decorator: JSON schema from type hints and Google-style docstrings, pydantic
  validation of model input, sync and async functions, result truncation, `ToolError`.
- `Agent` loop with streaming, parallel tool execution, `pause_turn`/`refusal`/
  `max_tokens` handling, adaptive thinking and effort options, cached system prompt.
- `Policy`: ordered allow/deny/ask rules matching tool names and arguments (glob or
  regex), per-run `max_calls`, YAML loader, pluggable approval handlers.
- `Budget`: turns, tool calls, tokens, USD cost, wall-clock; graceful stop with
  `stop_reason == "budget_exceeded"`.
- Pricing table and cost estimation from `usage`, including cache reads and writes.
- Tracing: JSONL event stream, `Trace` summaries, tool-sequence diffs.
- Record/replay cassettes (`RecordingModel`, `ReplayModel`) for deterministic,
  network-free agent tests.
- Self-contained HTML trace report.
- Built-in tools: workspace-jailed filesystem (`read_file`, `list_directory`,
  `search_files`, `write_file`, `edit_file`) and `run_command` with timeout.
- `tether` CLI: `run`, `trace summary|html|diff`, `policy check|test`.
- Optional client-side context pruning (`ClearOldToolResults`).
