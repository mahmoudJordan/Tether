from __future__ import annotations

import asyncio
import json
from pathlib import Path

from tether import (
    Agent,
    Cassette,
    Policy,
    RecordingModel,
    ScriptedModel,
    text_response,
    tool_use_response,
)
from tether.builtin_tools import filesystem_tools, shell_tools
from tether.cli import app
from tether.tracing import JsonlSink
from typer.testing import CliRunner

runner = CliRunner()

POLICY = """
default: ask
rules:
  - tool: read_file
    action: allow
  - tool: write_file
    match: { path: "src/**" }
    action: allow
  - tool: run_command
    action: deny
    reason: no shell
"""


def test_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0 and "tether" in result.output


def test_policy_check_and_test(tmp_path: Path):
    path = tmp_path / "p.yaml"
    path.write_text(POLICY)
    check = runner.invoke(app, ["policy", "check", str(path)])
    assert check.exit_code == 0, check.output
    assert "3 rule(s)" in check.output

    allowed = runner.invoke(app, ["policy", "test", str(path), "write_file", "-a", "path=src/a.py"])
    assert allowed.exit_code == 0 and "allow" in allowed.output
    denied = runner.invoke(app, ["policy", "test", str(path), "run_command", "-a", "command=ls"])
    assert denied.exit_code == 1 and "no shell" in denied.output
    asked = runner.invoke(app, ["policy", "test", str(path), "mystery"])
    assert asked.exit_code == 0 and "ask" in asked.output
    bad_arg = runner.invoke(app, ["policy", "test", str(path), "x", "-a", "novalue"])
    assert bad_arg.exit_code == 2


def test_policy_check_invalid(tmp_path: Path):
    path = tmp_path / "p.yaml"
    path.write_text("default: nope")
    result = runner.invoke(app, ["policy", "check", str(path)])
    assert result.exit_code == 1


async def _record_cassette(workspace: Path, cassette: Path, trace: Path) -> None:
    model = ScriptedModel(
        [
            tool_use_response(("read_file", {"path": "README.md"}), text="Reading."),
            tool_use_response(("write_file", {"path": "src/out.txt", "content": "x"})),
            tool_use_response(("run_command", {"command": "ls"})),
            text_response("All done."),
        ]
    )
    with JsonlSink(trace) as sink:
        agent = Agent(
            model=RecordingModel(model, Cassette(cassette)),
            tools=filesystem_tools(workspace) + shell_tools(workspace),
            policy=Policy.from_yaml(POLICY),
            trace_listeners=[sink],
        )
        await agent.run("Summarise the README and write a note.")


def test_run_replay_end_to_end(workspace: Path, tmp_path: Path):
    cassette = tmp_path / "c.json"
    baseline_trace = tmp_path / "baseline.jsonl"
    asyncio.run(_record_cassette(workspace, cassette, baseline_trace))
    (workspace / "src" / "out.txt").unlink()

    policy = tmp_path / "p.yaml"
    policy.write_text(POLICY)
    trace = tmp_path / "run.jsonl"
    html = tmp_path / "run.html"
    result = runner.invoke(
        app,
        [
            "run",
            "Summarise the README and write a note.",
            "--workspace",
            str(workspace),
            "--replay",
            str(cassette),
            "--tools",
            "fs,shell",
            "--policy",
            str(policy),
            "--trace",
            str(trace),
            "--html",
            str(html),
            "--verbose",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "All done." in result.output
    assert "policy: deny" in result.output
    assert (workspace / "src" / "out.txt").read_text() == "x"
    assert html.exists() and "run_command" in html.read_text(encoding="utf-8")

    summary = runner.invoke(app, ["trace", "summary", str(trace), "--json"])
    assert summary.exit_code == 0
    data = json.loads(summary.output)
    assert (
        data["tool_calls"] == 3 and data["denied"] == 1
    )  # replayed policy allowed via recording? no: see below
    table = runner.invoke(app, ["trace", "summary", str(trace)])
    assert table.exit_code == 0 and "tool_calls" in table.output

    rendered = runner.invoke(app, ["trace", "html", str(trace), "-o", str(tmp_path / "again.html")])
    assert rendered.exit_code == 0 and (tmp_path / "again.html").exists()

    same = runner.invoke(app, ["trace", "diff", str(baseline_trace), str(trace)])
    assert same.exit_code == 0 and "identical" in same.output


def test_run_replay_quiet_and_diff(workspace: Path, tmp_path: Path):
    cassette = tmp_path / "c.json"
    asyncio.run(_record_cassette(workspace, cassette, tmp_path / "a.jsonl"))
    policy = tmp_path / "p.yaml"
    policy.write_text(POLICY)
    other_trace = tmp_path / "b.jsonl"
    result = runner.invoke(
        app,
        [
            "run",
            "Summarise the README and write a note.",
            "--workspace",
            str(workspace),
            "--replay",
            str(cassette),
            "--tools",
            "fs,shell",
            "--policy",
            str(policy),
            "--trace",
            str(other_trace),
            "--quiet",
            "--max-tool-calls",
            "1",
        ],
    )
    # budget trips -> exit 3, but the run still produced a trace
    assert result.exit_code == 3, result.output
    diff = runner.invoke(app, ["trace", "diff", str(tmp_path / "a.jsonl"), str(other_trace)])
    assert diff.exit_code == 1 and "diverge" in diff.output


def test_run_argument_validation(tmp_path: Path):
    both = runner.invoke(app, ["run", "x", "--record", "a.json", "--replay", "b.json"])
    assert both.exit_code == 2
    unknown = runner.invoke(
        app, ["run", "x", "--tools", "laser", "--replay", str(tmp_path / "none.json")]
    )
    assert unknown.exit_code == 2
    bad_policy = tmp_path / "p.yaml"
    bad_policy.write_text("default: nope")
    result = runner.invoke(app, ["run", "x", "--policy", str(bad_policy)])
    assert result.exit_code == 2
    bad_mode = runner.invoke(
        app, ["run", "x", "--replay", str(tmp_path / "none.json"), "--replay-mode", "fuzzy"]
    )
    assert bad_mode.exit_code == 2


def test_trace_commands_with_missing_file(tmp_path: Path):
    result = runner.invoke(app, ["trace", "summary", str(tmp_path / "missing.jsonl")])
    assert result.exit_code == 2
