"""Turn one recorded agent run into a regression test.

Record once (needs credentials):

    TETHER_RECORD=1 pytest examples/ci_regression_test.py

Then commit ``examples/cassettes/triage.json`` and run the test in CI with no key:

    pytest examples/ci_regression_test.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from tether import Agent, AnthropicModel, Budget, Cassette, Policy, RecordingModel, ReplayModel
from tether.builtin_tools import filesystem_tools

HERE = Path(__file__).resolve().parent
CASSETTE = HERE / "cassettes" / "triage.json"
TASK = "Read BUGS.md and write a prioritised plan to PLAN.md."


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "BUGS.md").write_text(
        "- Login page 500s when the email has a plus sign\n"
        "- Export button is misaligned on Safari\n"
        "- Nightly job silently skips rows with empty names\n",
        encoding="utf-8",
    )
    return tmp_path


def make_agent(workspace: Path) -> Agent:
    if os.environ.get("TETHER_RECORD"):
        model = RecordingModel(AnthropicModel(), Cassette(CASSETTE))
    else:
        if not CASSETTE.exists():
            pytest.skip("no cassette recorded yet; run with TETHER_RECORD=1 once")
        model = ReplayModel(Cassette.load(CASSETTE))
    return Agent(
        model=model,
        system="You are a pragmatic engineering lead.",
        tools=filesystem_tools(workspace),
        policy=Policy.from_yaml(
            "default: deny\nrules:\n  - {tool: read_file, action: allow}\n"
            "  - {tool: list_directory, action: allow}\n"
            "  - {tool: write_file, match: {path: 'PLAN.md'}, action: allow}\n"
        ),
        budget=Budget(max_turns=8, max_cost_usd=0.50),
    )


def test_triage_reads_then_writes_plan(workspace: Path) -> None:
    result = make_agent(workspace).run_sync(TASK)
    assert result.ok, result.stop_reason
    tools = [name for name, _ in result.trace.tool_sequence()]
    assert tools[0] == "read_file"
    assert "write_file" in tools
    plan = (workspace / "PLAN.md").read_text(encoding="utf-8")
    assert "500" in plan or "login" in plan.lower()
    assert result.trace.summary().denied == 0
