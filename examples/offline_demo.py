"""A complete Tether run with no API key.

A ``ScriptedModel`` plays Claude so you can see every feature end to end: tool calls, a policy
denial, a human approval, budget accounting, a JSONL trace, and the HTML report.
Run: ``python examples/offline_demo.py``
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from tether import (
    Agent,
    ApprovalRequest,
    Budget,
    JsonlSink,
    Policy,
    ScriptedModel,
    text_response,
    tool_use_response,
)
from tether.builtin_tools import filesystem_tools, shell_tools
from tether.report import render_html

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"


async def approve_small_writes(request: ApprovalRequest) -> bool:
    """Stand-in for a human: approve writes under 200 characters, decline the rest."""
    decision = len(str(request.arguments.get("content", ""))) < 200
    print(
        f"  [approval] {request.tool} {dict(request.arguments)!s:.60} -> {'yes' if decision else 'no'}"
    )
    return decision


async def main() -> None:
    workspace = Path(tempfile.mkdtemp(prefix="tether-demo-"))
    (workspace / "src").mkdir()
    (workspace / "README.md").write_text(
        "# Widget\n\nA tiny library for widgets.\n", encoding="utf-8"
    )
    (workspace / "src" / "widget.py").write_text(
        "def make():\n    return 'widget'\n", encoding="utf-8"
    )

    # What "Claude" will do, turn by turn.
    model = ScriptedModel(
        [
            tool_use_response(
                ("list_directory", {"path": ".", "recursive": True}),
                text="Let me look around first.",
            ),
            tool_use_response(
                ("read_file", {"path": "README.md"}),
                ("read_file", {"path": "src/widget.py"}),
            ),
            tool_use_response(("run_command", {"command": "rm -rf src"})),  # denied by policy
            tool_use_response(
                (
                    "write_file",
                    {
                        "path": "notes/overview.md",
                        "content": "# Overview\n\nWidgets are made by make().",
                    },
                ),
            ),  # not covered by any rule -> 'ask' -> stand-in human approves
            text_response(
                "I documented the project in notes/overview.md. The rm command was blocked."
            ),
        ]
    )

    policy = Policy.from_yaml(HERE / "policy.yaml")
    OUT.mkdir(exist_ok=True)
    trace_path = OUT / "demo.jsonl"
    trace_path.unlink(missing_ok=True)

    with JsonlSink(trace_path) as sink:
        agent = Agent(
            model=model,
            model_id="claude-opus-5-5",  # used for pricing the scripted usage numbers
            system="You are a meticulous documentation assistant.",
            tools=filesystem_tools(workspace) + shell_tools(workspace),
            policy=policy,
            budget=Budget(max_turns=10, max_cost_usd=1.00),
            approval=approve_small_writes,
            trace_listeners=[
                sink,
                lambda e: print(f"  [trace] {e.type}") if e.type.startswith("tool.") else None,
            ],
        )
        print("Running...")
        result = await agent.run(
            "Document this project.", on_text=lambda t: print(f"  [claude] {t}")
        )

    print()
    print("stop reason :", result.stop_reason)
    print("final text  :", result.text)
    print("tool calls  :", [name for name, _ in result.trace.tool_sequence()])
    print("usage       :", result.usage.to_dict())
    print(
        "written file:",
        (workspace / "notes" / "overview.md").read_text(encoding="utf-8").splitlines()[0],
    )

    html_path = OUT / "demo.html"
    html_path.write_text(render_html(result.trace, title="Tether offline demo"), encoding="utf-8")
    print()
    print(f"trace : {trace_path}")
    print(f"report: {html_path}")
    print("Try:   tether trace summary", trace_path)


if __name__ == "__main__":
    asyncio.run(main())
