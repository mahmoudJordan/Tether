"""A file-editing agent with a real policy and a cost cap. Needs credentials.

ant auth login            # or: export ANTHROPIC_API_KEY=...
python examples/file_assistant.py "Add type hints to src/widget.py" --workspace ./myproject
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from tether import Agent, ApprovalRequest, Budget, JsonlSink, Policy
from tether.builtin_tools import filesystem_tools, shell_tools
from tether.report import render_html

HERE = Path(__file__).resolve().parent

SYSTEM = """You are a careful software engineer working inside a repository checkout.
Read before you write. Make minimal, well-scoped changes. Run the tests when you change code.
Explain what you changed at the end."""


async def terminal_approver(request: ApprovalRequest) -> bool:
    print(f"\n[approval needed] {request.tool} {dict(request.arguments)}")
    if request.reason:
        print(f"  reason: {request.reason}")
    answer = await asyncio.to_thread(input, "  allow? [y/N] ")
    return answer.strip().lower() in ("y", "yes")


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--max-cost", type=float, default=1.00)
    parser.add_argument("--trace", type=Path, default=Path("tether-run.jsonl"))
    args = parser.parse_args()

    with JsonlSink(args.trace) as sink:
        agent = Agent(
            model=args.model,
            system=SYSTEM,
            tools=filesystem_tools(args.workspace) + shell_tools(args.workspace, timeout=120),
            policy=Policy.from_yaml(HERE / "policy.yaml"),
            budget=Budget(max_turns=40, max_cost_usd=args.max_cost, max_seconds=900),
            approval=terminal_approver,
            effort="high",
            trace_listeners=[sink],
        )
        result = await agent.run(args.task, on_text=lambda t: print(t, end="", flush=True))

    print(
        f"\n\nstop: {result.stop_reason}  cost: ${result.usage.cost_usd:.4f}  turns: {result.usage.turns}"
    )
    report = args.trace.with_suffix(".html")
    report.write_text(render_html(result.trace), encoding="utf-8")
    print(f"trace: {args.trace}\nreport: {report}")
    return 0 if result.ok else 3


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
