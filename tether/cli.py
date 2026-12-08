"""Command-line interface.

``tether run``     run an agent with the built-in tools, a policy, and a budget
``tether trace``   summarise, render, and diff trace files
``tether policy``  validate a policy file and dry-run decisions against it
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm
from rich.table import Table

from tether import __version__
from tether.agent import Agent
from tether.budget import Budget
from tether.builtin_tools import filesystem_tools, shell_tools
from tether.errors import TetherError
from tether.models import DEFAULT_MODEL, AnthropicModel, ModelClient
from tether.policy import Action, ApprovalRequest, Policy, PolicyState, approve_all
from tether.replay import Cassette, RecordingModel, ReplayModel
from tether.report import render_html
from tether.tracing import JsonlSink, Trace, TraceEvent, diff_traces

app = typer.Typer(
    name="tether",
    help="A production-grade harness for Claude agents.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
trace_app = typer.Typer(help="Inspect trace files.", no_args_is_help=True)
policy_app = typer.Typer(help="Validate and dry-run policy files.", no_args_is_help=True)
app.add_typer(trace_app, name="trace")
app.add_typer(policy_app, name="policy")

console = Console()
err_console = Console(stderr=True)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"tether {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    """Tether command-line interface."""


# ---------------------------------------------------------------------------- run


def _interactive_approver(request: ApprovalRequest) -> bool:
    body = json.dumps(dict(request.arguments), indent=2, default=str)
    reason = f"\n[dim]{request.reason}[/dim]" if request.reason else ""
    console.print(
        Panel(
            body, title=f"[bold]{request.tool}[/bold] wants to run{reason}", border_style="yellow"
        )
    )
    return Confirm.ask("Allow this tool call?", default=False, console=console)


async def _ask_in_thread(request: ApprovalRequest) -> bool:
    return await asyncio.to_thread(_interactive_approver, request)


def _live_event_printer(verbose: bool) -> Any:
    def on_event(event: TraceEvent) -> None:
        d = event.data
        if event.type == "tool.requested":
            args = json.dumps(d.get("arguments"), default=str)
            if len(args) > 160:
                args = args[:160] + "…"
            console.print(f"[cyan]→ {d.get('tool')}[/cyan] [dim]{args}[/dim]")
        elif event.type == "policy.decided" and d.get("action") != "allow":
            style = "red" if d.get("action") == "deny" else "yellow"
            console.print(
                f"[{style}]  policy: {d.get('action')}[/{style}] [dim]{d.get('reason') or ''}[/dim]"
            )
        elif event.type == "tool.finished" and (verbose or d.get("is_error")):
            style = "red" if d.get("is_error") else "green"
            preview = str(d.get("result") or "").strip().splitlines()
            first = preview[0][:160] if preview else ""
            console.print(f"[{style}]  ← {d.get('tool')}[/{style}] [dim]{first}[/dim]")
        elif event.type == "model.call.finished" and verbose:
            usage = d.get("usage") or {}
            console.print(
                f"[dim]  model: {d.get('stop_reason')} · {usage.get('input_tokens')} in / "
                f"{usage.get('output_tokens')} out · ${float(d.get('cost_usd') or 0):.4f}[/dim]"
            )
        elif event.type == "budget.exceeded":
            console.print(
                f"[red bold]budget exceeded:[/red bold] {d.get('kind')} (limit {d.get('limit')})"
            )

    return on_event


@app.command()
def run(
    prompt: Annotated[str, typer.Argument(help="The task for the agent.")],
    model: Annotated[str, typer.Option(help="Claude model id.")] = DEFAULT_MODEL,
    system: Annotated[str | None, typer.Option(help="System prompt text.")] = None,
    system_file: Annotated[
        Path | None, typer.Option(help="Read the system prompt from a file.")
    ] = None,
    workspace: Annotated[
        Path, typer.Option(help="Directory the filesystem/shell tools may touch.")
    ] = Path(),
    tools: Annotated[str, typer.Option(help="Comma-separated: fs, shell, none.")] = "fs",
    read_only: Annotated[bool, typer.Option(help="Filesystem tools without write/edit.")] = False,
    policy: Annotated[Path | None, typer.Option(help="Policy YAML file.")] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Auto-approve 'ask' decisions.")] = False,
    max_turns: Annotated[int, typer.Option(help="Budget: max model calls.")] = 30,
    max_cost: Annotated[float | None, typer.Option(help="Budget: max USD.")] = None,
    max_tool_calls: Annotated[
        int | None, typer.Option(help="Budget: max executed tool calls.")
    ] = None,
    max_tokens: Annotated[int, typer.Option(help="Output tokens per model call.")] = 16_000,
    effort: Annotated[str | None, typer.Option(help="low | medium | high | xhigh | max")] = None,
    trace: Annotated[Path | None, typer.Option(help="Write a JSONL trace here.")] = None,
    html: Annotated[Path | None, typer.Option(help="Write an HTML report here.")] = None,
    record: Annotated[
        Path | None, typer.Option(help="Record model responses to this cassette.")
    ] = None,
    replay: Annotated[
        Path | None, typer.Option(help="Replay model responses from this cassette (no API calls).")
    ] = None,
    replay_mode: Annotated[str, typer.Option(help="fingerprint | sequence")] = "fingerprint",
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Print every tool result and model call.")
    ] = False,
    quiet: Annotated[
        bool, typer.Option("--quiet", "-q", help="Only print the final answer.")
    ] = False,
) -> None:
    """Run an agent on a prompt with the built-in tools."""
    if record and replay:
        err_console.print("[red]--record and --replay are mutually exclusive[/red]")
        raise typer.Exit(2)

    system_text = system or ""
    if system_file is not None:
        system_text = system_file.read_text(encoding="utf-8")

    tool_list = []
    selected = {t.strip() for t in tools.split(",") if t.strip()}
    if "fs" in selected:
        tool_list.extend(filesystem_tools(workspace, allow_write=not read_only))
    if "shell" in selected:
        tool_list.extend(shell_tools(workspace))
    unknown = selected - {"fs", "shell", "none"}
    if unknown:
        err_console.print(f"[red]unknown tool set(s): {', '.join(sorted(unknown))}[/red]")
        raise typer.Exit(2)

    try:
        loaded_policy = Policy.from_yaml(policy) if policy else Policy.allow_all()
    except TetherError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2) from exc

    client: ModelClient
    if replay is not None:
        if replay_mode not in ("fingerprint", "sequence"):
            err_console.print("[red]--replay-mode must be fingerprint or sequence[/red]")
            raise typer.Exit(2)
        client = ReplayModel(Cassette.load(replay), mode=replay_mode)  # type: ignore[arg-type]
    elif record is not None:
        client = RecordingModel(AnthropicModel(), Cassette.load_or_new(record))
    else:
        client = AnthropicModel()

    listeners = [] if quiet else [_live_event_printer(verbose)]
    sink = JsonlSink(trace) if trace else None
    if sink is not None:
        listeners.append(sink)

    agent = Agent(
        model=client,
        model_id=model,
        system=system_text,
        tools=tool_list,
        policy=loaded_policy,
        budget=Budget(max_turns=max_turns, max_cost_usd=max_cost, max_tool_calls=max_tool_calls),
        approval=approve_all if yes else _ask_in_thread,
        max_tokens=max_tokens,
        effort=effort,  # type: ignore[arg-type]
        trace_listeners=listeners,
        name="tether-cli",
    )

    def on_text(fragment: str) -> None:
        if not quiet:
            console.print(fragment, end="", highlight=False, markup=False)

    try:
        result = asyncio.run(agent.run(prompt, on_text=on_text))
    except TetherError as exc:
        err_console.print(f"\n[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    finally:
        if sink is not None:
            sink.close()

    if not quiet:
        console.print()
    if quiet:
        console.print(result.text, markup=False, highlight=False)

    if html is not None:
        html.write_text(render_html(result.trace), encoding="utf-8")

    if not quiet:
        u = result.usage
        console.print(
            Panel(
                f"stop: [bold]{result.stop_reason}[/bold]   turns: {u.turns}   "
                f"tool calls: {u.tool_calls}\n"
                f"tokens: {u.input_tokens:,} in / {u.output_tokens:,} out "
                f"(cache read {u.cache_read_input_tokens:,})   cost: ${u.cost_usd:.4f}"
                + (f"\n[yellow]{result.note}[/yellow]" if result.note else "")
                + (f"\ntrace: {trace}" if trace else "")
                + (f"\nreport: {html}" if html else ""),
                title="run summary",
                border_style="green" if result.ok else "yellow",
            )
        )
    if result.stop_reason not in ("end_turn", "stop_sequence"):
        raise typer.Exit(3)


# ---------------------------------------------------------------------------- trace


def _load_trace(path: Path) -> Trace:
    try:
        return Trace.load(path)
    except (OSError, ValueError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2) from exc


@trace_app.command("summary")
def trace_summary(
    path: Annotated[Path, typer.Argument(help="JSONL trace file.")],
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON instead of a table.")] = False,
) -> None:
    """Print headline numbers for a trace."""
    summary = _load_trace(path).summary()
    if as_json:
        console.print_json(json.dumps(summary.to_dict()))
        return
    table = Table(title=f"run {summary.run_id}", show_header=False)
    table.add_column("key", style="dim")
    table.add_column("value")
    for key, value in summary.to_dict().items():
        shown = value
        if key == "tools_used":
            shown = ", ".join(f"{k} ×{v}" for k, v in sorted(value.items())) or "none"
        table.add_row(key, str(shown))
    console.print(table)


@trace_app.command("html")
def trace_html(
    path: Annotated[Path, typer.Argument(help="JSONL trace file.")],
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Destination .html")] = None,
    title: Annotated[str | None, typer.Option(help="Page title.")] = None,
) -> None:
    """Render a trace as a self-contained HTML report."""
    trace = _load_trace(path)
    target = output or path.with_suffix(".html")
    target.write_text(render_html(trace, title=title), encoding="utf-8")
    console.print(f"wrote {target}")


@trace_app.command("diff")
def trace_diff(
    left: Annotated[Path, typer.Argument(help="Baseline trace.")],
    right: Annotated[Path, typer.Argument(help="Trace to compare.")],
) -> None:
    """Compare the tool-call sequences of two runs. Exit 1 when they differ."""
    result = diff_traces(_load_trace(left), _load_trace(right))
    if result.identical:
        console.print(f"[green]identical tool-call sequence[/green] ({result.common_prefix} calls)")
        return
    console.print(f"[yellow]sequences diverge after {result.common_prefix} common call(s)[/yellow]")
    table = Table(show_header=True)
    table.add_column(f"only in {left.name}", overflow="fold")
    table.add_column(f"only in {right.name}", overflow="fold")
    rows = max(len(result.left_only), len(result.right_only))
    for i in range(rows):
        lhs = result.left_only[i] if i < len(result.left_only) else None
        rhs = result.right_only[i] if i < len(result.right_only) else None
        table.add_row(
            f"{lhs[0]} {json.dumps(lhs[1], default=str)}" if lhs else "",
            f"{rhs[0]} {json.dumps(rhs[1], default=str)}" if rhs else "",
        )
    console.print(table)
    raise typer.Exit(1)


# ---------------------------------------------------------------------------- policy


@policy_app.command("check")
def policy_check(path: Annotated[Path, typer.Argument(help="Policy YAML file.")]) -> None:
    """Validate a policy file and list its rules."""
    try:
        loaded = Policy.from_yaml(path)
    except TetherError as exc:
        err_console.print(f"[red]invalid policy:[/red] {exc}")
        raise typer.Exit(1) from exc
    table = Table(title=f"{path} · default: {loaded.default.value}")
    table.add_column("#", style="dim")
    table.add_column("tool")
    table.add_column("match")
    table.add_column("action")
    table.add_column("reason")
    for index, rule in enumerate(loaded.rules, start=1):
        style = {"allow": "green", "deny": "red", "ask": "yellow"}[rule.action.value]
        match = json.dumps(dict(rule.match), default=str) if rule.match else ""
        extra = f" (max {rule.max_calls})" if rule.max_calls is not None else ""
        table.add_row(
            str(index),
            rule.tool,
            match,
            f"[{style}]{rule.action.value}{extra}[/{style}]",
            rule.reason or "",
        )
    console.print(table)
    console.print(f"[green]ok[/green]: {len(loaded.rules)} rule(s)")


@policy_app.command("test")
def policy_test(
    path: Annotated[Path, typer.Argument(help="Policy YAML file.")],
    tool: Annotated[str, typer.Argument(help="Tool name to evaluate.")],
    arg: Annotated[
        list[str] | None, typer.Option("--arg", "-a", help="key=value argument (repeatable).")
    ] = None,
) -> None:
    """Dry-run a tool call against a policy and show the decision."""
    try:
        loaded = Policy.from_yaml(path)
    except TetherError as exc:
        err_console.print(f"[red]invalid policy:[/red] {exc}")
        raise typer.Exit(1) from exc
    arguments: dict[str, Any] = {}
    for item in arg or []:
        if "=" not in item:
            err_console.print(f"[red]--arg expects key=value, got {item!r}[/red]")
            raise typer.Exit(2)
        key, _, value = item.partition("=")
        arguments[key] = value
    decision = loaded.evaluate(tool, arguments, PolicyState())
    style = {"allow": "green", "deny": "red", "ask": "yellow"}[decision.action.value]
    console.print(f"[{style} bold]{decision.action.value}[/{style} bold]  {decision.reason or ''}")
    if decision.rule is not None:
        console.print(
            f"[dim]matched rule: {json.dumps(decision.rule.to_dict(), default=str)}[/dim]"
        )
    if decision.action is Action.DENY:
        raise typer.Exit(1)


def main() -> None:  # pragma: no cover - thin wrapper
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
