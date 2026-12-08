"""Render a :class:`~tether.tracing.Trace` as a self-contained HTML page.

No external assets, no JavaScript framework: the file opens anywhere and can be
attached to a pull request or a bug report. Everything from the trace is HTML-escaped.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from typing import Any

from tether.tracing import (
    APPROVAL_RESOLVED,
    BUDGET_EXCEEDED,
    CONTEXT_PRUNED,
    ERROR,
    MODEL_CALL_FINISHED,
    POLICY_DECIDED,
    RUN_FINISHED,
    RUN_STARTED,
    TOOL_FINISHED,
    TOOL_REQUESTED,
    Trace,
    TraceEvent,
)

_CSS = """
:root{--bg:#fafafa;--card:#fff;--fg:#1a1a1a;--muted:#666;--line:#e3e3e3;
--allow:#1b7f3b;--deny:#b42318;--ask:#b25e09;--model:#2f5fd0;--err:#b42318;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
@media (prefers-color-scheme:dark){:root{--bg:#111315;--card:#1a1d21;--fg:#e8e8e8;--muted:#9a9a9a;--line:#2b2f35;
--allow:#4cc46a;--deny:#ff7b6b;--ask:#f0a84a;--model:#7da2ff;--err:#ff7b6b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1000px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:32px 0 12px}
.sub{color:var(--muted);margin-bottom:24px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.tile .k{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}
.tile .v{font-size:20px;font-weight:600;margin-top:2px;font-variant-numeric:tabular-nums}
.turn{margin-top:20px}.turn-h{font-weight:600;color:var(--muted);font-size:12px;margin-bottom:8px}
.card{background:var(--card);border:1px solid var(--line);border-left:3px solid var(--line);border-radius:8px;padding:12px 14px;margin-bottom:10px}
.card.model{border-left-color:var(--model)}.card.allow{border-left-color:var(--allow)}
.card.deny{border-left-color:var(--deny)}.card.ask{border-left-color:var(--ask)}.card.error{border-left-color:var(--err)}
.row{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:baseline}
.name{font-weight:600;font-family:var(--mono)}
.badge{font-size:11px;padding:1px 8px;border-radius:999px;border:1px solid currentColor;text-transform:uppercase;letter-spacing:.04em}
.badge.allow{color:var(--allow)}.badge.deny{color:var(--deny)}.badge.ask{color:var(--ask)}.badge.model{color:var(--model)}.badge.err{color:var(--err)}
.meta{color:var(--muted);font-size:12px;font-variant-numeric:tabular-nums}
pre{background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:10px 12px;overflow:auto;
font:12px/1.45 var(--mono);white-space:pre-wrap;word-break:break-word;margin:8px 0 0;max-height:360px}
details summary{cursor:pointer;color:var(--muted);font-size:12px;margin-top:8px}
.text{white-space:pre-wrap;margin-top:8px}
.foot{margin-top:40px;color:var(--muted);font-size:12px}
"""


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _json(value: Any) -> str:
    return _esc(json.dumps(value, indent=2, ensure_ascii=False, default=str))


def _fmt_usd(value: float) -> str:
    return f"${value:,.4f}" if value < 1 else f"${value:,.2f}"


def _fmt_int(value: int) -> str:
    return f"{value:,}"


def _tile(label: str, value: str) -> str:
    return f'<div class="tile"><div class="k">{_esc(label)}</div><div class="v">{_esc(value)}</div></div>'


def _model_card(event: TraceEvent) -> str:
    d = event.data
    usage = d.get("usage") or {}
    meta = (
        f"{_fmt_int(int(usage.get('input_tokens', 0)))} in / "
        f"{_fmt_int(int(usage.get('output_tokens', 0)))} out"
    )
    cached = int(usage.get("cache_read_input_tokens") or 0)
    if cached:
        meta += f" / {_fmt_int(cached)} cached"
    text = d.get("text") or ""
    tool_uses = d.get("tool_uses") or []
    tools_line = ""
    if tool_uses:
        names = ", ".join(_esc(t.get("name")) for t in tool_uses)
        tools_line = f'<div class="meta">requested tools: {names}</div>'
    body = f'<div class="text">{_esc(text)}</div>' if text else ""
    return (
        '<div class="card model"><div class="row">'
        f'<span class="badge model">model</span><span class="name">{_esc(d.get("model"))}</span>'
        f'<span class="meta">{_esc(d.get("stop_reason"))} · {meta} · {_fmt_usd(float(d.get("cost_usd") or 0))}'
        f" · {float(d.get('latency_ms') or 0):,.0f} ms</span></div>{tools_line}{body}</div>"
    )


def _tool_card(
    requested: TraceEvent,
    decision: TraceEvent | None,
    approval: TraceEvent | None,
    finished: TraceEvent | None,
) -> str:
    action = (decision.data.get("action") if decision else None) or "allow"
    is_error = bool(finished and finished.data.get("is_error"))
    classes = f"card {action}" + (" error" if is_error else "")
    badges = f'<span class="badge {action}">{_esc(action)}</span>'
    if approval is not None:
        verdict = "approved" if approval.data.get("approved") else "declined"
        badges += f'<span class="badge {"allow" if approval.data.get("approved") else "deny"}">{verdict}</span>'
    if is_error:
        badges += '<span class="badge err">error</span>'
    reason = decision.data.get("reason") if decision else None
    reason_html = f'<div class="meta">{_esc(reason)}</div>' if reason else ""
    latency = f"{float(finished.data.get('latency_ms') or 0):,.0f} ms" if finished else "no result"
    result_html = ""
    if finished is not None:
        chars = int(finished.data.get("result_chars") or 0)
        result_html = (
            f"<details><summary>result ({_fmt_int(chars)} chars)</summary>"
            f"<pre>{_esc(finished.data.get('result') or '')}</pre></details>"
        )
    return (
        f'<div class="{classes}"><div class="row">{badges}'
        f'<span class="name">{_esc(requested.data.get("tool"))}</span>'
        f'<span class="meta">{_esc(latency)}</span></div>{reason_html}'
        f"<pre>{_json(requested.data.get('arguments') or {})}</pre>{result_html}</div>"
    )


def _simple_card(title: str, body: str, cls: str = "") -> str:
    return f'<div class="card {cls}"><div class="row"><span class="name">{_esc(title)}</span></div><div class="text">{_esc(body)}</div></div>'


def render_html(trace: Trace, *, title: str | None = None) -> str:
    """Return a complete HTML document for ``trace``."""
    summary = trace.summary()
    started = trace.of_type(RUN_STARTED)
    run_info = started[0].data if started else {}
    finished = trace.of_type(RUN_FINISHED)
    final = finished[-1].data if finished else {}
    when = (
        datetime.fromtimestamp(trace.events[0].ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        if trace.events
        else ""
    )
    page_title = title or f"Tether run {summary.run_id}"

    tiles = "".join(
        [
            _tile("stop reason", str(summary.stop_reason or "n/a")),
            _tile("cost", _fmt_usd(summary.cost_usd)),
            _tile("turns", str(summary.turns)),
            _tile("tool calls", str(summary.tool_calls)),
            _tile("denied", str(summary.denied)),
            _tile("input tokens", _fmt_int(summary.input_tokens)),
            _tile("output tokens", _fmt_int(summary.output_tokens)),
            _tile("cache reads", _fmt_int(summary.cache_read_input_tokens)),
            _tile("duration", f"{summary.duration_seconds:.1f}s"),
        ]
    )

    # Index helper events by tool_use_id so each tool call renders as one card.
    by_id: dict[str, dict[str, TraceEvent]] = {}
    for event in trace.events:
        tool_use_id = event.data.get("tool_use_id")
        if event.type in (POLICY_DECIDED, APPROVAL_RESOLVED, TOOL_FINISHED) and tool_use_id:
            by_id.setdefault(str(tool_use_id), {})[event.type] = event

    turns: dict[int, list[str]] = {}
    for event in trace.events:
        cards = turns.setdefault(event.turn, [])
        if event.type == MODEL_CALL_FINISHED:
            cards.append(_model_card(event))
        elif event.type == TOOL_REQUESTED:
            related = by_id.get(str(event.data.get("tool_use_id")), {})
            cards.append(
                _tool_card(
                    event,
                    related.get(POLICY_DECIDED),
                    related.get(APPROVAL_RESOLVED),
                    related.get(TOOL_FINISHED),
                )
            )
        elif event.type == BUDGET_EXCEEDED:
            d = event.data
            cards.append(
                _simple_card(
                    "budget exceeded",
                    f"{d.get('kind')}: limit {d.get('limit')}, reached {d.get('actual')}",
                    "deny",
                )
            )
        elif event.type == CONTEXT_PRUNED:
            cards.append(
                _simple_card(
                    "context pruned", f"{event.data.get('cleared_blocks')} tool result(s) cleared"
                )
            )
        elif event.type == ERROR:
            cards.append(_simple_card("error", str(event.data.get("error")), "error"))

    timeline = []
    for turn in sorted(turns):
        if not turns[turn]:
            continue
        label = "setup" if turn == 0 else f"turn {turn}"
        timeline.append(
            f'<section class="turn"><div class="turn-h">{_esc(label)}</div>{"".join(turns[turn])}</section>'
        )

    prompt = run_info.get("prompt")
    prompt_html = f"<h2>Prompt</h2><pre>{_esc(prompt)}</pre>" if prompt else ""
    final_text = final.get("final_text")
    final_html = f"<h2>Final answer</h2><pre>{_esc(final_text)}</pre>" if final_text else ""
    tools_used = (
        ", ".join(f"{_esc(k)} ×{v}" for k, v in sorted(summary.tools_used.items())) or "none"
    )

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(page_title)}</title><style>{_CSS}</style></head>
<body><main>
<h1>{_esc(page_title)}</h1>
<div class="sub">{_esc(run_info.get("agent", "agent"))} · {_esc(run_info.get("model", ""))} · {_esc(when)} · tools used: {tools_used}</div>
<div class="tiles">{tiles}</div>
{prompt_html}
<h2>Timeline</h2>
{"".join(timeline)}
{final_html}
<div class="foot">Generated by Tether · trace format v1 · {len(trace)} events</div>
</main></body></html>
"""
