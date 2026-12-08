from __future__ import annotations

import json
from pathlib import Path

import pytest
from tether import JsonlSink, Trace, TraceEvent, Tracer, diff_traces
from tether.report import render_html
from tether.tracing import (
    MODEL_CALL_FINISHED,
    POLICY_DECIDED,
    RUN_FINISHED,
    RUN_STARTED,
    TOOL_FINISHED,
    TOOL_REQUESTED,
)


def make_trace() -> Trace:
    tracer = Tracer("run1")
    tracer.emit(RUN_STARTED, 0, agent="a", model="m", prompt="do <script>alert(1)</script>")
    tracer.emit(
        MODEL_CALL_FINISHED,
        1,
        model="m",
        stop_reason="tool_use",
        latency_ms=12.0,
        usage={"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 50},
        cost_usd=0.001,
        text="",
        tool_uses=[{"id": "t1", "name": "read_file"}],
    )
    tracer.emit(TOOL_REQUESTED, 1, tool="read_file", tool_use_id="t1", arguments={"path": "a"})
    tracer.emit(
        POLICY_DECIDED,
        1,
        tool="read_file",
        tool_use_id="t1",
        action="allow",
        rule=None,
        reason=None,
    )
    tracer.emit(
        TOOL_FINISHED,
        1,
        tool="read_file",
        tool_use_id="t1",
        is_error=False,
        latency_ms=1.0,
        result="x",
        result_chars=1,
    )
    tracer.emit(
        TOOL_REQUESTED, 1, tool="run_command", tool_use_id="t2", arguments={"command": "rm"}
    )
    tracer.emit(
        POLICY_DECIDED,
        1,
        tool="run_command",
        tool_use_id="t2",
        action="deny",
        rule=None,
        reason="no",
    )
    tracer.emit(
        TOOL_FINISHED,
        1,
        tool="run_command",
        tool_use_id="t2",
        is_error=True,
        latency_ms=0.0,
        result="denied",
        result_chars=6,
    )
    tracer.emit(
        MODEL_CALL_FINISHED,
        2,
        model="m",
        stop_reason="end_turn",
        latency_ms=5.0,
        usage={"input_tokens": 10, "output_tokens": 5},
        cost_usd=0.0005,
        text="done & dusted",
        tool_uses=[],
    )
    tracer.emit(RUN_FINISHED, 2, stop_reason="end_turn", final_text="done & dusted", usage={})
    return tracer.trace


def test_summary_numbers():
    s = make_trace().summary()
    assert s.run_id == "run1"
    assert s.turns == 2
    assert s.model_calls == 2
    assert s.tool_calls == 2
    assert s.tool_errors == 1
    assert s.denied == 1
    assert s.input_tokens == 110
    assert s.output_tokens == 25
    assert s.cache_read_input_tokens == 50
    assert s.cost_usd == pytest.approx(0.0015)
    assert s.stop_reason == "end_turn"
    assert s.tools_used == {"read_file": 1, "run_command": 1}
    assert s.to_dict()["tool_calls"] == 2


def test_jsonl_round_trip(tmp_path: Path):
    path = tmp_path / "t.jsonl"
    tracer = Tracer("abc")
    with JsonlSink(path) as sink:
        tracer.add_listener(sink)
        tracer.emit(RUN_STARTED, 0, prompt="hi")
        tracer.emit(RUN_FINISHED, 1, stop_reason="end_turn", final_text="yo", usage={})
    loaded = Trace.load(path)
    assert len(loaded) == 2
    assert loaded.run_id == "abc"
    assert loaded.final_text() == "yo"
    assert [e.type for e in loaded] == [RUN_STARTED, RUN_FINISHED]
    first = json.loads(path.read_text().splitlines()[0])
    assert first["v"] == 1


def test_load_rejects_malformed(tmp_path: Path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"type": "x"}\n\nnot json\n')
    with pytest.raises(ValueError, match="malformed"):
        Trace.load(path)


def test_save_and_reload(tmp_path: Path):
    trace = make_trace()
    trace.save(tmp_path / "nested" / "t.jsonl")
    again = Trace.load(tmp_path / "nested" / "t.jsonl")
    assert [e.to_dict() for e in again] == [e.to_dict() for e in trace]


def test_event_from_dict_defaults():
    event = TraceEvent.from_dict({"type": "x", "run_id": "r"})
    assert event.turn == 0 and event.seq == 0 and event.data == {}


def test_empty_trace():
    trace = Trace([])
    assert trace.run_id == ""
    assert trace.final_text() is None
    assert trace.summary().turns == 0


def test_diff_identical_and_divergent():
    a = make_trace()
    assert diff_traces(a, a).identical
    tracer = Tracer("run2")
    tracer.emit(TOOL_REQUESTED, 1, tool="read_file", tool_use_id="t1", arguments={"path": "a"})
    tracer.emit(TOOL_REQUESTED, 1, tool="write_file", tool_use_id="t2", arguments={"path": "b"})
    diff = diff_traces(a, tracer.trace)
    assert diff.common_prefix == 1
    assert diff.left_only == [("run_command", {"command": "rm"})]
    assert diff.right_only == [("write_file", {"path": "b"})]


def test_html_report_escapes_and_includes_content():
    html = render_html(make_trace(), title="My <run>")
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html
    assert "My &lt;run&gt;" in html
    assert "read_file" in html and "run_command" in html
    assert 'class="badge deny"' in html
    assert "done &amp; dusted" in html
    assert "$0.0015" in html


def test_html_report_handles_empty_trace():
    html = render_html(Trace([]))
    assert "<!DOCTYPE html>" in html
