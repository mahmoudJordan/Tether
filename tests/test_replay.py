from __future__ import annotations

import json
from pathlib import Path

import pytest
from tether import (
    Agent,
    Cassette,
    CassetteMiss,
    RecordingModel,
    ReplayError,
    ReplayModel,
    ScriptedModel,
    text_response,
    tool_use_response,
)
from tether.models import ModelRequest


def scripted():
    return ScriptedModel(
        [tool_use_response(("add", {"a": 2, "b": 3}), text="adding"), text_response("5")]
    )


async def test_record_then_replay_is_deterministic(add_tool, tmp_path: Path):
    path = tmp_path / "c.json"
    recorder = RecordingModel(scripted(), Cassette(path))
    first = await Agent(model=recorder, tools=[add_tool]).run("2+3?")
    assert first.text == "5"
    assert path.exists()
    cassette = Cassette.load(path)
    assert len(cassette) == 2
    assert cassette.interactions[0].request["messages"][0] == {"role": "user", "content": "2+3?"}
    assert cassette.interactions[0].response["stop_reason"] == "tool_use"

    chunks: list[str] = []
    replay = ReplayModel(cassette)
    second = await Agent(model=replay, tools=[add_tool]).run("2+3?", on_text=chunks.append)
    assert second.text == "5"
    assert chunks == ["adding", "5"]
    assert second.trace.tool_sequence() == first.trace.tool_sequence()
    assert second.messages == first.messages
    assert replay.misses == 0


async def test_replay_miss_raises_with_helpful_message(add_tool, tmp_path: Path):
    path = tmp_path / "c.json"
    await Agent(model=RecordingModel(scripted(), Cassette(path)), tools=[add_tool]).run("2+3?")
    replay = ReplayModel(Cassette.load(path))
    with pytest.raises(CassetteMiss, match="prompt, tools, or an earlier tool result changed"):
        await Agent(model=replay, tools=[add_tool]).run("a different prompt")


async def test_sequence_mode_ignores_content(add_tool, tmp_path: Path):
    path = tmp_path / "c.json"
    await Agent(model=RecordingModel(scripted(), Cassette(path)), tools=[add_tool]).run("2+3?")
    replay = ReplayModel(Cassette.load(path), mode="sequence")
    result = await Agent(model=replay, tools=[add_tool], system="totally new prompt").run(
        "whatever"
    )
    assert result.text == "5"
    with pytest.raises(CassetteMiss):
        await replay.complete(ModelRequest(model="m", messages=[], max_tokens=1))


async def test_fallback_records_new_interactions(add_tool, tmp_path: Path):
    path = tmp_path / "c.json"
    cassette = Cassette(path)
    replay = ReplayModel(cassette, fallback=ScriptedModel([text_response("live answer")]))
    result = await Agent(model=replay).run("new question")
    assert result.text == "live answer"
    assert replay.misses == 1
    assert len(Cassette.load(path)) == 1
    # now served from the cassette, no fallback needed
    replay2 = ReplayModel(Cassette.load(path))
    assert (await Agent(model=replay2).run("new question")).text == "live answer"


async def test_same_fingerprint_twice_uses_distinct_recordings():
    cassette = Cassette()
    request = ModelRequest(model="m", messages=[{"role": "user", "content": "x"}], max_tokens=5)
    cassette.record(request, text_response("first"))
    cassette.record(request, text_response("second"))
    replay = ReplayModel(cassette)
    assert (await replay.complete(request)).content[0].text == "first"
    assert (await replay.complete(request)).content[0].text == "second"
    with pytest.raises(CassetteMiss):
        await replay.complete(request)


def test_fingerprint_is_stable_and_sensitive():
    base = ModelRequest(
        model="m", messages=[{"role": "user", "content": "x"}], max_tokens=5, system="s"
    )
    same = ModelRequest(
        model="m", messages=[{"role": "user", "content": "x"}], max_tokens=5, system="s"
    )
    other = ModelRequest(
        model="m", messages=[{"role": "user", "content": "y"}], max_tokens=5, system="s"
    )
    assert base.fingerprint() == same.fingerprint()
    assert base.fingerprint() != other.fingerprint()


def test_cassette_errors(tmp_path: Path):
    bad = tmp_path / "bad.json"
    bad.write_text("not json")
    with pytest.raises(ReplayError, match="invalid JSON"):
        Cassette.load(bad)
    bad.write_text("[]")
    with pytest.raises(ReplayError, match="JSON object"):
        Cassette.load(bad)
    bad.write_text(json.dumps({"version": 99}))
    with pytest.raises(ReplayError, match="version"):
        Cassette.load(bad)
    bad.write_text(json.dumps({"version": 1, "interactions": [{"nope": 1}]}))
    with pytest.raises(ReplayError, match="malformed interaction"):
        Cassette.load(bad)
    with pytest.raises(ReplayError, match="no path"):
        Cassette().save()
    with pytest.raises(ReplayError, match="unknown replay mode"):
        ReplayModel(Cassette(), mode="fuzzy")  # type: ignore[arg-type]


def test_load_or_new(tmp_path: Path):
    path = tmp_path / "new.json"
    cassette = Cassette.load_or_new(path)
    assert len(cassette) == 0 and cassette.path == path
    cassette.save()
    assert Cassette.load_or_new(path).path == path
