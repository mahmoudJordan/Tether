from __future__ import annotations

import json

import pytest
from pydantic import BaseModel
from tether import ToolDefinitionError, ToolError, ToolRegistry, tool
from tether.tools import ToolResult, parse_docstring, truncate


def test_schema_from_signature_and_docstring(add_tool):
    param = add_tool.to_param()
    assert param["name"] == "add"
    assert param["description"] == "Add two integers."
    schema = param["input_schema"]
    assert schema["type"] == "object"
    assert schema["properties"]["a"] == {"type": "integer", "description": "First addend."}
    assert schema["required"] == ["a", "b"]
    assert schema["additionalProperties"] is False
    assert param["eager_input_streaming"] is True
    assert "title" not in json.dumps(schema)


def test_defaults_and_optional_fields():
    @tool
    def greet(name: str, excited: bool = False, times: int | None = None) -> str:
        """Greet someone.

        Args:
            name: Who to greet.
            excited: Add an exclamation mark.
            times: Repeat count.
        """
        return name

    schema = greet.input_schema()
    assert schema["required"] == ["name"]
    assert schema["properties"]["excited"]["default"] is False
    assert "anyOf" in schema["properties"]["times"] or "type" in schema["properties"]["times"]


def test_strict_marks_everything_required_and_sets_flag():
    @tool(strict=True)
    def f(a: str, b: int = 1) -> str:
        """Do a thing."""
        return a

    param = f.to_param()
    assert param["strict"] is True
    assert param["input_schema"]["required"] == ["a", "b"]


def test_non_streaming_param_omits_eager_flag(add_tool):
    assert "eager_input_streaming" not in add_tool.to_param(streaming=False)


def test_missing_docstring_is_an_error():
    with pytest.raises(ToolDefinitionError, match="needs a description"):

        @tool
        def nameless(a: int) -> int:
            return a


def test_description_override_allows_missing_docstring():
    @tool(description="Adds.", name="plus")
    def nameless(a: int) -> int:
        return a

    assert nameless.name == "plus"
    assert nameless.description == "Adds."


def test_missing_annotation_is_an_error():
    with pytest.raises(ToolDefinitionError, match="type annotation"):

        @tool
        def bad(a):
            """Bad."""
            return a


def test_varargs_rejected():
    with pytest.raises(ToolDefinitionError, match="args"):

        @tool
        def bad(*args: int) -> int:
            """Bad."""
            return 0


def test_invalid_name_rejected():
    with pytest.raises(ToolDefinitionError, match="invalid tool name"):

        @tool(name="has space")
        def f(a: int) -> int:
            """x"""
            return a


async def test_invoke_sync_runs_in_thread(add_tool):
    result = await add_tool.invoke({"a": 2, "b": 3})
    assert result.is_error is False
    assert result.content == "5"


async def test_invoke_async(echo_tool):
    result = await echo_tool.invoke({"text": "hey"})
    assert result.content == "hey"


async def test_invoke_validation_error_is_tool_result(add_tool):
    result = await add_tool.invoke({"a": "not-a-number", "b": 1})
    assert result.is_error is True
    payload = json.loads(result.content)
    assert "INVALID_INPUT" in payload
    assert payload["received"] == {"a": "not-a-number", "b": 1}


async def test_invoke_extra_field_rejected(add_tool):
    result = await add_tool.invoke({"a": 1, "b": 2, "c": 3})
    assert result.is_error is True


async def test_invoke_non_object_input(add_tool):
    result = await add_tool.invoke(["a", "b"])
    assert result.is_error is True


async def test_tool_error_becomes_error_result():
    @tool
    def boom(x: int) -> int:
        """Boom."""
        raise ToolError("nope")

    result = await boom.invoke({"x": 1})
    assert result == result.__class__(content="nope", is_error=True)


async def test_unexpected_exception_is_contained():
    @tool
    def boom(x: int) -> int:
        """Boom."""
        return 1 // x

    result = await boom.invoke({"x": 0})
    assert result.is_error is True
    assert "ZeroDivisionError" in result.content


async def test_result_serialisation_for_dict_and_model():
    class Out(BaseModel):
        ok: bool

    @tool
    def a(x: int) -> dict:
        """a"""
        return {"x": x, "nested": [1, 2]}

    @tool
    def b(x: int) -> Out:
        """b"""
        return Out(ok=True)

    @tool
    def c(x: int) -> None:
        """c"""
        return None

    assert json.loads((await a.invoke({"x": 1})).content) == {"x": 1, "nested": [1, 2]}
    assert json.loads((await b.invoke({"x": 1})).content) == {"ok": True}
    assert (await c.invoke({"x": 1})).content == ""


async def test_result_truncation():
    @tool(max_result_chars=10)
    def big(x: int) -> str:
        """big"""
        return "y" * 100

    result = await big.invoke({"x": 1})
    assert result.content.startswith("yyyyyyyyyy")
    assert "truncated 90 characters" in result.content


def test_truncate_noop_when_short():
    assert truncate("abc", 10) == "abc"


def test_result_block_shape():
    assert ToolResult("ok").to_block("id1") == {
        "type": "tool_result",
        "tool_use_id": "id1",
        "content": "ok",
    }
    assert ToolResult("bad", is_error=True).to_block("id1")["is_error"] is True


def test_registry_rejects_duplicates(add_tool):
    registry = ToolRegistry([add_tool])
    with pytest.raises(ToolDefinitionError, match="duplicate"):
        registry.add(add_tool)
    assert "add" in registry
    assert registry.names == ["add"]
    assert len(registry) == 1
    assert registry.get("missing") is None
    assert [p["name"] for p in registry.to_params()] == ["add"]


def test_parse_docstring_handles_multiline_and_sections():
    summary, params = parse_docstring(
        """Summary line.

        More summary.

        Args:
            first (str): The first
                continued here.
            second: Second one.

        Returns:
            Something.
        """
    )
    assert summary == "Summary line.\n\nMore summary."
    assert params == {"first": "The first continued here.", "second": "Second one."}


def test_parse_docstring_empty():
    assert parse_docstring(None) == ("", {})
