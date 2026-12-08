"""Typed tools for Claude.

Decorate a plain Python function with :func:`tool` and Tether derives the JSON schema
Claude sees from the type hints, pulls parameter descriptions out of a Google-style
docstring, validates every model-supplied input with pydantic *before* the function
runs, and converts return values and exceptions into ``tool_result`` blocks.

Example::

    @tool
    def get_weather(city: str, unit: str = "celsius") -> str:
        \"\"\"Look up the current weather.

        Args:
            city: City name, e.g. "Paris".
            unit: "celsius" or "fahrenheit".
        \"\"\"
        return f"21 degrees {unit} in {city}"
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeVar, overload

from anthropic.types import ToolParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from tether.errors import ToolDefinitionError, ToolError

ToolFn = Callable[..., Any]
F = TypeVar("F", bound=ToolFn)

_ARGS_SECTION = re.compile(r"^\s*(Args|Arguments|Parameters)\s*:\s*$", re.IGNORECASE)
_ARG_LINE = re.compile(r"^\s*(\*{0,2}\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$")
_OTHER_SECTION = re.compile(
    r"^\s*(Returns?|Raises?|Yields?|Examples?|Notes?|See Also|Attributes)\s*:\s*$", re.IGNORECASE
)
_TOOL_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

DEFAULT_MAX_RESULT_CHARS = 50_000


@dataclass(frozen=True, slots=True)
class ToolResult:
    """What a tool invocation produced, ready to become a ``tool_result`` block."""

    content: str
    is_error: bool = False

    def to_block(self, tool_use_id: str) -> dict[str, Any]:
        block: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": tool_use_id,
            "content": self.content,
        }
        if self.is_error:
            block["is_error"] = True
        return block


def parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into (summary, {param: description}).

    The summary is everything before the ``Args:`` section with whitespace collapsed to
    single newlines between paragraphs. Multi-line parameter descriptions are joined.
    """
    if not doc:
        return "", {}
    lines = inspect.cleandoc(doc).splitlines()
    summary_lines: list[str] = []
    params: dict[str, str] = {}
    section = "summary"
    current: str | None = None
    for line in lines:
        if _ARGS_SECTION.match(line):
            section = "args"
            current = None
            continue
        if _OTHER_SECTION.match(line):
            section = "other"
            continue
        if section == "other":
            continue
        if section == "args":
            if line.strip() == "":
                current = None
                continue
            match = _ARG_LINE.match(line)
            indented = line.startswith((" ", "\t"))
            if match and (current is None or not line.startswith("    " * 2)):
                current = match.group(1).lstrip("*")
                params[current] = match.group(2).strip()
            elif current is not None and indented:
                params[current] = f"{params[current]} {line.strip()}".strip()
        else:
            summary_lines.append(line)
    summary = "\n".join(summary_lines).strip()
    return summary, params


def _parameter_hints(fn: ToolFn, name: str) -> dict[str, Any]:
    """Resolve parameter annotations, ignoring a return annotation that cannot be evaluated.

    Under ``from __future__ import annotations`` hints are strings; they are evaluated in
    the function's globals so that locally defined *return* types never break a tool.
    """
    raw = inspect.get_annotations(fn)
    hints: dict[str, Any] = {}
    for param, raw_annotation in raw.items():
        if param == "return":
            continue
        annotation = raw_annotation
        if isinstance(raw_annotation, str):
            try:
                annotation = eval(raw_annotation, fn.__globals__)  # trusted: the tool's own code
            except Exception as exc:
                raise ToolDefinitionError(
                    f"tool {name!r}: cannot evaluate annotation {raw_annotation!r} "
                    f"for parameter {param!r}: {exc}"
                ) from exc
        hints[param] = annotation
    return hints


def _build_input_model(fn: ToolFn, name: str, param_docs: Mapping[str, str]) -> type[BaseModel]:
    signature = inspect.signature(fn)
    hints = _parameter_hints(fn, name)

    fields: dict[str, Any] = {}
    for param in signature.parameters.values():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise ToolDefinitionError(
                f"tool {name!r}: *args/**kwargs are not supported in tool signatures"
            )
        if param.name not in hints:
            raise ToolDefinitionError(
                f"tool {name!r}: parameter {param.name!r} needs a type annotation"
            )
        annotation = hints[param.name]
        description = param_docs.get(param.name)
        if param.default is inspect.Parameter.empty:
            fields[param.name] = (annotation, Field(..., description=description))
        else:
            fields[param.name] = (annotation, Field(param.default, description=description))

    model_name = "".join(part.capitalize() for part in re.split(r"[^a-zA-Z0-9]", name)) + "Input"
    return create_model(
        model_name,
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )


def _strip_titles(schema: Any) -> Any:
    """pydantic adds ``title`` everywhere; Claude does not need it and it costs tokens."""
    if isinstance(schema, dict):
        return {k: _strip_titles(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_strip_titles(item) for item in schema]
    return schema


def _serialize_result(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump_json(indent=2)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    try:
        return json.dumps(value, indent=2, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


def truncate(text: str, limit: int) -> str:
    """Cut ``text`` to ``limit`` characters with an explicit marker the model can read."""
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}\n...[truncated {omitted} characters]"


@dataclass(slots=True)
class Tool:
    """A callable exposed to Claude with its schema and execution rules.

    Create one with the :func:`tool` decorator rather than by hand.

    Attributes:
        name: Tool name shown to the model (``^[a-zA-Z0-9_-]{1,64}$``).
        description: Natural-language description; the first docstring paragraph.
        fn: The underlying function (sync or async).
        input_model: pydantic model that validates the model's input.
        strict: Send ``strict: true`` so the API guarantees schema-valid inputs.
        eager_input_streaming: Stream large inputs as they are generated (inputs are
            always validated client-side, so this is safe to leave on).
        max_result_chars: Tool output longer than this is truncated before it reaches
            the model, protecting the context window from runaway outputs.
    """

    name: str
    description: str
    fn: ToolFn
    input_model: type[BaseModel]
    strict: bool = False
    eager_input_streaming: bool = True
    max_result_chars: int = DEFAULT_MAX_RESULT_CHARS
    tags: frozenset[str] = field(default_factory=frozenset)

    @property
    def is_async(self) -> bool:
        return inspect.iscoroutinefunction(self.fn)

    def input_schema(self) -> dict[str, Any]:
        schema = _strip_titles(self.input_model.model_json_schema())
        schema["additionalProperties"] = False
        if self.strict:
            # strict mode wants every property listed as required
            schema["required"] = sorted(schema.get("properties", {}).keys())
        return schema  # type: ignore[no-any-return]

    def to_param(self, *, streaming: bool = True) -> ToolParam:
        """The ``tools[]`` entry sent to the API."""
        param: ToolParam = {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema(),
        }
        if self.strict:
            param["strict"] = True
        if streaming and self.eager_input_streaming:
            param["eager_input_streaming"] = True
        return param

    def validate(self, raw_input: Any) -> BaseModel:
        """Validate model-supplied input; raises :class:`pydantic.ValidationError`."""
        if not isinstance(raw_input, Mapping):
            raise TypeError(f"tool input must be an object, got {type(raw_input).__name__}")
        return self.input_model.model_validate(dict(raw_input))

    async def invoke(self, raw_input: Any) -> ToolResult:
        """Validate, run, and package the outcome. Never raises for tool-level failures."""
        try:
            parsed = self.validate(raw_input)
        except (ValidationError, TypeError) as exc:
            payload = json.dumps({"INVALID_INPUT": str(exc), "received": raw_input}, default=str)
            return ToolResult(content=payload, is_error=True)
        kwargs = {name: getattr(parsed, name) for name in type(parsed).model_fields}
        try:
            if self.is_async:
                value = await self.fn(**kwargs)
            else:
                value = await asyncio.to_thread(self.fn, **kwargs)
        except ToolError as exc:
            return ToolResult(content=str(exc), is_error=True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # tool failures must reach the model, not crash the run
            return ToolResult(content=f"{type(exc).__name__}: {exc}", is_error=True)
        return ToolResult(content=truncate(_serialize_result(value), self.max_result_chars))


@overload
def tool(fn: F, /) -> Tool: ...


@overload
def tool(
    fn: None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    strict: bool = False,
    eager_input_streaming: bool = True,
    max_result_chars: int = DEFAULT_MAX_RESULT_CHARS,
    tags: Iterable[str] = (),
) -> Callable[[F], Tool]: ...


def tool(
    fn: F | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    strict: bool = False,
    eager_input_streaming: bool = True,
    max_result_chars: int = DEFAULT_MAX_RESULT_CHARS,
    tags: Iterable[str] = (),
) -> Tool | Callable[[F], Tool]:
    """Turn a typed function into a :class:`Tool`.

    Works bare (``@tool``) or with options (``@tool(name="search", strict=True)``).
    Both sync and ``async def`` functions are supported; sync functions run in a worker
    thread so they never block the event loop.
    """

    def decorate(func: F) -> Tool:
        tool_name = name or func.__name__
        if not _TOOL_NAME.match(tool_name):
            raise ToolDefinitionError(
                f"invalid tool name {tool_name!r}: use 1-64 characters from [a-zA-Z0-9_-]"
            )
        summary, param_docs = parse_docstring(func.__doc__)
        final_description = description or summary
        if not final_description:
            raise ToolDefinitionError(
                f"tool {tool_name!r} needs a description: add a docstring or pass description="
            )
        input_model = _build_input_model(func, tool_name, param_docs)
        return Tool(
            name=tool_name,
            description=final_description,
            fn=func,
            input_model=input_model,
            strict=strict,
            eager_input_streaming=eager_input_streaming,
            max_result_chars=max_result_chars,
            tags=frozenset(tags),
        )

    if fn is not None:
        return decorate(fn)
    return decorate


class ToolRegistry:
    """An ordered, name-unique collection of tools."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for item in tools:
            self.add(item)

    def add(self, item: Tool) -> None:
        if item.name in self._tools:
            raise ToolDefinitionError(f"duplicate tool name {item.name!r}")
        self._tools[item.name] = item

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def to_params(self, *, streaming: bool = True) -> list[ToolParam]:
        """Tool definitions in insertion order (stable order keeps the prompt cache warm)."""
        return [t.to_param(streaming=streaming) for t in self._tools.values()]


AsyncToolFn = Callable[..., Awaitable[Any]]
