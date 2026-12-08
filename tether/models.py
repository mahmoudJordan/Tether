"""Model clients: the one seam between the agent loop and the network.

:class:`ModelClient` is a tiny protocol with a single ``complete`` coroutine. The agent
only ever talks to it, which is what makes the rest of Tether testable and replayable:

* :class:`AnthropicModel` streams from the Claude API through the official SDK.
* :class:`ScriptedModel` returns canned responses for unit tests and demos.
* :class:`~tether.replay.RecordingModel` / :class:`~tether.replay.ReplayModel` wrap any
  client to record a cassette and play it back without network access.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from anthropic import AsyncAnthropic
from anthropic.types import Message

from tether.errors import TetherError

TextCallback = Callable[[str], None]
Effort = Literal["low", "medium", "high", "xhigh", "max"]

DEFAULT_MODEL = "claude-opus-5-5"


@dataclass(slots=True)
class ModelRequest:
    """Everything needed for one ``messages.stream`` call, as plain data.

    Keeping this as data (not SDK objects) means a request can be hashed for replay,
    written to a cassette, and rebuilt identically later.
    """

    model: str
    messages: list[dict[str, Any]]
    max_tokens: int
    system: str | None = None
    tools: list[dict[str, Any]] = field(default_factory=list)
    thinking: dict[str, Any] | None = None
    output_config: dict[str, Any] | None = None
    cache_system_prompt: bool = True

    def to_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``client.messages.stream``."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": self.messages,
        }
        if self.system:
            if self.cache_system_prompt:
                kwargs["system"] = [
                    {"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}
                ]
            else:
                kwargs["system"] = self.system
        if self.tools:
            kwargs["tools"] = self.tools
        if self.thinking is not None:
            kwargs["thinking"] = self.thinking
        if self.output_config:
            kwargs["output_config"] = self.output_config
        return kwargs

    def fingerprint(self) -> str:
        """Stable SHA-256 over the canonical JSON of the request (used by cassettes)."""
        canonical = json.dumps(self.to_kwargs(), sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@runtime_checkable
class ModelClient(Protocol):
    """Anything that can turn a :class:`ModelRequest` into a :class:`Message`."""

    async def complete(
        self, request: ModelRequest, *, on_text: TextCallback | None = None
    ) -> Message: ...


class AnthropicModel:
    """Streams responses from the Claude API with the official ``anthropic`` SDK.

    The SDK client is created lazily so that importing or constructing this class never
    needs credentials; only the first real call does. Credentials resolve from the
    environment (``ANTHROPIC_API_KEY``) or an ``ant auth login`` profile.

    Args:
        client: An existing :class:`anthropic.AsyncAnthropic`; built on demand if omitted.
        json_retries: With eager input streaming the SDK raises ``ValueError`` for tool
            input it cannot parse at all. The turn is re-issued up to this many times.
    """

    def __init__(self, client: AsyncAnthropic | None = None, *, json_retries: int = 2) -> None:
        self._client = client
        self.json_retries = json_retries

    @property
    def client(self) -> AsyncAnthropic:
        if self._client is None:
            self._client = AsyncAnthropic()
        return self._client

    async def complete(
        self, request: ModelRequest, *, on_text: TextCallback | None = None
    ) -> Message:
        attempts = 0
        while True:
            try:
                async with self.client.messages.stream(**request.to_kwargs()) as stream:
                    async for event in stream:
                        if event.type == "text" and on_text is not None:
                            on_text(event.text)
                    return await stream.get_final_message()
            except ValueError:
                # Only unparseable eager-streamed tool JSON reaches here: SDK API errors
                # (rate limits, auth, ...) are not ValueErrors and propagate untouched.
                attempts += 1
                if attempts > self.json_retries:
                    raise


class ScriptExhausted(TetherError):
    """A :class:`ScriptedModel` was asked for more responses than it was given."""


class ScriptedModel:
    """Returns pre-written responses in order. The workhorse of Tether's own test-suite.

    Pass :class:`anthropic.types.Message` objects, or use the helpers
    :func:`text_response` and :func:`tool_use_response` to build them tersely::

        model = ScriptedModel([
            tool_use_response(("read_file", {"path": "README.md"})),
            text_response("The README says hello."),
        ])

    Every request the agent made is kept in ``requests`` for assertions.
    """

    def __init__(self, responses: Iterable[Message]) -> None:
        self._responses = list(responses)
        self.requests: list[ModelRequest] = []

    async def complete(
        self, request: ModelRequest, *, on_text: TextCallback | None = None
    ) -> Message:
        self.requests.append(request)
        if not self._responses:
            raise ScriptExhausted(
                f"scripted model has no response left for request #{len(self.requests)}"
            )
        message = self._responses.pop(0)
        if on_text is not None:
            for block in message.content:
                if block.type == "text":
                    on_text(block.text)
        return message

    @property
    def remaining(self) -> int:
        return len(self._responses)


_counter = {"id": 0}


def _next_id(prefix: str) -> str:
    _counter["id"] += 1
    return f"{prefix}_{_counter['id']:06d}"


def build_message(
    content: Sequence[dict[str, Any]],
    *,
    stop_reason: str = "end_turn",
    model: str = "scripted-model",
    input_tokens: int = 100,
    output_tokens: int = 20,
    message_id: str | None = None,
) -> Message:
    """Construct a real :class:`anthropic.types.Message` from content blocks."""
    return Message.model_validate(
        {
            "id": message_id or _next_id("msg"),
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": list(content),
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        }
    )


def text_response(text: str, **kwargs: Any) -> Message:
    """A plain assistant text message (``stop_reason`` defaults to ``end_turn``)."""
    return build_message([{"type": "text", "text": text}], **kwargs)


def tool_use_response(
    *calls: tuple[str, dict[str, Any]],
    text: str | None = None,
    stop_reason: str = "tool_use",
    **kwargs: Any,
) -> Message:
    """An assistant message that calls one or more tools (optionally with lead-in text)."""
    content: list[dict[str, Any]] = []
    if text:
        content.append({"type": "text", "text": text})
    for name, arguments in calls:
        content.append(
            {"type": "tool_use", "id": _next_id("toolu"), "name": name, "input": arguments}
        )
    return build_message(content, stop_reason=stop_reason, **kwargs)


def resolve_model(model: str | ModelClient) -> ModelClient:
    """Accept either a model id string or any :class:`ModelClient`."""
    if isinstance(model, str):
        return AnthropicModel()
    return model
