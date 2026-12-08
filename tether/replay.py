"""Record and replay model responses: VCR for agents.

Wrap any :class:`~tether.models.ModelClient` in a :class:`RecordingModel` to capture
every request/response pair into a :class:`Cassette`. Later, hand the same cassette to
a :class:`ReplayModel` and the whole run (tool calls included) re-executes
deterministically with no network, no API key, and no cost. That turns an agent run
into a regression test you can commit next to the code.

Cassettes are JSON. Each interaction stores the full request (minus credentials, which
never enter a request body) and the full response, so a cassette doubles as a readable
record of exactly what the model saw and said.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from anthropic.types import Message

from tether.errors import CassetteMiss, ReplayError
from tether.models import ModelClient, ModelRequest, TextCallback

CASSETTE_FORMAT_VERSION = 1
MatchMode = Literal["fingerprint", "sequence"]


@dataclass(slots=True)
class Interaction:
    """One recorded request/response pair."""

    fingerprint: str
    request: dict[str, Any]
    response: dict[str, Any]
    recorded_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fingerprint": self.fingerprint,
            "recorded_at": self.recorded_at,
            "request": self.request,
            "response": self.response,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Interaction:
        try:
            return cls(
                fingerprint=str(raw["fingerprint"]),
                request=dict(raw["request"]),
                response=dict(raw["response"]),
                recorded_at=float(raw.get("recorded_at", 0.0)),
            )
        except (KeyError, TypeError) as exc:
            raise ReplayError(f"malformed interaction: {exc}") from exc

    def message(self) -> Message:
        return Message.model_validate(self.response)


class Cassette:
    """An ordered list of interactions, optionally bound to a file."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self.interactions: list[Interaction] = []
        self.created_at = time.time()

    def __len__(self) -> int:
        return len(self.interactions)

    @classmethod
    def load(cls, path: str | Path) -> Cassette:
        target = Path(path)
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ReplayError(f"{target}: invalid JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise ReplayError(f"{target}: cassette must be a JSON object")
        version = raw.get("version")
        if version != CASSETTE_FORMAT_VERSION:
            raise ReplayError(
                f"{target}: cassette version {version!r} not supported "
                f"(expected {CASSETTE_FORMAT_VERSION})"
            )
        cassette = cls(target)
        cassette.created_at = float(raw.get("created_at", 0.0))
        cassette.interactions = [
            Interaction.from_dict(item) for item in raw.get("interactions", [])
        ]
        return cassette

    @classmethod
    def load_or_new(cls, path: str | Path) -> Cassette:
        target = Path(path)
        return cls.load(target) if target.exists() else cls(target)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": CASSETTE_FORMAT_VERSION,
            "created_at": self.created_at,
            "interactions": [item.to_dict() for item in self.interactions],
        }

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ReplayError("cassette has no path; pass one to save()")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")
        self.path = target
        return target

    def record(self, request: ModelRequest, message: Message) -> Interaction:
        interaction = Interaction(
            fingerprint=request.fingerprint(),
            request=json.loads(json.dumps(request.to_kwargs(), default=str)),
            response=message.model_dump(mode="json"),
        )
        self.interactions.append(interaction)
        return interaction

    def find(
        self, fingerprint: str, *, skip: set[int] | None = None
    ) -> tuple[int, Interaction] | None:
        for index, item in enumerate(self.interactions):
            if skip and index in skip:
                continue
            if item.fingerprint == fingerprint:
                return index, item
        return None


class RecordingModel:
    """Pass-through client that appends every exchange to a cassette.

    If the cassette has a path, it is saved after every interaction so a crash midway
    still leaves a usable recording.
    """

    def __init__(self, inner: ModelClient, cassette: Cassette) -> None:
        self.inner = inner
        self.cassette = cassette

    async def complete(
        self, request: ModelRequest, *, on_text: TextCallback | None = None
    ) -> Message:
        message = await self.inner.complete(request, on_text=on_text)
        self.cassette.record(request, message)
        if self.cassette.path is not None:
            self.cassette.save()
        return message


class ReplayModel:
    """Serves responses from a cassette instead of calling a model.

    Args:
        cassette: The recording to play back.
        mode: ``"fingerprint"`` (default) matches each request by its exact hash and
            fails loudly on any divergence: the right choice for regression tests.
            ``"sequence"`` returns interactions in recorded order regardless of
            content, which is lenient to prompt tweaks but can mask real changes.
        fallback: Optional live client to call on a miss (the result is appended to the
            cassette, giving "record new, replay old" semantics).
    """

    def __init__(
        self,
        cassette: Cassette,
        *,
        mode: MatchMode = "fingerprint",
        fallback: ModelClient | None = None,
    ) -> None:
        if mode not in ("fingerprint", "sequence"):
            raise ReplayError(f"unknown replay mode {mode!r}")
        self.cassette = cassette
        self.mode: MatchMode = mode
        self.fallback = fallback
        self._cursor = 0
        self._used: set[int] = set()
        self.misses = 0

    async def complete(
        self, request: ModelRequest, *, on_text: TextCallback | None = None
    ) -> Message:
        interaction = self._lookup(request)
        if interaction is None:
            self.misses += 1
            if self.fallback is None:
                raise CassetteMiss(self._miss_message(request))
            message = await self.fallback.complete(request, on_text=on_text)
            self.cassette.record(request, message)
            if self.cassette.path is not None:
                self.cassette.save()
            return message
        message = interaction.message()
        if on_text is not None:
            for block in message.content:
                if block.type == "text":
                    on_text(block.text)
        return message

    def _lookup(self, request: ModelRequest) -> Interaction | None:
        if self.mode == "sequence":
            if self._cursor >= len(self.cassette.interactions):
                return None
            item = self.cassette.interactions[self._cursor]
            self._cursor += 1
            return item
        found = self.cassette.find(request.fingerprint(), skip=self._used)
        if found is None:
            return None
        index, item = found
        self._used.add(index)
        return item

    def _miss_message(self, request: ModelRequest) -> str:
        where = f"cassette {self.cassette.path}" if self.cassette.path else "in-memory cassette"
        return (
            f"no recorded response in {where} for request with {len(request.messages)} "
            f"message(s) to {request.model!r} (fingerprint {request.fingerprint()[:12]}). "
            "The prompt, tools, or an earlier tool result changed since recording. "
            "Re-record, or use mode='sequence' for lenient matching."
        )
