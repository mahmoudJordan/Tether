"""Client-side context management.

Long agent runs accumulate large tool results (file contents, command output) that the
model rarely needs again once it has acted on them. :class:`ClearOldToolResults`
replaces the bodies of old tool results with a short placeholder, keeping the most
recent ones intact. It is the client-side cousin of the API's context editing feature.

Trade-offs, so you can decide deliberately:

* Editing history invalidates the prompt cache from the edited point onward.
* Models that enforce an append-only history check on replayed thinking blocks
  (Claude Fable 5.2 and later) may reject edited transcripts. Keep this disabled
  there, or use the server-side ``context_management`` edits instead.

Pruning is therefore **off by default**; opt in via ``Agent(context=...)``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Protocol


class ContextStrategy(Protocol):
    """Rewrites the message list between turns; returns (new_messages, changed_blocks)."""

    def prune(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]: ...


@dataclass(slots=True)
class ClearOldToolResults:
    """Blank out tool results older than the last ``keep_last`` tool-result turns.

    Attributes:
        keep_last: How many of the most recent tool-result messages to leave untouched.
        min_chars: Only results longer than this are cleared (tiny ones cost nothing).
        placeholder: Text that replaces a cleared result.
    """

    keep_last: int = 3
    min_chars: int = 500
    placeholder: str = "[tool result cleared to save context]"

    def prune(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        result_turns = [
            index
            for index, message in enumerate(messages)
            if message.get("role") == "user" and _has_tool_results(message)
        ]
        candidates = result_turns[: max(0, len(result_turns) - self.keep_last)]
        if not candidates:
            return messages, 0
        new_messages = list(messages)
        cleared = 0
        for index in candidates:
            message = copy.deepcopy(messages[index])
            for block in message["content"]:
                if block.get("type") != "tool_result":
                    continue
                content = block.get("content")
                if not isinstance(content, str) or content == self.placeholder:
                    continue
                if len(content) > self.min_chars:
                    block["content"] = self.placeholder
                    cleared += 1
            new_messages[index] = message
        if cleared == 0:
            return messages, 0
        return new_messages, cleared


def _has_tool_results(message: dict[str, Any]) -> bool:
    content = message.get("content")
    return isinstance(content, list) and any(
        isinstance(block, dict) and block.get("type") == "tool_result" for block in content
    )
