"""Policy-gated tool calls.

A :class:`Policy` decides, for every tool call the model requests, whether to **allow**
it, **deny** it, or **ask** a human first. Rules are evaluated top to bottom and the
first match wins, like a firewall. Rules can match on the tool name and on the
*arguments* the model supplied, so "reads anywhere, writes only under ``src/``,
never ``rm -rf``" is a five-line YAML file::

    version: 1
    default: ask
    rules:
      - tool: read_file
        action: allow
      - tool: write_file
        match: { path: "src/**" }
        action: allow
      - tool: run_command
        match: { command: "re:^rm\\\\s+-rf" }
        action: deny
        reason: destructive command

Patterns are shell globs by default (``fnmatch``); prefix with ``re:`` for a regular
expression. Non-string arguments are compared for equality.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

from tether.errors import PolicyError


class Action(str, Enum):
    """What a rule tells the agent to do with a matching tool call."""

    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """Everything a human (or an automated approver) needs to decide on an ``ask``."""

    tool: str
    arguments: Mapping[str, Any]
    reason: str | None
    rule: Rule | None
    run_id: str
    turn: int


ApprovalHandler = Callable[[ApprovalRequest], Awaitable[bool]]


async def deny_all(_: ApprovalRequest) -> bool:
    """Approval handler that declines everything (safe default for unattended runs)."""
    return False


async def approve_all(_: ApprovalRequest) -> bool:
    """Approval handler that accepts everything (useful in tests and trusted sandboxes)."""
    return True


def _compile(pattern: Any) -> Callable[[Any], bool]:
    if isinstance(pattern, str):
        if pattern.startswith("re:"):
            regex = re.compile(pattern[3:])
            return lambda value: isinstance(value, str) and regex.search(value) is not None
        return lambda value: isinstance(value, str) and fnmatch.fnmatchcase(value, pattern)
    return lambda value: value == pattern


@dataclass(frozen=True, slots=True)
class Rule:
    """One policy rule. Matches when the tool name glob and every ``match`` entry match."""

    tool: str
    action: Action
    match: Mapping[str, Any] = field(default_factory=dict)
    reason: str | None = None
    max_calls: int | None = None
    _matchers: tuple[tuple[str, Callable[[Any], bool]], ...] = field(
        default=(), repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not self.tool:
            raise PolicyError("rule needs a non-empty 'tool' pattern")
        matchers = tuple((key, _compile(value)) for key, value in self.match.items())
        object.__setattr__(self, "_matchers", matchers)

    def matches(self, tool: str, arguments: Mapping[str, Any]) -> bool:
        if not fnmatch.fnmatchcase(tool, self.tool):
            return False
        for key, matcher in self._matchers:
            if key not in arguments or not matcher(arguments[key]):
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"tool": self.tool, "action": self.action.value}
        if self.match:
            data["match"] = dict(self.match)
        if self.reason:
            data["reason"] = self.reason
        if self.max_calls is not None:
            data["max_calls"] = self.max_calls
        return data


@dataclass(frozen=True, slots=True)
class Decision:
    """Outcome of evaluating one tool call against the policy."""

    action: Action
    rule: Rule | None
    reason: str | None

    @property
    def allowed(self) -> bool:
        return self.action is Action.ALLOW

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "rule": self.rule.to_dict() if self.rule else None,
            "reason": self.reason,
        }


class Policy:
    """An ordered rule list with a default action.

    Call :meth:`evaluate` for each requested tool call. Instances are safe to reuse
    across runs: per-run call counters live in :class:`PolicyState`.
    """

    def __init__(self, rules: Iterable[Rule] = (), default: Action = Action.ASK) -> None:
        self.rules: tuple[Rule, ...] = tuple(rules)
        self.default = default

    @classmethod
    def allow_all(cls) -> Policy:
        return cls(default=Action.ALLOW)

    @classmethod
    def deny_all(cls) -> Policy:
        return cls(default=Action.DENY)

    @classmethod
    def ask_all(cls) -> Policy:
        return cls(default=Action.ASK)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Policy:
        if not isinstance(data, Mapping):
            raise PolicyError("policy must be a mapping")
        version = data.get("version", 1)
        if version != 1:
            raise PolicyError(f"unsupported policy version {version!r} (expected 1)")
        default = _parse_action(data.get("default", "ask"), context="default")
        raw_rules = data.get("rules", []) or []
        if not isinstance(raw_rules, list):
            raise PolicyError("'rules' must be a list")
        rules: list[Rule] = []
        for index, raw in enumerate(raw_rules):
            if not isinstance(raw, Mapping):
                raise PolicyError(f"rule #{index + 1} must be a mapping")
            unknown = set(raw) - {"tool", "action", "match", "reason", "max_calls"}
            if unknown:
                raise PolicyError(f"rule #{index + 1} has unknown keys: {sorted(unknown)}")
            if "tool" not in raw or "action" not in raw:
                raise PolicyError(f"rule #{index + 1} needs both 'tool' and 'action'")
            match = raw.get("match") or {}
            if not isinstance(match, Mapping):
                raise PolicyError(f"rule #{index + 1}: 'match' must be a mapping")
            max_calls = raw.get("max_calls")
            if max_calls is not None and (not isinstance(max_calls, int) or max_calls < 0):
                raise PolicyError(f"rule #{index + 1}: 'max_calls' must be a non-negative int")
            try:
                for pattern in match.values():
                    _compile(pattern)
            except re.error as exc:
                raise PolicyError(f"rule #{index + 1}: invalid regex: {exc}") from exc
            rules.append(
                Rule(
                    tool=str(raw["tool"]),
                    action=_parse_action(raw["action"], context=f"rule #{index + 1}"),
                    match=dict(match),
                    reason=raw.get("reason"),
                    max_calls=max_calls,
                )
            )
        return cls(rules, default=default)

    @classmethod
    def from_yaml(cls, source: str | Path) -> Policy:
        """Load a policy from a YAML string or a path to a YAML file."""
        text = source.read_text(encoding="utf-8") if isinstance(source, Path) else source
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise PolicyError(f"invalid YAML: {exc}") from exc
        if data is None:
            data = {}
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "default": self.default.value,
            "rules": [rule.to_dict() for rule in self.rules],
        }

    def evaluate(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        state: PolicyState | None = None,
    ) -> Decision:
        """Return the first matching rule's decision, or the default."""
        for rule in self.rules:
            if not rule.matches(tool, arguments):
                continue
            if rule.max_calls is not None and state is not None:
                used = state.count(rule)
                if used >= rule.max_calls:
                    return Decision(
                        Action.DENY,
                        rule,
                        f"rule limit reached: {rule.max_calls} call(s) allowed for {rule.tool!r}",
                    )
                state.increment(rule)
            return Decision(rule.action, rule, rule.reason)
        return Decision(self.default, None, "no rule matched; policy default applied")


class PolicyState:
    """Per-run counters backing ``max_calls`` rules."""

    def __init__(self) -> None:
        self._counts: dict[int, int] = {}

    def count(self, rule: Rule) -> int:
        return self._counts.get(id(rule), 0)

    def increment(self, rule: Rule) -> None:
        self._counts[id(rule)] = self.count(rule) + 1


def _parse_action(value: Any, *, context: str) -> Action:
    try:
        return Action(str(value).lower())
    except ValueError as exc:
        raise PolicyError(
            f"{context}: invalid action {value!r} (expected allow, deny, or ask)"
        ) from exc
