from __future__ import annotations

from pathlib import Path

import pytest
from tether import Action, Policy, PolicyError, Rule
from tether.policy import ApprovalRequest, PolicyState, approve_all, deny_all

YAML = """
version: 1
default: ask
rules:
  - tool: read_file
    action: allow
  - tool: write_file
    match: { path: "src/**" }
    action: allow
  - tool: write_file
    action: deny
    reason: writes outside src
  - tool: run_command
    match: { command: "re:^rm\\\\s+-rf" }
    action: deny
    reason: destructive
  - tool: run_command
    match: { command: "git *" }
    action: allow
    max_calls: 2
  - tool: "search_*"
    action: allow
"""


@pytest.fixture
def policy() -> Policy:
    return Policy.from_yaml(YAML)


def test_first_match_wins(policy: Policy):
    assert policy.evaluate("read_file", {"path": "x"}).action is Action.ALLOW
    assert policy.evaluate("write_file", {"path": "src/a/b.py"}).action is Action.ALLOW
    denied = policy.evaluate("write_file", {"path": "etc/passwd"})
    assert denied.action is Action.DENY
    assert denied.reason == "writes outside src"


def test_regex_and_glob_matching(policy: Policy):
    assert policy.evaluate("run_command", {"command": "rm -rf /"}).action is Action.DENY
    assert policy.evaluate("run_command", {"command": "git status"}).action is Action.ALLOW
    assert policy.evaluate("run_command", {"command": "curl evil"}).action is Action.ASK


def test_tool_name_glob(policy: Policy):
    assert policy.evaluate("search_files", {}).action is Action.ALLOW
    decision = policy.evaluate("unknown_tool", {})
    assert decision.action is Action.ASK
    assert decision.rule is None


def test_missing_argument_does_not_match(policy: Policy):
    # rule requires `path`; without it the rule is skipped and the deny rule applies
    assert policy.evaluate("write_file", {}).action is Action.DENY


def test_max_calls_counts_per_state(policy: Policy):
    state = PolicyState()
    assert policy.evaluate("run_command", {"command": "git a"}, state).action is Action.ALLOW
    assert policy.evaluate("run_command", {"command": "git b"}, state).action is Action.ALLOW
    third = policy.evaluate("run_command", {"command": "git c"}, state)
    assert third.action is Action.DENY
    assert "limit reached" in (third.reason or "")
    # a fresh run starts over
    assert (
        policy.evaluate("run_command", {"command": "git a"}, PolicyState()).action is Action.ALLOW
    )


def test_non_string_equality_match():
    policy = Policy([Rule(tool="t", action=Action.ALLOW, match={"n": 3})], default=Action.DENY)
    assert policy.evaluate("t", {"n": 3}).allowed
    assert not policy.evaluate("t", {"n": "3"}).allowed


def test_round_trip_to_dict(policy: Policy):
    again = Policy.from_dict(policy.to_dict())
    assert again.to_dict() == policy.to_dict()


def test_from_yaml_path(tmp_path: Path):
    path = tmp_path / "p.yaml"
    path.write_text("default: deny\n", encoding="utf-8")
    assert Policy.from_yaml(path).default is Action.DENY
    assert Policy.from_yaml("").default is Action.ASK


@pytest.mark.parametrize(
    "text, message",
    [
        ("version: 2", "unsupported policy version"),
        ("default: maybe", "invalid action"),
        ("rules: 5", "'rules' must be a list"),
        ("rules:\n  - 5", "must be a mapping"),
        ("rules:\n  - tool: x", "needs both"),
        ("rules:\n  - tool: x\n    action: allow\n    bogus: 1", "unknown keys"),
        ("rules:\n  - tool: x\n    action: allow\n    match: 3", "'match' must be a mapping"),
        ("rules:\n  - tool: x\n    action: allow\n    max_calls: -1", "max_calls"),
        ("rules:\n  - tool: x\n    action: allow\n    match: {a: 're:['}", "invalid regex"),
        ("- not a mapping", "must be a mapping"),
        ("a: [", "invalid YAML"),
    ],
)
def test_invalid_policies(text: str, message: str):
    with pytest.raises(PolicyError, match=message):
        Policy.from_yaml(text)


def test_empty_tool_pattern_rejected():
    with pytest.raises(PolicyError):
        Rule(tool="", action=Action.ALLOW)


def test_factories():
    assert Policy.allow_all().evaluate("x", {}).allowed
    assert Policy.deny_all().evaluate("x", {}).action is Action.DENY
    assert Policy.ask_all().evaluate("x", {}).action is Action.ASK


async def test_default_approvers():
    request = ApprovalRequest("t", {}, None, None, "run", 1)
    assert await approve_all(request) is True
    assert await deny_all(request) is False
