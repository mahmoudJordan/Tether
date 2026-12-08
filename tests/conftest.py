from __future__ import annotations

from pathlib import Path

import pytest
from tether import Budget, Policy, tool
from tether.policy import approve_all


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "README.md").write_text("# Demo\nhello world\n", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "app.py").write_text("print('hi')\n", encoding="utf-8")
    return root


@pytest.fixture
def add_tool():
    @tool
    def add(a: int, b: int) -> int:
        """Add two integers.

        Args:
            a: First addend.
            b: Second addend.
        """
        return a + b

    return add


@pytest.fixture
def echo_tool():
    @tool
    async def echo(text: str) -> str:
        """Echo text back.

        Args:
            text: Text to echo.
        """
        return text

    return echo


@pytest.fixture
def allow_policy() -> Policy:
    return Policy.allow_all()


@pytest.fixture
def small_budget() -> Budget:
    return Budget(max_turns=5)


@pytest.fixture
def approver():
    return approve_all
