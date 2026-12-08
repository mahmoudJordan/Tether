from __future__ import annotations

import sys
from pathlib import Path

import pytest
from tether.builtin_tools import filesystem_tools, shell_tools


def by_name(tools):
    return {t.name: t for t in tools}


async def test_read_list_search(workspace: Path):
    tools = by_name(filesystem_tools(workspace))
    assert set(tools) == {"read_file", "list_directory", "search_files", "write_file", "edit_file"}
    read = await tools["read_file"].invoke({"path": "README.md"})
    assert read.content == "1  # Demo\n2  hello world"
    ranged = await tools["read_file"].invoke({"path": "README.md", "start_line": 2, "max_lines": 1})
    assert ranged.content == "2  hello world"
    listing = await tools["list_directory"].invoke({"path": "."})
    assert "README.md" in listing.content and "src/" in listing.content
    recursive = await tools["list_directory"].invoke({"path": ".", "recursive": True})
    assert "src/app.py" in recursive.content
    found = await tools["search_files"].invoke({"pattern": "**/*.py"})
    assert found.content == "src/app.py"
    none = await tools["search_files"].invoke({"pattern": "*.rs"})
    assert none.content == "(no matches)"


async def test_write_and_edit(workspace: Path):
    tools = by_name(filesystem_tools(workspace))
    wrote = await tools["write_file"].invoke({"path": "new/notes.txt", "content": "alpha beta"})
    assert not wrote.is_error
    assert (workspace / "new" / "notes.txt").read_text() == "alpha beta"
    edited = await tools["edit_file"].invoke(
        {"path": "new/notes.txt", "old_text": "beta", "new_text": "gamma"}
    )
    assert not edited.is_error
    assert (workspace / "new" / "notes.txt").read_text() == "alpha gamma"
    ambiguous = await tools["edit_file"].invoke(
        {"path": "new/notes.txt", "old_text": "a", "new_text": "b"}
    )
    assert ambiguous.is_error and "exactly once" in ambiguous.content


async def test_read_only_mode(workspace: Path):
    tools = by_name(filesystem_tools(workspace, allow_write=False))
    assert "write_file" not in tools and "edit_file" not in tools


@pytest.mark.parametrize("path", ["../outside.txt", "/etc/passwd", "src/../../x"])
async def test_path_jail(workspace: Path, path: str):
    tools = by_name(filesystem_tools(workspace))
    result = await tools["read_file"].invoke({"path": path})
    assert result.is_error and "outside the workspace" in result.content
    result = await tools["write_file"].invoke({"path": path, "content": "x"})
    assert result.is_error and "outside the workspace" in result.content


async def test_read_errors(workspace: Path):
    tools = by_name(filesystem_tools(workspace, max_read_bytes=5))
    missing = await tools["read_file"].invoke({"path": "nope.txt"})
    assert missing.is_error and "not a file" in missing.content
    too_big = await tools["read_file"].invoke({"path": "README.md", "max_lines": 5000})
    assert too_big.is_error and "ranges" in too_big.content
    (workspace / "bin.dat").write_bytes(b"\xff\xfe\x00\x01")
    binary = await tools["read_file"].invoke({"path": "bin.dat"})
    assert binary.is_error and "not UTF-8" in binary.content
    not_dir = await tools["list_directory"].invoke({"path": "README.md"})
    assert not_dir.is_error


async def test_shell_runs_and_captures(workspace: Path):
    (run_command,) = shell_tools(workspace)
    result = await run_command.invoke(
        {"command": f"{sys.executable} -c \"print('hi'); import sys; sys.stderr.write('warn')\""}
    )
    assert not result.is_error
    assert "exit code: 0" in result.content
    assert "stdout:\nhi" in result.content
    assert "stderr:\nwarn" in result.content


async def test_shell_nonzero_exit_and_timeout(workspace: Path):
    (run_command,) = shell_tools(workspace, timeout=0.5)
    failed = await run_command.invoke({"command": f'{sys.executable} -c "raise SystemExit(3)"'})
    assert "exit code: 3" in failed.content
    slow = await run_command.invoke(
        {"command": f'{sys.executable} -c "import time; time.sleep(5)"'}
    )
    assert slow.is_error and "timed out" in slow.content
