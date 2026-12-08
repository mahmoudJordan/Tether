"""A shell runner with a timeout and output cap. Gate it with a policy."""

from __future__ import annotations

import asyncio
from pathlib import Path

from tether.errors import ToolError
from tether.tools import Tool, tool, truncate


def shell_tools(
    cwd: str | Path,
    *,
    timeout: float = 60.0,
    max_output_chars: int = 20_000,
) -> list[Tool]:
    """Build a ``run_command`` tool that executes in ``cwd`` with a hard timeout.

    The command runs through the system shell with the current environment. Nothing here
    restricts *what* runs; use a :class:`~tether.policy.Policy` rule such as
    ``match: {command: "re:^(rm|sudo|curl)\\\\b"}`` with ``action: deny`` and set the
    default for this tool to ``ask``.
    """
    workdir = Path(cwd).resolve()

    @tool
    async def run_command(command: str) -> str:
        """Run a shell command in the workspace and return its exit code and output.

        Args:
            command: The command line to execute.
        """
        process = await asyncio.create_subprocess_shell(
            command,
            cwd=str(workdir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            process.kill()
            await process.wait()
            raise ToolError(f"command timed out after {timeout:g}s: {command!r}") from exc
        out = stdout.decode("utf-8", errors="replace")
        err = stderr.decode("utf-8", errors="replace")
        parts = [f"exit code: {process.returncode}"]
        if out.strip():
            parts.append(f"stdout:\n{out.rstrip()}")
        if err.strip():
            parts.append(f"stderr:\n{err.rstrip()}")
        return truncate("\n".join(parts), max_output_chars)

    return [run_command]
