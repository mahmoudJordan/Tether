"""Filesystem tools confined to a workspace root.

Every path the model supplies is resolved (symlinks included) and rejected unless it
stays inside the root. Paths are untrusted model output; the schema cannot check that,
so the tool must.
"""

from __future__ import annotations

from pathlib import Path

from tether.errors import ToolError
from tether.tools import Tool, tool

_DEFAULT_MAX_READ = 200_000
_MAX_LIST = 500


def _jail(root: Path, user_path: str) -> Path:
    candidate = (
        (root / user_path).resolve()
        if not Path(user_path).is_absolute()
        else Path(user_path).resolve()
    )
    if candidate != root and root not in candidate.parents:
        raise ToolError(f"path {user_path!r} is outside the workspace root")
    return candidate


def filesystem_tools(
    root: str | Path,
    *,
    allow_write: bool = True,
    max_read_bytes: int = _DEFAULT_MAX_READ,
) -> list[Tool]:
    """Build read/list/search (and optionally write/edit) tools rooted at ``root``.

    Args:
        root: Directory the agent may see. Created if it does not exist.
        allow_write: Include ``write_file`` and ``edit_file``.
        max_read_bytes: ``read_file`` refuses larger files unless given an explicit range.
    """
    base = Path(root).resolve()
    base.mkdir(parents=True, exist_ok=True)

    @tool
    def read_file(path: str, start_line: int = 1, max_lines: int = 2000) -> str:
        """Read a UTF-8 text file inside the workspace, with line numbers.

        Args:
            path: File path relative to the workspace root.
            start_line: First line to return (1-based).
            max_lines: Maximum number of lines to return.
        """
        target = _jail(base, path)
        if not target.is_file():
            raise ToolError(f"{path!r} is not a file")
        if target.stat().st_size > max_read_bytes and max_lines > 2000:
            raise ToolError(
                f"{path!r} is {target.stat().st_size} bytes; read it in ranges with max_lines"
            )
        try:
            lines = target.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError as exc:
            raise ToolError(f"{path!r} is not UTF-8 text") from exc
        start = max(start_line, 1)
        chunk = lines[start - 1 : start - 1 + max(max_lines, 0)]
        width = len(str(start + len(chunk)))
        body = "\n".join(f"{start + i:>{width}}  {line}" for i, line in enumerate(chunk))
        if start - 1 + len(chunk) < len(lines):
            body += f"\n... ({len(lines) - (start - 1 + len(chunk))} more lines)"
        return body or "(empty file)"

    @tool
    def list_directory(path: str = ".", recursive: bool = False) -> str:
        """List files and folders inside the workspace.

        Args:
            path: Directory path relative to the workspace root.
            recursive: Walk sub-directories too (capped at 500 entries).
        """
        target = _jail(base, path)
        if not target.is_dir():
            raise ToolError(f"{path!r} is not a directory")
        entries = sorted(target.rglob("*") if recursive else target.iterdir())
        lines = []
        for entry in entries[:_MAX_LIST]:
            rel = entry.relative_to(base).as_posix()
            lines.append(f"{rel}/" if entry.is_dir() else f"{rel} ({entry.stat().st_size} B)")
        if len(entries) > _MAX_LIST:
            lines.append(f"... {len(entries) - _MAX_LIST} more entries")
        return "\n".join(lines) or "(empty directory)"

    @tool
    def search_files(pattern: str, path: str = ".") -> str:
        """Find files by glob pattern, e.g. "**/*.py" or "src/*.md".

        Args:
            pattern: Glob pattern relative to ``path``.
            path: Directory to search from, relative to the workspace root.
        """
        target = _jail(base, path)
        matches = sorted(p for p in target.glob(pattern) if p.is_file())
        shown = [p.relative_to(base).as_posix() for p in matches[:_MAX_LIST]]
        if len(matches) > _MAX_LIST:
            shown.append(f"... {len(matches) - _MAX_LIST} more matches")
        return "\n".join(shown) or "(no matches)"

    tools: list[Tool] = [read_file, list_directory, search_files]

    if allow_write:

        @tool
        def write_file(path: str, content: str) -> str:
            """Create or overwrite a UTF-8 text file inside the workspace.

            Args:
                path: File path relative to the workspace root; parent folders are created.
                content: Full new file contents.
            """
            target = _jail(base, path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return f"wrote {len(content.encode('utf-8'))} bytes to {path}"

        @tool
        def edit_file(path: str, old_text: str, new_text: str) -> str:
            """Replace one exact occurrence of ``old_text`` with ``new_text`` in a file.

            Args:
                path: File path relative to the workspace root.
                old_text: Text to find; it must occur exactly once.
                new_text: Replacement text.
            """
            target = _jail(base, path)
            if not target.is_file():
                raise ToolError(f"{path!r} is not a file")
            original = target.read_text(encoding="utf-8")
            count = original.count(old_text)
            if count != 1:
                raise ToolError(
                    f"old_text occurs {count} times in {path!r}; it must occur exactly once"
                )
            target.write_text(original.replace(old_text, new_text, 1), encoding="utf-8")
            return f"edited {path}"

        tools.extend([write_file, edit_file])

    return tools
