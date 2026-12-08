# Writing tools

A tool is a typed Python function with a docstring.

```python
from tether import tool, ToolError

@tool
def lookup_ticket(ticket_id: str, include_comments: bool = False) -> dict:
    """Fetch a support ticket by id.

    Args:
        ticket_id: The ticket id, e.g. "T-1042".
        include_comments: Also return the comment thread.
    """
    ticket = db.get(ticket_id)
    if ticket is None:
        raise ToolError(f"no ticket {ticket_id!r}")   # the model sees this and can recover
    return ticket.as_dict(comments=include_comments)
```

## What Tether derives

| From | To |
|---|---|
| Function name | tool `name` (override with `@tool(name=...)`) |
| First docstring paragraph(s) | tool `description` |
| `Args:` section | per-parameter `description` in the schema |
| Type hints | JSON schema (`int`, `str`, `bool`, `float`, `list[...]`, `dict`, `Literal`, `Optional`, enums, pydantic models, nested dataclasses: anything pydantic can handle) |
| Default values | optional parameters with `default` |

The schema always has `additionalProperties: false`. With `@tool(strict=True)` every
property is marked required and the API guarantees schema-valid input.

## Execution

- **Sync functions** run in a worker thread (`asyncio.to_thread`) so they never block the
  loop; **async functions** are awaited directly. Parallel tool calls from one model turn
  run concurrently.
- **Input validation** happens before your function runs. Invalid input becomes an
  `is_error` result containing `INVALID_INPUT` and the received arguments.
- **Return values**: `str` as-is, `None` as empty, pydantic models as JSON, anything else
  through `json.dumps(default=str)`.
- **Exceptions**: `ToolError` is reported verbatim; any other exception is reported as
  `ExceptionType: message`. Neither aborts the run.
- **Output cap**: results longer than `max_result_chars` (default 50,000) are truncated with
  an explicit marker, protecting the context window.

## Tips

- Describe *when* to use a tool, not just what it does. Claude reads the description.
- Prefer a few flexible tools over many narrow ones; keep the tool list and order stable
  between requests so the prompt cache stays warm.
- Return concise, structured text. A tool that dumps 30,000 characters costs tokens on every
  later turn.
- Paths, ids, and commands are untrusted model output. Validate them in the tool (see
  `tether/builtin_tools/filesystem.py` for a path jail) and gate them with a policy.
- Group related tools in a factory function so one codebase can serve agents with different
  roots or permissions:

```python
def github_tools(repo: str, token: str) -> list[Tool]:
    @tool
    def list_issues(state: str = "open") -> list[dict]:
        """List issues in the repository."""
        ...
    return [list_issues]
```

## Built-in tools

`filesystem_tools(root, allow_write=True)` returns `read_file`, `list_directory`,
`search_files`, and, unless `allow_write=False`, `write_file` and `edit_file`. All paths are
resolved and confined to `root`.

`shell_tools(cwd, timeout=60)` returns `run_command`, which runs through the system shell
with a hard timeout and an output cap. It does not restrict commands; your policy should.
