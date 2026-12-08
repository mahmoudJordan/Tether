"""Ready-made tools: a jailed filesystem and a shell runner.

Both are factories that return lists of :class:`~tether.tools.Tool` so the same code can
serve several agents with different roots. Gate the shell (and writes) with a
:class:`~tether.policy.Policy`; the tools themselves only enforce the sandbox root.
"""

from tether.builtin_tools.filesystem import filesystem_tools
from tether.builtin_tools.shell import shell_tools

__all__ = ["filesystem_tools", "shell_tools"]
