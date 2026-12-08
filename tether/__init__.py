"""Tether: a production-grade harness for Claude agents.

Typed tools, policy-gated tool calls, hard cost budgets, and record/replay traces.

Quick start::

    from tether import Agent, Budget, Policy, tool

    @tool
    def add(a: int, b: int) -> int:
        \"\"\"Add two integers.\"\"\"
        return a + b

    agent = Agent(
        system="You are a careful assistant.",
        tools=[add],
        policy=Policy.allow_all(),
        budget=Budget(max_cost_usd=0.50, max_turns=10),
    )
    result = agent.run_sync("What is 2 + 3?")
    print(result.text, result.usage.cost_usd)
"""

from tether.agent import Agent, RunResult
from tether.budget import Budget, BudgetTracker, UsageTotals
from tether.context import ClearOldToolResults
from tether.errors import (
    BudgetExceeded,
    CassetteMiss,
    PolicyError,
    ReplayError,
    TetherError,
    ToolDefinitionError,
    ToolError,
)
from tether.models import (
    AnthropicModel,
    ModelClient,
    ModelRequest,
    ScriptedModel,
    text_response,
    tool_use_response,
)
from tether.policy import (
    Action,
    ApprovalHandler,
    ApprovalRequest,
    Decision,
    Policy,
    Rule,
    approve_all,
    deny_all,
)
from tether.replay import Cassette, RecordingModel, ReplayModel
from tether.tools import Tool, ToolRegistry, ToolResult, tool
from tether.tracing import JsonlSink, Trace, TraceEvent, Tracer, diff_traces

__version__ = "0.1.0"

__all__ = [
    "Action",
    "Agent",
    "AnthropicModel",
    "ApprovalHandler",
    "ApprovalRequest",
    "Budget",
    "BudgetExceeded",
    "BudgetTracker",
    "Cassette",
    "CassetteMiss",
    "ClearOldToolResults",
    "Decision",
    "JsonlSink",
    "ModelClient",
    "ModelRequest",
    "Policy",
    "PolicyError",
    "RecordingModel",
    "ReplayError",
    "ReplayModel",
    "Rule",
    "RunResult",
    "ScriptedModel",
    "TetherError",
    "Tool",
    "ToolDefinitionError",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "Trace",
    "TraceEvent",
    "Tracer",
    "UsageTotals",
    "__version__",
    "approve_all",
    "deny_all",
    "diff_traces",
    "text_response",
    "tool",
    "tool_use_response",
]
