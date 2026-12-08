# Policies and approvals

A policy answers one question for every tool call the model requests: **allow**, **deny**,
or **ask** a human. It is evaluated *before* budget accounting and before the tool runs.

## Rules

```yaml
version: 1
default: ask
rules:
  - tool: read_file                  # 1. glob on the tool name
    action: allow
  - tool: write_file
    match:                            # 2. every entry must match an argument
      path: "src/**"                  #    glob (fnmatch) by default
    action: allow
  - tool: run_command
    match:
      command: "re:^(rm|sudo)\\b"     #    "re:" prefix → regular expression (search)
    action: deny
    reason: destructive               # 3. shown to the model and in the trace
  - tool: deploy
    match:
      dry_run: true                   # 4. non-strings compare by equality
    action: allow
  - tool: run_command
    action: ask
    max_calls: 5                      # 5. per-run cap; the 6th matching call is denied
```

Semantics:

- Rules are tested top to bottom; **the first match wins**. Put specific rules first.
- A rule with `match` only matches when *every* listed argument is present and matches.
  A missing argument means the rule is skipped.
- `default` applies when no rule matches.
- `max_calls` counts calls that *reached* the rule in this run, whether they were then
  allowed or sent for approval.

Validate and dry-run from the shell:

```bash
tether policy check policy.yaml
tether policy test policy.yaml write_file --arg path=src/app.py       # allow
tether policy test policy.yaml run_command --arg "command=rm -rf ."   # deny, exit code 1
```

## In Python

```python
from tether import Policy, Rule, Action

policy = Policy.from_yaml(Path("policy.yaml"))
policy = Policy([Rule(tool="*", action=Action.ALLOW, match={"dry_run": True})], default=Action.ASK)
Policy.allow_all(); Policy.deny_all(); Policy.ask_all()
```

`Agent` defaults to `Policy.allow_all()`. Anything that touches files, networks, or money
deserves an explicit policy.

## Approvals

`ask` hands the call to an approval handler: any `async def handler(request) -> bool`.
The default handler **denies**, so an unattended run can never silently execute a gated
tool. The CLI installs an interactive terminal prompt; `--yes` auto-approves.

```python
from tether import Agent, ApprovalRequest

async def slack_approver(request: ApprovalRequest) -> bool:
    message = await slack.post(
        channel="#agent-approvals",
        text=f"`{request.tool}` {request.arguments} in run {request.run_id} turn {request.turn}",
    )
    return await slack.wait_for_reaction(message, "white_check_mark", timeout=900)

agent = Agent(..., approval=slack_approver)
```

`ApprovalRequest` carries the tool name, the validated-later raw arguments, the matching
rule and its reason, the run id and turn. Approvals and their outcomes are recorded in the
trace (`approval.requested`, `approval.resolved`).

## Patterns

**Read freely, write narrowly, never shell out unattended**

```yaml
default: deny
rules:
  - { tool: "read_*",  action: allow }
  - { tool: list_directory, action: allow }
  - { tool: search_files, action: allow }
  - { tool: write_file, match: { path: "docs/**" }, action: allow }
  - { tool: run_command, match: { command: "pytest*" }, action: allow, max_calls: 10 }
  - { tool: run_command, action: ask }
```

**Spending caps on a payment tool**

```yaml
rules:
  - tool: refund
    match: { amount_usd: "re:^([0-9]|[1-9][0-9])(\\.\\d+)?$" }   # < 100
    action: allow
    max_calls: 3
  - tool: refund
    action: ask
```

**Staging vs production from one agent**

```python
policy = Policy.from_yaml(Path("policies") / f"{env}.yaml")
```

## What a policy is not

A policy sees what the model *asks for*. It cannot inspect what a tool *does* with an
allowed call, so it is only as good as the tools' own validation (path jails, allow-lists).
And because tool results flow back to the model unfiltered, treat them as untrusted: a
file or web page can contain instructions. The policy is the backstop that makes such an
injection harmless, provided the dangerous tools are `deny` or `ask`.
