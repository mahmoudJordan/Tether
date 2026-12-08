# Security

Tether sits between a language model and tools that can read files, write files, and
run commands. Please report vulnerabilities privately through GitHub's
"Report a vulnerability" button on the repository's Security tab rather than a public
issue. You will get an acknowledgement within a few days.

## Threat model in one paragraph

Model output is untrusted. Tool arguments are validated against their schema, filesystem
paths are confined to the workspace root after resolving symlinks, and every call passes
through the policy before it runs. Tool *results* are also untrusted: content read from a
file or the web can contain instructions aimed at the model (prompt injection). Tether
never interprets tool results itself, but your policy should assume the model may be
talked into requesting a harmful call and gate the dangerous tools with `deny` or `ask`.
