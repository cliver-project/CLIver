# MCP in 10 minutes: connect a local server

A local stdio MCP server's tools appear to the model as `mcp__<server>__<tool>` and run through
the same agent loop as builtin and custom tools.

## Install and run

```bash
pip install "cliver-core>=0.3.7"
export DEEPSEEK_API_KEY=...
python mcp_echo.py
```

From this repository (workspace install):

```bash
uv run python samples/blog/mcp_echo/mcp_echo.py
```

Expected output: `discovered: ['mcp__echo__echo']` followed by a one-line answer that contains
`hello from MCP`.

## Test (no key, no network)

From `samples/`:

```bash
uv run pytest blog/mcp_echo -q
```

The test starts the real stdio server, discovers `mcp__echo__echo`, scripts a model tool call,
and asserts the tool result reaches the second model request. It needs no provider key.
