---
title: "MCP in 10 minutes: connect a local server"
description: "A local stdio MCP server's tools show up as mcp__<server>__<tool> and run through the same agent loop as your own tools."
pubDate: 2026-12-01
tags:
  - MCP
  - Tools
  - AgentCore
issue: 9
draft: false
author: Lin Gao
series: Field Notes
---

An MCP server is a separate process that offers tools over a protocol. The point for an agent
is that those tools should not feel separate: same loop, same tool results, same events. For a
local stdio server, the setup is one command, one client, and one shutdown call.

## The server

The official Python SDK ships a server class; this one exposes a single `echo` tool:

```python title="echo_server.py" file="samples/blog/mcp_echo/echo_server.py" region="server"
```

`server.run()` defaults to stdio: the server speaks the protocol over its standard input and
output. `readOnlyHint=True` is an MCP annotation, a hint that the tool does not change anything;
`cliver-core` maps it to the SAFE permission category.

## The client

Point `MCPClient` at that command:

```python title="mcp_echo.py" file="samples/blog/mcp_echo/mcp_echo.py" region="client"
```

The config is explicit: `transport` is required, and stdio takes a `command` plus `args`.
Nothing starts yet. `MCPClient` stays idle until `start()`, which connects to each configured
server and discovers its tools.

## The agent

```python title="mcp_echo.py" file="samples/blog/mcp_echo/mcp_echo.py" region="agent"
```

There are no builtin tools here. The agent's advertised toolset is whatever the server exposes.
`AgentCore` also starts the client lazily before gathering tools, so a normal `chat()` works
even without the explicit `start()` — the sample calls it anyway to print what was discovered.

That discovery is where the naming contract shows up: the server is named `echo`, the tool is
named `echo`, and the model sees `mcp__echo__echo`. The prefix is how the agent routes the call
back to the MCP client; it is not a name you register anywhere.

## The run

```python title="mcp_echo.py" file="samples/blog/mcp_echo/mcp_echo.py" region="run"
```

```text
discovered: ['mcp__echo__echo']
The echo tool returned exactly: **hello from MCP**
```

The first line is discovery before the model is involved. The second is the model's answer after
calling the tool — the echo came back through the normal tool-result path.

## Why it works

- **One loop.** MCP tools become `CLIverTool` objects with `origin="mcp"`; AgentCore dispatches
  them through the client instead of the local registry. Everything else — permission categories,
  tool events, tool results — is the same path as a `@tool` function.
- **Ephemeral stdio sessions.** By default each tool call opens a session, which means a stdio
  server is started as a subprocess per call. The echo server is stateless, so that is fine. If
  your server keeps state or is expensive to start, use the HTTP transport with a session pool
  (next post).
- **You own the lifecycle.** `AgentCore` does not close the MCP client. Call `client.close()`
  when the work is done; it is idempotent and drains every server.

The sample's test is the offline check: it starts the real server, scripts the model's tool call,
and asserts the echo reaches the second model request. No provider key, no network:

```bash
cd samples && uv run pytest blog/mcp_echo -q
```

```text
1 passed in 0.70s
```

## In the CLI

The `cliver` CLI reads the same server from its JSON config — no library code:

```json
{
  "mcp": {
    "servers": {
      "echo": {
        "transport": "stdio",
        "command": "python3",
        "args": ["samples/blog/mcp_echo/echo_server.py"]
      }
    }
  }
}
```

Point `command` at the interpreter that has `cliver-core` installed. Then
`cliver "Use the echo tool to repeat 'hello from MCP'."` sees `mcp__echo__echo` like any other
tool. The CLI is on PyPI as `cliver`. Because the server declares `readOnlyHint`, the tool is
SAFE and a non-interactive run does not prompt for it.

Next: [MCP](../../core-concepts/mcp/) covers discovery, tool naming, `mcp_servers` filtering,
and session pooling for streamable HTTP.
