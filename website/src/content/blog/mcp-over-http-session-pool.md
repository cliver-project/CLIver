---
title: "MCP over HTTP without leaking sessions"
description: "A streamable-http MCP server can keep a bounded pool of sessions — two concurrent calls, a third that waits, and a close() that drains them."
pubDate: 2026-12-07
tags:
  - MCP
  - Concurrency
  - AgentCore
issue: 10
draft: false
author: Lin Gao
series: Field Notes
---

The stdio server from the previous post starts a subprocess for every tool call. That is fine
for an echo tool, but over HTTP a session is a handshake and a kept-open connection; opening one
per call throws away the thing HTTP is good at. A session pool reuses connections and puts a
number on concurrency.

The interesting part is not the pool size. It is what happens at the edges: a call that arrives
when every session is busy, and a `close()` that must not leave sessions behind.

## The server

The same echo idea, over streamable HTTP, with a deliberately slow tool:

```python title="echo_server.py" file="samples/blog/mcp_pool/echo_server.py" region="server"
```

`slow_echo` returns its start order and timestamps, so the client can see when calls overlap.
`server.run(transport="streamable-http", port=...)` serves it at `/mcp`.

## The client

```python title="mcp_pool.py" file="samples/blog/mcp_pool/mcp_pool.py" region="client"
```

`session_pool_size=2` is the pool's cap: at most two tool calls run at once. The pool opens
sessions lazily and reuses idle ones; it is supported only for `streamable-http`. A stdio entry
with `session_pool_size` is rejected at configuration time.

## Three calls into two slots

```python title="mcp_pool.py" file="samples/blog/mcp_pool/mcp_pool.py" region="calls"
```

`asyncio.gather` submits three calls at once. The first two lease the two sessions; the third
waits in a FIFO queue until one is released.

```python title="mcp_pool.py" file="samples/blog/mcp_pool/mcp_pool.py" region="run"
```

The sample starts the server itself, so the whole loop is one command:

```text
discovered: ['mcp__pool__slow_echo']
order=1 start=+0.000 end=+0.401
order=2 start=+0.002 end=+0.403
order=3 start=+0.450 end=+0.852
```

Orders 1 and 2 overlap; order 3 starts only after the first session is released, at +0.450.
That is the cap doing its job, from the server's point of view.

## Why it works

- **Exclusive leases.** A leased session belongs to one call. The pool counts leases, not
  sessions; a call beyond the cap waits on a condition instead of opening another session.
- **FIFO waiters.** Waiting calls wake in arrival order, so a busy server does not starve the
  oldest request.
- **Failure handling is per session.** A transport failure releases with `ok=False`: the session
  is closed and the next acquire opens a replacement. An MCP `is_error` result is tool-level and
  keeps the session.
- **Close drains.** `client.close()` closes every session, leased ones included, and is
  idempotent. The sample terminates the server process separately; the client never owns it.
- **The same client plugs into AgentCore.** Post 9's `AgentCore(..., mcp_client=client)` works
  unchanged; the pool sits under the MCP adapter, not in the agent loop.

The sample's tests are deterministic: pool size 2 peaks at two concurrent calls and the third
starts after one finishes; pool size 1 serializes all three; after `close()`, a further call is
refused and a second close is a no-op.

```bash
cd samples && uv run pytest blog/mcp_pool -q
```

```text
2 passed in 3.23s
```

## In the CLI

The same pool is a config field. Point `cliver` at a running streamable-http server:

```json
{
  "mcp": {
    "servers": {
      "pool": {
        "transport": "streamable-http",
        "url": "http://127.0.0.1:8000/mcp",
        "session_pool_size": 2
      }
    }
  }
}
```

The CLI is on PyPI as `cliver`; stdio entries in the same block take no `session_pool_size`.

Next: [MCP](../../core-concepts/mcp/) covers discovery, tool naming, `mcp_servers` filtering,
and the session-pool contract.
