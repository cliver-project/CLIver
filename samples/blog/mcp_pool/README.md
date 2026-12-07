# MCP over HTTP without leaking sessions

A streamable-http MCP server can keep a bounded pool of sessions: `session_pool_size=2` allows
two concurrent tool calls and makes the third wait, instead of opening a session per call.

## Run it

```bash
python mcp_pool.py
```

From this repository (workspace install):

```bash
uv run python samples/blog/mcp_pool/mcp_pool.py
```

The sample starts the server itself, runs three calls, and prints their start/end offsets:

```text
discovered: ['mcp__pool__slow_echo']
order=1 start=+0.000 end=+0.401
order=2 start=+0.002 end=+0.403
order=3 start=+0.450 end=+0.852
```

## Test (no key, no network)

From `samples/`:

```bash
uv run pytest blog/mcp_pool -q
```

Two deterministic tests: pool size 2 reaches concurrency 2 and the third call starts after one
finishes; pool size 1 serializes all three. Both close the client and assert a post-close call
is refused.
