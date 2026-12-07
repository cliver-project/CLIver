"""A streamable-http MCP server with a deliberately slow echo tool."""

from __future__ import annotations

# region: server
import asyncio
import json
import os
import time

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

server = MCPServer("pool", log_level="ERROR")
_counter = 0


def _next() -> int:
    global _counter
    _counter += 1
    return _counter


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
async def slow_echo(text: str, delay: float = 0.4) -> str:
    """Echo text after a delay and report its start order and timestamps."""
    order = _next()
    start = time.monotonic()
    await asyncio.sleep(delay)
    return json.dumps({"text": text, "order": order, "start": start, "end": time.monotonic()})


if __name__ == "__main__":
    server.run(transport="streamable-http", port=int(os.environ.get("ECHO_PORT", "8000")))
# endregion: server
