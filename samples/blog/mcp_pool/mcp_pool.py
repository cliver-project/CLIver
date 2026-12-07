"""Bound concurrent calls with a streamable-http MCP session pool.

Run it (it starts the server itself):

    python samples/blog/mcp_pool/mcp_pool.py
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from cliver_core.mcp import MCPClient

SERVER = Path(__file__).with_name("echo_server.py")
POOL_SIZE = 2


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_port(port: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"MCP server did not start on port {port}")


# region: server-process
def start_server() -> tuple[subprocess.Popen, int]:
    port = free_port()
    env = {**os.environ, "ECHO_PORT": str(port)}
    process = subprocess.Popen(
        [sys.executable, str(SERVER)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_for_port(port)
    except TimeoutError:
        process.terminate()
        raise
    return process, port


# endregion: server-process


# region: client
def build_client(port: int, size: int = POOL_SIZE) -> MCPClient:
    return MCPClient(
        {
            "pool": {
                "transport": "streamable-http",
                "url": f"http://127.0.0.1:{port}/mcp",
                "session_pool_size": size,
            }
        }
    )


# endregion: client


# region: calls
async def call_batch(client: MCPClient, count: int = 3) -> list[dict]:
    calls = [
        client.call_tool("mcp__pool__slow_echo", {"text": f"call {index}", "delay": 0.4})
        for index in range(1, count + 1)
    ]
    results = await asyncio.gather(*calls)
    return [json.loads(result[0]["text"]) for result in results]


# endregion: calls


# region: run
async def run(process: subprocess.Popen, port: int) -> None:
    client = build_client(port)
    try:
        await client.start()
        print("discovered:", [tool.name for tool in await client.get_tools()])
        calls = await call_batch(client)
        base = min(call["start"] for call in calls)
        for call in calls:
            print(f"order={call['order']} start=+{call['start'] - base:.3f} end=+{call['end'] - base:.3f}")
    finally:
        await client.close()
        process.terminate()
        process.wait(timeout=5)


# endregion: run


async def main() -> None:
    process, port = start_server()
    await run(process, port)


if __name__ == "__main__":
    asyncio.run(main())
