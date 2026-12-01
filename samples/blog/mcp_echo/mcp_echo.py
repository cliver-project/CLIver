"""Connect a local stdio MCP server and let the agent call its echo tool.

Run it with ``DEEPSEEK_API_KEY`` set:

    python samples/blog/mcp_echo/mcp_echo.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from cliver_core import AgentCore, ModelBinding, ModelBindings, presets
from cliver_core.mcp import MCPClient
from cliver_core.provider import Provider

SERVER = Path(__file__).with_name("echo_server.py")
PROMPT = "Use the echo tool to repeat the phrase 'hello from MCP'."


# region: client
def build_client() -> MCPClient:
    return MCPClient(
        {
            "echo": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(SERVER)],
            }
        }
    )


# endregion: client


# region: agent
def build_agent(provider: Provider | None = None) -> tuple[AgentCore, MCPClient]:
    client = build_client()
    llm = presets.deepseek() if provider is None else ModelBinding.llm(model="scripted", provider=provider)
    agent = AgentCore(ModelBindings(llm=llm), mcp_client=client)
    return agent, client


# endregion: agent


# region: run
async def run(agent: AgentCore, client: MCPClient) -> None:
    try:
        await client.start()
        tools = await client.get_tools()
        print("discovered:", [tool.name for tool in tools])
        response = await agent.chat(PROMPT)
        print(response.message.content)
    finally:
        await agent.aclose()
        await client.close()


# endregion: run


async def main() -> None:
    agent, client = build_agent()
    await run(agent, client)


if __name__ == "__main__":
    asyncio.run(main())
