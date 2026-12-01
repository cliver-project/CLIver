"""The local stdio server round-trips through the normal agent loop, offline."""

from __future__ import annotations

from _shared.testing import ScriptedProvider, tool_call_response
from mcp_echo import PROMPT, build_agent


async def test_the_echo_tool_is_discovered_and_called_through_the_agent() -> None:
    provider = ScriptedProvider(
        [
            tool_call_response("mcp__echo__echo", {"text": "hello from MCP"}),
            "The server echoed: hello from MCP",
        ]
    )
    agent, client = build_agent(provider)
    try:
        await client.start()
        tools = await client.get_tools()
        assert [tool.name for tool in tools] == ["mcp__echo__echo"]
        assert tools[0].safety == "safe"

        response = await agent.chat(PROMPT)

        assert response.message.content == "The server echoed: hello from MCP"
        assert [tool.name for tool in provider.requests[0].tools] == ["mcp__echo__echo"]
        tool_message = [message for message in provider.requests[1].messages if message.role == "tool"][-1]
        assert tool_message.content == "hello from MCP"
    finally:
        await agent.aclose()
        await client.close()
