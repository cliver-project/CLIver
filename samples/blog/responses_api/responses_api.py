"""Talk to a Responses endpoint statelessly: typed items, tool loops, hosted tools.

Run it:

    python samples/blog/responses_api/responses_api.py
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from cliver_core import AgentCore, ModelBinding, ModelBindings, tool
from cliver_core.provider.providers.responses import OpenAIResponsesProvider


@tool(name="echo", description="Echo back a value.")
def echo(value: str) -> str:
    return value


# region: transport
class ScriptedResponsesTransport:
    """A deterministic Responses endpoint: record requests, replay payloads."""

    label = "scripted-responses"

    def __init__(
        self,
        results: list[dict[str, Any]],
        streams: list[list[dict[str, Any]]] | None = None,
    ) -> None:
        self.results = list(results)
        self.streams = list(streams or [])
        self.calls: list[dict[str, Any]] = []

    async def chat(self, body: dict) -> dict:
        self.calls.append(body)
        return self.results.pop(0)

    async def stream(self, body: dict):
        self.calls.append(body)
        for event in self.streams.pop(0):
            yield event

    async def close(self) -> None:
        return None


# endregion: transport


# region: payloads
def _payload(output: list[dict[str, Any]], usage: tuple[int, int] = (120, 24)) -> dict[str, Any]:
    return {
        "id": "resp_demo",
        "status": "completed",
        "model": "scripted-responses-model",
        "output": output,
        "usage": {
            "input_tokens": usage[0],
            "output_tokens": usage[1],
            "total_tokens": sum(usage),
        },
    }


def _script() -> tuple[dict[str, Any], dict[str, Any]]:
    first = _payload(
        [
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Echo first."}]},
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "echo",
                "arguments": json.dumps({"value": "hello"}),
                "status": "completed",
            },
        ]
    )
    second = _payload(
        [
            {"type": "reasoning", "id": "rs_2", "summary": [{"type": "summary_text", "text": "Echo received."}]},
            {
                "type": "web_search_call",
                "id": "ws_1",
                "status": "completed",
                "action": {"type": "search", "query": "responses api"},
            },
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Echoed hello.", "annotations": []}],
            },
        ]
    )
    return first, second


# endregion: payloads


# region: agent
def build_agent() -> tuple[AgentCore, ScriptedResponsesTransport]:
    transport = ScriptedResponsesTransport(list(_script()))
    provider = OpenAIResponsesProvider(
        api_key="",
        base_url="https://api.example.test/v1",
        transport=transport,
        hosted_tools=[{"type": "web_search"}],
    )
    agent = AgentCore(
        ModelBindings(llm=ModelBinding.llm(model="scripted-responses-model", protocol="responses", provider=provider)),
        builtin_tools=[echo],
        builtin_system_prompt="You are a careful demo assistant.",
    )
    return agent, transport


# endregion: agent


# region: run
async def run() -> None:
    agent, transport = build_agent()
    try:
        response = await agent.chat("Echo hello, then report a search.", run_id="responses-demo")
    finally:
        await agent.aclose()

    first, second = transport.calls
    trace = response.trace
    assert trace is not None
    print("request 1 store:", first["store"])
    print("request 1 instructions:", first["instructions"])
    print("request 1 tools:", [tool["name"] if tool["type"] == "function" else tool["type"] for tool in first["tools"]])
    print("request 2 replayed:", [item.get("type") or item.get("role") for item in second["input"][1:]])
    print("iteration 0 tool calls:", trace.iterations[0].tool_call_ids)
    print("iteration 1 hosted tools:", trace.iterations[1].hosted_tool_calls)
    print("answer:", response.message.content)


# endregion: run


async def main() -> None:
    await run()


if __name__ == "__main__":
    asyncio.run(main())
