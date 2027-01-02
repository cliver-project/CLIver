"""Live: OpenAI Responses protocol providers for available public brands.

Each provider test skips with a warning when its API-key variable is absent.
The configured models are the Responses presets' defaults (live-verified for
chat, streaming, and function-tool loops).
"""

from __future__ import annotations

import os

import pytest

from cliver_core import AgentCore, ModelBindings, presets, tool
from cliver_core.tests.live.support import (
    LIVE_OFF_REASON,
    live_enabled,
    load_env_file,
    skip_with_warning,
)

pytestmark = pytest.mark.skipif(not live_enabled(), reason=LIVE_OFF_REASON)


@tool(name="echo", description="Echo back a value.")
def echo(value: str) -> str:
    return value


CASES = [
    pytest.param(presets.deepseek_responses, ("DEEPSEEK_API_KEY",), id="deepseek"),
    pytest.param(presets.glm_responses, ("GLM_API_KEY", "ZHIPUAI_API_KEY"), id="glm"),
    pytest.param(presets.minimax_responses, ("MINIMAX_API_KEY",), id="minimax"),
    pytest.param(presets.qwen_responses, ("DASHSCOPE_API_KEY",), id="qwen"),
]


def _skip_unless_any(*names: str) -> None:
    load_env_file()
    if any(os.environ.get(name, "").strip() for name in names):
        return
    skip_with_warning(
        "live verification skipped: set " + " or ".join(names) + " (in the environment or ~/.cliver/.env)"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("factory,key_names", CASES)
async def test_live_responses_preset_chat_and_stream(factory, key_names) -> None:
    _skip_unless_any(*key_names)
    agent = AgentCore(ModelBindings(llm=factory()))
    try:
        response = await agent.chat("Reply with exactly one word: ok", max_iterations=1)
        assert "ok" in (response.message.content or "").lower()

        chunks = [chunk async for chunk in agent.stream("Reply with exactly one word: ok", max_iterations=1)]
        assert "ok" in "".join(chunk.content or "" for chunk in chunks).lower()
    finally:
        await agent.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("factory,key_names", CASES)
async def test_live_responses_preset_tool_loop(factory, key_names) -> None:
    _skip_unless_any(*key_names)
    agent = AgentCore(ModelBindings(llm=factory()), builtin_tools=[echo])
    try:
        response = await agent.chat(
            "Call the echo tool with value 'hello' and then reply with its result.",
            max_iterations=4,
        )
        trace = response.trace
        assert trace is not None
        assert trace.status == "completed"
        assert any(call.name == "echo" and call.status == "completed" for call in trace.tool_calls)
        assert response.message.content
    finally:
        await agent.aclose()


HOSTED_CASES = [
    pytest.param(
        presets.deepseek_responses,
        ("DEEPSEEK_API_KEY",),
        {"model": "deepseek-v4-pro", "hosted_tools": [{"type": "web_search"}]},
        id="deepseek",
    ),
    pytest.param(
        presets.glm_responses,
        ("GLM_API_KEY", "ZHIPUAI_API_KEY"),
        {"hosted_tools": [{"type": "web_search"}]},
        id="glm",
    ),
    pytest.param(
        presets.minimax_responses,
        ("MINIMAX_API_KEY",),
        {"hosted_tools": [{"type": "web_search"}]},
        id="minimax",
    ),
    pytest.param(
        presets.qwen_responses,
        ("DASHSCOPE_API_KEY",),
        {"hosted_tools": [{"type": "web_search"}]},
        id="qwen",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("factory,key_names,kwargs", HOSTED_CASES)
async def test_live_responses_hosted_web_search(factory, key_names, kwargs) -> None:
    _skip_unless_any(*key_names)
    agent = AgentCore(ModelBindings(llm=factory(**kwargs)))
    try:
        response = await agent.chat("Search the web for one recent AI news headline and reply with it.")
        assert response.message.content
        assert any(item.get("type") == "web_search_call" for item in response.message.hosted_tool_calls)
        assert response.trace is not None
        assert "web_search_call" in response.trace.iterations[0].hosted_tool_calls
    finally:
        await agent.aclose()
