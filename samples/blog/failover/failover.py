"""Try chat models in order; retryable failures move on, and the run stays on the winner.

Run it:

    python samples/blog/failover/failover.py
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass

from cliver_core import (
    AgentCore,
    CLIverMessage,
    CLIverMessageChunk,
    ModelBinding,
    ModelBindings,
    ProviderError,
    ToolCall,
)
from cliver_core.provider import CLIverRequest, CLIverResponse, Provider
from cliver_core.tool import tool


# region: tool
@tool(name="lookup_weather", description="Look up the current weather for a city.")
def lookup_weather(city: str) -> str:
    return f"{city}: 22 C, sunny"


# endregion: tool


# region: script
@dataclass(frozen=True)
class Streamed:
    """A streamed answer, optionally failing after its chunks."""

    chunks: Sequence[str]
    error_after: ProviderError | None = None


Script = str | CLIverResponse | ProviderError | Streamed


def answer(text: str) -> CLIverResponse:
    return CLIverResponse(message=CLIverMessage(role="assistant", content=text))


def tool_call(name: str, args: dict) -> CLIverResponse:
    return CLIverResponse(
        message=CLIverMessage(
            role="assistant",
            content=None,
            tool_calls=[ToolCall(id="call-1", name=name, args=args)],
        )
    )


class ScriptedProvider(Provider):
    """Replay prepared outcomes and record every request."""

    protocol = "openai"
    brand = "scripted"

    def __init__(self, name: str, script: Sequence[Script]) -> None:
        super().__init__(api_key="", base_url="")
        self.name = name
        self._script = list(script)
        self.requests: list[CLIverRequest] = []

    def _next(self, request: CLIverRequest) -> Script:
        self.requests.append(request)
        if not self._script:
            raise AssertionError(f"{self.name} ran out of responses")
        return self._script.pop(0)

    async def chat(self, request: CLIverRequest) -> CLIverResponse:
        item = self._next(request)
        if isinstance(item, ProviderError):
            raise item
        if isinstance(item, Streamed):
            raise AssertionError("use stream() for a Streamed script")
        if isinstance(item, str):
            return answer(item)
        return item

    async def stream(self, request: CLIverRequest) -> AsyncIterator[CLIverMessageChunk]:
        item = self._next(request)
        if isinstance(item, ProviderError):
            raise item
        if isinstance(item, Streamed):
            for chunk in item.chunks:
                yield CLIverMessageChunk(content=chunk)
            if item.error_after is not None:
                raise item.error_after
            text = "".join(item.chunks)
        else:
            text = item if isinstance(item, str) else item.message.content or ""
            yield CLIverMessageChunk(content=text)
        yield CLIverMessageChunk(native={"role": "assistant", "content": text})


# endregion: script


# region: bindings
def build_agent(providers: Sequence[ScriptedProvider]) -> AgentCore:
    """Mount the providers as an ordered LLM list; the first is the primary."""
    return AgentCore(
        ModelBindings(
            llm=[ModelBinding.llm(model=f"{provider.name}-model", provider=provider) for provider in providers]
        ),
        builtin_tools=[lookup_weather],
    )


# endregion: bindings


# region: run
async def run() -> None:
    primary = ScriptedProvider("primary", [ProviderError("429 rate limited", retryable=True)])
    secondary = ScriptedProvider("secondary", [ProviderError("503 upstream unavailable", retryable=True)])
    tertiary = ScriptedProvider(
        "tertiary",
        [
            tool_call("lookup_weather", {"city": "Beijing"}),
            answer("Beijing: 22 C, sunny"),
        ],
    )
    agent = build_agent([primary, secondary, tertiary])
    try:
        response = await agent.chat("What is the weather in Beijing? Use the tool.")
        print("answer:", response.message.content)
        print("attempts:", {provider.name: len(provider.requests) for provider in (primary, secondary, tertiary)})
        print("models:", [turn["model"] for turn in (response.message.trace or [])])
    finally:
        await agent.aclose()


# endregion: run


async def main() -> None:
    await run()


if __name__ == "__main__":
    asyncio.run(main())
