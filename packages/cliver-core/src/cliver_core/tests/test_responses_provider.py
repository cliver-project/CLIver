"""OpenAI Responses protocol provider — request mapping, tools, streaming, structured output."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel

from cliver_core import AgentCore, CLIverMessage, ModelBinding, ModelBindings, ProviderError, UsageInfo
from cliver_core.provider import CLIverRequest
from cliver_core.provider.providers.responses import OpenAIResponsesProvider
from cliver_core.structured import protocol_options
from cliver_core.tool import tool


@tool(name="echo", description="Echo back a value.")
def echo(value: str) -> str:
    return value


class _StubResponsesTransport:
    label = "stub-responses"

    def __init__(
        self,
        results: list[dict[str, Any] | Exception],
        streams: list[list[dict[str, Any]]] | None = None,
    ) -> None:
        self.results = list(results)
        self.streams = list(streams or [])
        self.calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self.closed = False

    async def chat(self, body: dict) -> dict:
        self.calls.append(body)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    async def stream(self, body: dict):
        self.stream_calls.append(body)
        for event in self.streams.pop(0):
            yield event

    async def close(self) -> None:
        self.closed = True


def _final(
    text: str | None = None,
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    reasoning: str | None = None,
    usage: tuple[int, int] = (10, 5),
) -> dict[str, Any]:
    output: list[dict[str, Any]] = []
    if reasoning is not None:
        output.append({"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": reasoning}]})
    if text is not None or tool_calls is None:
        output.append(
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text or "", "annotations": []}],
            }
        )
    for index, call in enumerate(tool_calls or []):
        output.append(
            {
                "type": "function_call",
                "id": f"fc_{index}",
                "call_id": call.get("call_id", f"call_{index}"),
                "name": call["name"],
                "arguments": json.dumps(call.get("args", {})),
                "status": "completed",
            }
        )
    return {
        "id": "resp_1",
        "status": "completed",
        "model": "m",
        "output": output,
        "usage": {
            "input_tokens": usage[0],
            "output_tokens": usage[1],
            "total_tokens": usage[0] + usage[1],
        },
    }


def _provider(transport: _StubResponsesTransport) -> OpenAIResponsesProvider:
    return OpenAIResponsesProvider(
        api_key="k",
        base_url="https://example.test/v1",
        transport=transport,
    )


@pytest.mark.asyncio
async def test_request_mapping_tools_options_and_response_parsing() -> None:
    transport = _StubResponsesTransport([_final("Hello")])
    provider = _provider(transport)

    response = await provider.chat(
        CLIverRequest(
            model="resp-model",
            messages=[
                CLIverMessage(role="system", content="You help with tests."),
                CLIverMessage(
                    role="user",
                    content=[
                        {"type": "text", "text": "Hello"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                    ],
                ),
            ],
            tools=[echo],
            options={
                "temperature": 0.2,
                "max_tokens": 123,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "Answer", "schema": {"type": "object"}, "strict": True},
                },
            },
            run_id="resp-run",
        )
    )

    (body,) = transport.calls
    assert body["model"] == "resp-model"
    assert body["store"] is False
    assert body["instructions"] == "You help with tests."
    assert body["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Hello"},
                {"type": "input_image", "image_url": "data:image/png;base64,abc"},
            ],
        }
    ]
    assert body["tools"] == [
        {
            "type": "function",
            "name": "echo",
            "description": "Echo back a value.",
            "parameters": echo.parameters,
        }
    ]
    assert body["temperature"] == 0.2
    assert body["max_output_tokens"] == 123
    assert "max_tokens" not in body
    assert body["text"] == {
        "format": {"type": "json_schema", "name": "Answer", "schema": {"type": "object"}, "strict": True}
    }
    assert "response_format" not in body

    assert response.message.content == "Hello"
    assert response.message.native_protocol == "responses"
    assert response.message.native["output"][0]["type"] == "message"
    assert response.usage == UsageInfo(input_tokens=10, output_tokens=5)
    assert response.request_info["provider"] == "openai"
    assert response.request_info["model"] == "resp-model"


def test_responses_message_from_native_extracts_text_and_tool_calls() -> None:
    native = _final(
        "Let me check.",
        tool_calls=[{"name": "echo", "args": {"value": "x"}, "call_id": "call_9"}],
        reasoning="thinking",
    )
    wrapper = {"role": "assistant", "output": native["output"], "response_id": native["id"]}
    message = CLIverMessage.from_native(wrapper, "responses")

    assert message.role == "assistant"
    assert message.content == "Let me check."
    assert message.tool_calls is not None
    assert message.tool_calls[0].id == "call_9"
    assert message.tool_calls[0].name == "echo"
    assert message.tool_calls[0].args == {"value": "x"}
    assert message.native_protocol == "responses"
    assert message.native["response_id"] == "resp_1"
    assert message.to_native("responses") == wrapper


@pytest.mark.asyncio
async def test_tool_loop_round_trips_native_output_items_and_call_ids() -> None:
    transport = _StubResponsesTransport(
        [
            _final(tool_calls=[{"name": "echo", "args": {"value": "x"}, "call_id": "call_1"}], reasoning="plan"),
            _final("Done."),
        ]
    )
    provider = _provider(transport)
    agent = AgentCore(
        ModelBindings(llm=ModelBinding.llm(model="m", protocol="responses", provider=provider)),
        builtin_tools=[echo],
    )

    response = await agent.chat("run the tool")

    assert response.message.content == "Done."
    assert len(transport.calls) == 2
    first_input = transport.calls[0]["input"]
    assert first_input == [{"role": "user", "content": "run the tool"}]

    second_input = transport.calls[1]["input"]
    assert second_input[0] == {"role": "user", "content": "run the tool"}
    assert [item["type"] for item in second_input[1:3]] == ["reasoning", "function_call"]
    assert second_input[2]["call_id"] == "call_1"
    assert second_input[3] == {"type": "function_call_output", "call_id": "call_1", "output": '"x"'}
    assert second_input[3]["call_id"] == second_input[2]["call_id"]


@pytest.mark.asyncio
async def test_agent_stream_carries_text_and_tool_loop_through_terminal_native() -> None:
    first_response = _final(tool_calls=[{"name": "echo", "args": {"value": "z"}, "call_id": "call_s"}])
    second_response = _final("Streamed answer")
    transport = _StubResponsesTransport(
        [],
        streams=[
            [
                {"type": "response.created", "response": {"id": "resp_1"}},
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {"type": "function_call", "id": "fc_0", "call_id": "call_s", "name": "echo"},
                },
                {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": '{"value": "z"}'},
                {"__cliver_final_response__": first_response},
            ],
            [
                {"type": "response.output_text.delta", "delta": "Streamed "},
                {"type": "response.output_text.delta", "delta": "answer"},
                {"__cliver_final_response__": second_response},
            ],
        ],
    )
    provider = _provider(transport)
    agent = AgentCore(
        ModelBindings(llm=ModelBinding.llm(model="m", protocol="responses", provider=provider)),
        builtin_tools=[echo],
    )

    chunks = [chunk async for chunk in agent.stream("go")]

    assert "".join(chunk.content or "" for chunk in chunks) == "Streamed answer"
    terminal = next(chunk for chunk in chunks if chunk.trace is not None)
    assert terminal.trace.status == "completed"
    assert terminal.trace.iterations[0].advertised_tools == ["echo"]
    assert len(transport.stream_calls) == 2
    assert transport.stream_calls[1]["input"][-1] == {
        "type": "function_call_output",
        "call_id": "call_s",
        "output": '"z"',
    }


@pytest.mark.asyncio
async def test_stream_falls_back_to_output_text_done_and_emits_lifecycle_events() -> None:
    events_seen: list[Any] = []

    async def on_event(event: Any) -> None:
        events_seen.append(event)

    final = _final("Fallback text")
    transport = _StubResponsesTransport(
        [],
        streams=[
            [
                {"type": "response.output_text.done", "text": "Fallback text"},
                {"type": "response.reasoning_summary_text.delta", "delta": "why"},
                {"__cliver_final_response__": final},
            ]
        ],
    )
    provider = OpenAIResponsesProvider(
        api_key="k",
        base_url="https://example.test/v1",
        transport=transport,
        on_event=on_event,
    )
    request = CLIverRequest(model="m", messages=[CLIverMessage(role="user", content="hi")])

    chunks = [chunk async for chunk in provider.stream(request)]

    assert [chunk.content for chunk in chunks if chunk.content] == ["Fallback text"]
    assert [chunk.vendor_ext["reasoning_content"] for chunk in chunks if chunk.vendor_ext] == ["why"]
    terminal = next(chunk for chunk in chunks if chunk.native is not None)
    assert terminal.usage == UsageInfo(input_tokens=10, output_tokens=5)
    assert [event.event.value for event in events_seen] == [
        "inference.started",
        "inference.first_token",
        "inference.completed",
    ]


@pytest.mark.asyncio
async def test_filter_options_rejects_stateful_and_hosted_options() -> None:
    provider = _provider(_StubResponsesTransport([]))

    for options in (
        {"store": True},
        {"previous_response_id": "resp_1"},
        {"conversation": "conv_1"},
        {"background": True},
        {"tools": [{"type": "web_search_preview"}]},
    ):
        with pytest.raises(ValueError):
            provider.filter_options(options)

    assert provider.filter_options({"max_tokens": 9, "max_completion_tokens": 11}) == {"max_output_tokens": 11}


def test_protocol_options_maps_responses_structured_output() -> None:
    class Answer(BaseModel):
        text: str

    schema = Answer.model_json_schema()
    auto = protocol_options("responses", schema=Answer, mode="auto")
    assert auto == {"text": {"format": {"type": "json_object"}}}
    strict = protocol_options("responses", schema=Answer, mode="json_schema")
    assert strict == {
        "text": {
            "format": {
                "type": "json_schema",
                "name": "Answer",
                "schema": schema,
                "strict": True,
            }
        }
    }
    caller = {"text": {"format": {"type": "text"}, "verbosity": "low"}}
    assert protocol_options("responses", schema=Answer, mode="json_schema", options=caller) == caller


@pytest.mark.asyncio
async def test_chat_structured_uses_responses_text_format() -> None:
    class Answer(BaseModel):
        text: str

    transport = _StubResponsesTransport([_final('{"text": "ok"}')])
    provider = _provider(transport)
    agent = AgentCore(
        ModelBindings(llm=ModelBinding.llm(model="m", protocol="responses", provider=provider)),
        builtin_tools=[],
    )

    result = await agent.chat_structured("answer", schema=Answer, mode="json_schema")

    assert result.value == Answer(text="ok")
    assert transport.calls[0]["text"]["format"]["type"] == "json_schema"
    assert transport.calls[0]["text"]["format"]["name"] == "Answer"


@pytest.mark.asyncio
async def test_retryable_responses_failure_fails_over_to_next_binding() -> None:
    primary_transport = _StubResponsesTransport([ProviderError("429 limited", retryable=True)])
    fallback_transport = _StubResponsesTransport([_final("from fallback")])
    primary = _provider(primary_transport)
    fallback = _provider(fallback_transport)
    agent = AgentCore(
        ModelBindings(
            llm=[
                ModelBinding.llm(model="primary", protocol="responses", provider=primary),
                ModelBinding.llm(model="fallback", protocol="responses", provider=fallback),
            ]
        ),
        builtin_tools=[],
    )

    response = await agent.chat("hi")

    assert response.message.content == "from fallback"
    assert len(primary_transport.calls) == 1
    assert len(fallback_transport.calls) == 1


def _hosted_payload(hosted_type: str = "web_search_call") -> dict[str, Any]:
    payload = _final("Search answer")
    payload["output"].insert(
        0,
        {
            "type": hosted_type,
            "id": "ws_1",
            "status": "completed",
            "action": {"type": "search", "query": "rate limits"},
        },
    )
    return payload


@pytest.mark.asyncio
async def test_hosted_tools_are_declared_with_optional_function_tools() -> None:
    hosted = [{"type": "web_search_preview", "search_context_size": "medium"}]
    transport = _StubResponsesTransport([_final("ok")])
    provider = OpenAIResponsesProvider(
        api_key="k",
        base_url="https://example.test/v1",
        transport=transport,
        hosted_tools=hosted,
    )

    response = await provider.chat(
        CLIverRequest(
            model="m",
            messages=[CLIverMessage(role="user", content="hi")],
            tools=[echo],
        )
    )

    assert transport.calls[0]["tools"] == [
        {
            "type": "function",
            "name": "echo",
            "description": "Echo back a value.",
            "parameters": echo.parameters,
        },
        hosted[0],
    ]
    assert response.request_info["hosted_tools"] == hosted
    # copies, not shared mutable state
    assert provider.hosted_tools[0] is not response.request_info["hosted_tools"][0]

    hosted_only = OpenAIResponsesProvider(
        api_key="k",
        base_url="https://example.test/v1",
        transport=_StubResponsesTransport([_final("ok")]),
        hosted_tools=hosted,
    )
    await hosted_only.chat(CLIverRequest(model="m", messages=[CLIverMessage(role="user", content="hi")]))
    assert hosted_only.transport.calls[0]["tools"] == hosted


def test_hosted_tool_descriptors_are_validated() -> None:
    with pytest.raises(ValueError, match="list/tuple"):
        OpenAIResponsesProvider(api_key="k", base_url="https://example.test/v1", hosted_tools="web_search")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty 'type'"):
        OpenAIResponsesProvider(
            api_key="k",
            base_url="https://example.test/v1",
            hosted_tools=[{"type": ""}],
        )
    with pytest.raises(ValueError, match="function"):
        OpenAIResponsesProvider(
            api_key="k",
            base_url="https://example.test/v1",
            hosted_tools=[{"type": "function", "name": "echo"}],
        )


def test_binding_and_provider_factory_validate_hosted_tools() -> None:
    from cliver_core.provider.providers import create_provider

    with pytest.raises(ValueError, match="protocol='responses'"):
        ModelBinding.llm(
            model="m",
            provider_name="deepseek",
            protocol="openai",
            hosted_tools=[{"type": "web_search"}],
        )
    with pytest.raises(ValueError, match="supplied provider"):
        ModelBinding.llm(
            model="m",
            protocol="responses",
            provider=_provider(_StubResponsesTransport([])),
            hosted_tools=[{"type": "web_search"}],
        )
    with pytest.raises(ValueError, match="not supported"):
        create_provider(
            api_key="k",
            base_url="https://example.test/v1",
            hosted_tools=[{"type": "web_search"}],
        )

    binding = ModelBinding.llm(
        model="m",
        provider_name="deepseek",
        protocol="responses",
        api_key="k",
        hosted_tools=[{"type": "web_search"}],
    )
    assert binding.hosted_tools == ({"type": "web_search"},)
    provider = binding.get_provider()
    assert provider.hosted_tools == ({"type": "web_search"},)


@pytest.mark.asyncio
async def test_hosted_tool_items_are_exposed_on_message_and_trace() -> None:
    transport = _StubResponsesTransport([_hosted_payload()])
    provider = _provider(transport)
    agent = AgentCore(
        ModelBindings(llm=ModelBinding.llm(model="m", protocol="responses", provider=provider)),
        builtin_tools=[],
    )

    response = await agent.chat("search the web")

    assert response.message.content == "Search answer"
    assert [item["type"] for item in response.message.hosted_tool_calls] == ["web_search_call"]
    assert response.message.hosted_tool_calls[0]["action"] == {"type": "search", "query": "rate limits"}
    assert response.trace is not None
    assert response.trace.iterations[0].hosted_tool_calls == ["web_search_call"]
    # the raw diagnostic trace still carries the full native response
    assert response.message.trace is not None
    assert response.message.trace[0]["response"]["output"][0]["type"] == "web_search_call"
    assert response.message.trace[0]["message"]["hosted_tool_calls"][0]["type"] == "web_search_call"


@pytest.mark.asyncio
async def test_streaming_hosted_tool_items_appear_in_iteration_trace() -> None:
    final = _hosted_payload()
    transport = _StubResponsesTransport(
        [],
        streams=[
            [
                {"type": "response.output_text.delta", "delta": "Search answer"},
                {"__cliver_final_response__": final},
            ]
        ],
    )
    provider = _provider(transport)
    agent = AgentCore(
        ModelBindings(llm=ModelBinding.llm(model="m", protocol="responses", provider=provider)),
        builtin_tools=[],
    )

    chunks = [chunk async for chunk in agent.stream("search")]

    terminal = next(chunk for chunk in chunks if chunk.trace is not None)
    assert terminal.trace.iterations[0].hosted_tool_calls == ["web_search_call"]


def test_preset_forwards_hosted_tools() -> None:
    from cliver_core import presets

    binding = presets.deepseek_responses(api_key="k", hosted_tools=[{"type": "web_search"}])
    assert binding.hosted_tools == ({"type": "web_search"},)
    assert binding.protocol == "responses"
