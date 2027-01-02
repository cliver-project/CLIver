"""Responses API support is stateless, typed, and round-trips tool loops."""

from __future__ import annotations

from responses_api import build_agent, echo


# region: roundtrip
async def test_responses_request_and_tool_loop_roundtrip() -> None:
    agent, transport = build_agent()
    try:
        response = await agent.chat("Echo hello, then report a search.", run_id="responses-demo")
    finally:
        await agent.aclose()

    first, second = transport.calls
    assert first["store"] is False
    assert first["instructions"] == "You are a careful demo assistant."
    assert first["input"] == [{"role": "user", "content": "Echo hello, then report a search."}]
    assert first["tools"] == [
        {
            "type": "function",
            "name": "echo",
            "description": "Echo back a value.",
            "parameters": echo.parameters,
        },
        {"type": "web_search"},
    ]

    assert [item.get("type") for item in second["input"][1:]] == [
        "reasoning",
        "function_call",
        "function_call_output",
    ]
    assert second["input"][2]["call_id"] == "call_1"
    assert second["input"][3]["call_id"] == "call_1"

    trace = response.trace
    assert trace is not None
    assert trace.iterations[0].tool_call_ids == ["call_1"]
    assert trace.iterations[1].hosted_tool_calls == ["web_search_call"]
    assert response.message.content == "Echoed hello."
    assert [item["type"] for item in response.message.hosted_tool_calls] == ["web_search_call"]


# endregion: roundtrip


# region: streaming
async def test_stream_translates_responses_text_events() -> None:
    from cliver_core.messages import CLIverMessage
    from cliver_core.provider import CLIverRequest
    from cliver_core.provider.providers.responses import OpenAIResponsesProvider
    from responses_api import ScriptedResponsesTransport, _payload

    final = _payload(
        [
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
            }
        ]
    )
    transport = ScriptedResponsesTransport(
        [],
        streams=[
            [
                {"type": "response.output_text.delta", "delta": "o"},
                {"type": "response.output_text.delta", "delta": "k"},
                {"__cliver_final_response__": final},
            ]
        ],
    )
    provider = OpenAIResponsesProvider(
        api_key="",
        base_url="https://api.example.test/v1",
        transport=transport,
    )
    request = CLIverRequest(model="m", messages=[CLIverMessage(role="user", content="hi")])
    try:
        chunks = [chunk async for chunk in provider.stream(request)]
    finally:
        await provider.close()

    assert "".join(chunk.content or "" for chunk in chunks) == "ok"
    terminal = next(chunk for chunk in chunks if chunk.native is not None)
    assert terminal.native["output"][0]["type"] == "message"


# endregion: streaming
