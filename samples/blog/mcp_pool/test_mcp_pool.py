"""The streamable-http session pool bounds concurrency and closes cleanly."""

from __future__ import annotations

import asyncio

from mcp_pool import build_client, call_batch, start_server


def _max_overlap(calls: list[dict]) -> int:
    events = [(call["start"], 1) for call in calls] + [(call["end"], -1) for call in calls]
    events.sort(key=lambda event: (event[0], event[1]))
    current = peak = 0
    for _, delta in events:
        current += delta
        peak = max(peak, current)
    return peak


async def test_a_pool_of_two_bounds_concurrency_and_closes_cleanly() -> None:
    process, port = await asyncio.to_thread(start_server)
    client = build_client(port, size=2)
    try:
        await client.start()
        calls = await call_batch(client, count=3)
        await client.close()

        assert [call["order"] for call in calls] == [1, 2, 3]
        assert [call["text"] for call in calls] == ["call 1", "call 2", "call 3"]
        assert _max_overlap(calls) == 2
        assert calls[2]["start"] >= min(calls[0]["end"], calls[1]["end"])

        assert await client.get_tools() == []
        after = await client.call_tool("mcp__pool__slow_echo", {"text": "after"})
        assert "not found" in after[0]["error"]
        await client.close()
    finally:
        await client.close()
        process.terminate()
        process.wait(timeout=5)


async def test_a_pool_of_one_serializes_calls_in_order() -> None:
    process, port = await asyncio.to_thread(start_server)
    client = build_client(port, size=1)
    try:
        await client.start()
        calls = await call_batch(client, count=3)
    finally:
        await client.close()
        process.terminate()
        process.wait(timeout=5)

    assert [call["order"] for call in calls] == [1, 2, 3]
    assert _max_overlap(calls) == 1
    assert calls[1]["start"] >= calls[0]["end"]
    assert calls[2]["start"] >= calls[1]["end"]
