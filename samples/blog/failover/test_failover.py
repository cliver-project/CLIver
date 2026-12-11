"""Failover is ordered, sticky within one run, and stream-safe."""

from __future__ import annotations

import pytest
from cliver_core import ProviderError
from failover import ScriptedProvider, Streamed, answer, build_agent, tool_call


# region: retryable
async def test_retryable_failures_move_forward_and_stay_put() -> None:
    primary = ScriptedProvider("primary", [ProviderError("429 rate limited", retryable=True)])
    secondary = ScriptedProvider("secondary", [ProviderError("503 upstream unavailable", retryable=True)])
    tertiary = ScriptedProvider(
        "tertiary",
        [tool_call("lookup_weather", {"city": "Beijing"}), answer("Beijing: 22 C, sunny")],
    )
    agent = build_agent([primary, secondary, tertiary])
    try:
        response = await agent.chat("What is the weather in Beijing? Use the tool.")
    finally:
        await agent.aclose()

    assert response.message.content == "Beijing: 22 C, sunny"
    assert [len(provider.requests) for provider in (primary, secondary, tertiary)] == [1, 1, 2]
    assert [turn["model"] for turn in response.message.trace or []] == ["tertiary-model", "tertiary-model"]


# endregion: retryable


# region: non-retryable
async def test_a_non_retryable_error_does_not_try_the_next_binding() -> None:
    primary = ScriptedProvider("primary", [ProviderError("400 bad request")])
    backup = ScriptedProvider("backup", [answer("never")])
    agent = build_agent([primary, backup])
    try:
        with pytest.raises(ProviderError, match="400 bad request"):
            await agent.chat("hi")
    finally:
        await agent.aclose()

    assert len(primary.requests) == 1
    assert backup.requests == []


# endregion: non-retryable


# region: stream-before
async def test_a_stream_fails_over_before_the_first_chunk() -> None:
    primary = ScriptedProvider("primary", [ProviderError("429", retryable=True)])
    backup = ScriptedProvider("backup", [Streamed(["backup ", "answer"])])
    agent = build_agent([primary, backup])
    try:
        chunks = [chunk async for chunk in agent.stream("hi")]
    finally:
        await agent.aclose()

    assert "".join(chunk.content or "" for chunk in chunks) == "backup answer"
    assert len(primary.requests) == 1
    assert len(backup.requests) == 1


# endregion: stream-before


# region: stream-after
async def test_a_stream_does_not_switch_after_the_first_chunk() -> None:
    primary = ScriptedProvider(
        "primary",
        [Streamed(["partial"], error_after=ProviderError("429", retryable=True))],
    )
    backup = ScriptedProvider("backup", [Streamed(["never"])])
    agent = build_agent([primary, backup])
    seen = []
    try:
        with pytest.raises(ProviderError, match="429"):
            async for chunk in agent.stream("hi"):
                seen.append(chunk)
    finally:
        await agent.aclose()

    assert [chunk.content for chunk in seen] == ["partial"]
    assert backup.requests == []


# endregion: stream-after


# region: new-run
async def test_a_new_run_starts_at_the_primary_again() -> None:
    primary = ScriptedProvider("primary", [ProviderError("429", retryable=True), answer("primary is back")])
    backup = ScriptedProvider("backup", [answer("backup answer")])
    agent = build_agent([primary, backup])
    try:
        first = await agent.chat("hi")
        second = await agent.chat("hi")
    finally:
        await agent.aclose()

    assert first.message.content == "backup answer"
    assert second.message.content == "primary is back"
    assert len(primary.requests) == 2
    assert len(backup.requests) == 1


# endregion: new-run
