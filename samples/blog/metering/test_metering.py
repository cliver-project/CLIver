"""Meter a run from inference events and stop at an application budget."""

from __future__ import annotations

import pytest
from cliver_core import UsageInfo
from cliver_core.events import InferenceEventType
from metering import PROMPT, BudgetExceeded, Meter, build_agent, make_provider


# region: totals
async def test_usage_total_sums_the_run_and_events_share_the_run_id() -> None:
    meter = Meter()
    provider = make_provider(meter)
    agent = build_agent(provider)
    try:
        response = await agent.chat(PROMPT, run_id="order-run-1")
    finally:
        await agent.aclose()

    assert response.message.content == "Order A-1042 shipped, arriving Friday."
    assert response.run_id == "order-run-1"
    assert response.usage == UsageInfo(input_tokens=200, output_tokens=35)
    assert response.usage_total == UsageInfo(input_tokens=320, output_tokens=53)
    assert response.usage_total.total_tokens == 373
    assert meter.total_tokens == 373
    assert [event.run_id for event in meter.events] == ["order-run-1"] * 4
    assert [event.request_id for event in meter.completed] == ["req-1", "req-2"]
    assert [UsageInfo.model_validate(event.data["usage"]) for event in meter.completed] == [
        UsageInfo(input_tokens=120, output_tokens=18),
        UsageInfo(input_tokens=200, output_tokens=35),
    ]
    assert [request.run_id for request in provider.requests] == ["order-run-1", "order-run-1"]


# endregion: totals


# region: budget
async def test_an_application_budget_stops_before_the_next_model_call() -> None:
    meter = Meter(budget_tokens=100)
    provider = make_provider(meter)
    agent = build_agent(provider)
    try:
        with pytest.raises(BudgetExceeded, match="138 >= 100"):
            await agent.chat(PROMPT, run_id="budget-run-1")
    finally:
        await agent.aclose()

    assert len(provider.requests) == 1
    assert meter.total_tokens == 138
    assert [event.event for event in meter.events] == [
        InferenceEventType.STARTED,
        InferenceEventType.COMPLETED,
        InferenceEventType.STARTED,
    ]
    assert meter.events[-1].request_id == "req-2"
    assert meter.events[-1].run_id == "budget-run-1"


# endregion: budget
