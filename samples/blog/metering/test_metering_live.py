"""Live check — needs CLIVER_LIVE_VERIFICATION=1 and DEEPSEEK_API_KEY."""

from __future__ import annotations

from _shared.testing import skip_unless_live
from cliver_core import AgentCore, ModelBindings, UsageInfo, presets
from metering import PROMPT, Meter, lookup_order


async def test_metering_live() -> None:
    skip_unless_live("DEEPSEEK_API_KEY")

    meter = Meter()
    agent = AgentCore(
        ModelBindings(llm=presets.deepseek(on_event=meter)),
        builtin_tools=[lookup_order],
    )
    try:
        response = await agent.chat(PROMPT, run_id="live-metering")
    finally:
        await agent.aclose()

    assert response.message.content
    assert response.run_id == "live-metering"
    assert response.usage_total is not None
    assert meter.total_tokens == response.usage_total.total_tokens
    completed = meter.completed
    assert completed
    assert len(completed) == len(response.message.trace or [])
    assert all(event.run_id == "live-metering" for event in completed)
    assert len({event.request_id for event in completed}) == len(completed)
    assert UsageInfo.model_validate(completed[-1].data["usage"]) == response.usage
