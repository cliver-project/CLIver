"""AgentRunTrace records where a tool call happened and what the model saw."""

from __future__ import annotations

from cliver_core import UsageInfo
from run_trace import build_agent, diagnose_late_tool_call


# region: diagnosis
async def test_trace_diagnoses_a_late_tool_call() -> None:
    agent = build_agent()
    try:
        response = await agent.chat("Check order A-1042 and summarize its status.", run_id="order-trace-1")
    finally:
        await agent.aclose()

    trace = response.trace
    assert trace is not None
    assert trace.run_id == "order-trace-1"
    assert trace.status == "completed"
    assert trace.usage_total == UsageInfo(input_tokens=460, output_tokens=78)

    # The model saw lookup_order from the first iteration, then spent two
    # iterations on FindSkills / ActivateSkill before calling it.
    assert [iteration.index for iteration in trace.iterations] == [0, 1, 2, 3]
    assert trace.iterations[0].advertised_tools == ["lookup_order", "FindSkills", "ActivateSkill"]
    assert trace.iterations[0].advertised_skills == ["order-lookup"]
    assert trace.iterations[0].active_skill is None
    assert trace.iterations[2].active_skill == "order-lookup"
    assert trace.iterations[2].advertised_tools == ["lookup_order"]
    assert [call.name for call in trace.tool_calls] == ["FindSkills", "ActivateSkill", "lookup_order"]
    assert trace.tool_calls[2].iteration == 2
    assert trace.tool_calls[2].status == "completed"

    (skill,) = trace.skills
    assert skill.name == "order-lookup"
    assert skill.mode == "activated"
    assert skill.activation_iteration == 1
    assert skill.activation_tool_call_id == "c2"
    assert skill.allowed_tools == ["lookup_order"]

    finding = diagnose_late_tool_call(trace, "lookup_order")
    assert finding is not None
    assert finding.first_call_iteration == 2
    assert finding.iterations_before_call == 2
    assert finding.wasted_tokens == 210  # iterations 0 and 1: 90 + 120
    assert finding.advertised_before_call is True
    assert finding.reason == "tool was available but called late"

    # Existing surfaces remain available alongside the new trace.
    assert response.message.trace is not None
    assert len(response.message.trace) == 4


# endregion: diagnosis
