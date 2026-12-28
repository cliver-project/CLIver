"""Diagnose delayed tool calls from AgentRunTrace.

Run it:

    python samples/blog/run_trace/run_trace.py
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from cliver_core import (
    AgentCore,
    AgentRunTrace,
    CLIverMessage,
    ModelBinding,
    ModelBindings,
    ToolCall,
    UsageInfo,
)
from cliver_core.provider import CLIverRequest, CLIverResponse, Provider
from cliver_core.skill import SkillManager
from cliver_core.tool import tool


# region: tool
@tool(name="lookup_order", description="Look up the status of an order by id.")
def lookup_order(order_id: str) -> str:
    return f"{order_id}: shipped, arriving Friday"


# endregion: tool


# region: script
class ScriptedProvider(Provider):
    """Replay prepared responses and record every request."""

    protocol = "openai"
    brand = "scripted"

    def __init__(self, responses: Sequence[CLIverResponse]) -> None:
        super().__init__(api_key="", base_url="")
        self._responses = list(responses)
        self.requests: list[CLIverRequest] = []

    async def chat(self, request: CLIverRequest) -> CLIverResponse:
        self.requests.append(request)
        return self._responses.pop(0)

    async def stream(self, request):  # pragma: no cover
        raise AssertionError("stream() is not used in this sample")


# endregion: script


# region: agent
def _response(
    *,
    text: str | None = None,
    calls: Sequence[tuple[str, str, dict]] = (),
    usage: tuple[int, int],
) -> CLIverResponse:
    return CLIverResponse(
        message=CLIverMessage(
            role="assistant",
            content=text,
            tool_calls=[ToolCall(id=call_id, name=name, args=args) for call_id, name, args in calls] or None,
        ),
        usage=UsageInfo(input_tokens=usage[0], output_tokens=usage[1]),
    )


def build_agent() -> AgentCore:
    provider = ScriptedProvider(
        [
            _response(calls=[("c1", "FindSkills", {"query": "order lookup"})], usage=(80, 10)),
            _response(calls=[("c2", "ActivateSkill", {"name": "order-lookup"})], usage=(100, 20)),
            _response(calls=[("c3", "lookup_order", {"order_id": "A-1042"})], usage=(120, 18)),
            _response(text="Order A-1042 shipped, arriving Friday.", usage=(160, 30)),
        ]
    )
    skills = SkillManager(sources=[Path(__file__).parent / "skills"])
    return AgentCore(
        ModelBindings(llm=ModelBinding.llm(model="scripted-model", provider=provider)),
        builtin_tools=[lookup_order],
        skill_manager=skills,
    )


# endregion: agent


# region: diagnose
@dataclass
class ToolTimingFinding:
    tool: str
    first_call_iteration: int | None
    iterations_before_call: int
    wasted_tokens: int
    advertised_before_call: bool
    reason: str


def diagnose_late_tool_call(
    trace: AgentRunTrace,
    tool_name: str,
    *,
    expected_by_iteration: int = 0,
) -> ToolTimingFinding | None:
    calls = [call for call in trace.tool_calls if call.name == tool_name]
    call_iterations = [call.iteration for call in calls if call.iteration is not None]
    first_call = min(call_iterations, default=None)
    if first_call is not None and first_call <= expected_by_iteration:
        return None

    before = [iteration for iteration in trace.iterations if first_call is None or iteration.index < first_call]
    advertised_before = any(tool_name in iteration.advertised_tools for iteration in before)
    if first_call is None and not advertised_before:
        reason = "tool was never advertised"
    elif first_call is None:
        reason = "tool was advertised but never called"
    elif not advertised_before:
        reason = "tool became available only after earlier iterations"
    else:
        reason = "tool was available but called late"
    return ToolTimingFinding(
        tool=tool_name,
        first_call_iteration=first_call,
        iterations_before_call=len(before),
        wasted_tokens=sum(iteration.usage.total_tokens for iteration in before if iteration.usage is not None),
        advertised_before_call=advertised_before,
        reason=reason,
    )


# endregion: diagnose


# region: run
async def run() -> None:
    agent = build_agent()
    try:
        response = await agent.chat("Check order A-1042 and summarize its status.", run_id="order-trace-1")
    finally:
        await agent.aclose()

    trace = response.trace
    assert trace is not None
    print(f"run_id: {trace.run_id}")
    print(f"answer: {response.message.content}")
    print(f"iterations: {len(trace.iterations)}")
    for iteration in trace.iterations:
        calls = [call.name for call in trace.tool_calls if call.iteration == iteration.index]
        print(
            f"  [{iteration.index}] active_skill={iteration.active_skill or '-'} "
            f"tools={len(iteration.advertised_tools)} calls={','.join(calls) or '-'}"
        )
    finding = diagnose_late_tool_call(trace, "lookup_order")
    if finding is not None:
        print(
            f"late: {finding.tool} first called at iteration {finding.first_call_iteration}; "
            f"{finding.iterations_before_call} iteration(s) and {finding.wasted_tokens} token(s) before "
            f"(advertised before call: {finding.advertised_before_call}; {finding.reason})"
        )
    for skill in trace.skills:
        print(
            f"skill: {skill.name} {skill.mode} at iteration {skill.activation_iteration} "
            f"allowed={','.join(skill.allowed_tools)}"
        )


# endregion: run


async def main() -> None:
    await run()


if __name__ == "__main__":
    asyncio.run(main())
