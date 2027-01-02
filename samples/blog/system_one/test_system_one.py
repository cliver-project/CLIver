"""System One narrows MCP servers, tools, and skills before the main model runs."""

from __future__ import annotations

from pathlib import Path

from cliver_core import SystemOnePolicy
from system_one import (
    LOCAL_TOOLS,
    MCP_SERVERS,
    PROMPT,
    FakeMCPClient,
    ScriptedDecisionModel,
    build_agent,
    build_decision_model,
)


# region: selection
async def test_decisions_narrow_servers_tools_and_skills() -> None:
    decision = build_decision_model()
    agent, chat = build_agent(decision)
    try:
        response = await agent.chat(PROMPT, run_id="system-one-demo")
    finally:
        await agent.aclose()

    trace = response.trace
    assert trace is not None
    # Each stage makes two requests: a wide pass and a close read.
    assert decision.calls == 6

    records = {record.stage: record for record in trace.decisions}
    assert records["mcp_servers"].outcome == "selected"
    assert records["mcp_servers"].candidate_count == 4
    assert records["mcp_servers"].selected == ["docs"]
    assert records["tools"].outcome == "selected"
    assert records["tools"].candidate_count == 12
    assert records["tools"].selected == ["mcp__docs__search", "mcp__docs__read_page", "mcp__docs__find_endpoint"]
    assert records["skills"].outcome == "selected"
    assert records["skills"].candidate_count == 6
    assert records["skills"].selected == ["api-docs", "error-lookup"]

    assert [tool.name for tool in chat.requests[0].tools or []] == [
        "mcp__docs__search",
        "mcp__docs__read_page",
        "mcp__docs__find_endpoint",
        "FindSkills",
        "ActivateSkill",
    ]
    assert trace.iterations[0].advertised_skills == ["api-docs", "error-lookup"]


# endregion: selection


# region: thresholds
def _write_small_skills(root: Path) -> None:
    for name in ("api-docs", "billing", "calendar"):
        skill_dir = root / name
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {name} skill\n---\n\n# {name}\n",
            encoding="utf-8",
        )


async def test_default_thresholds_skip_a_small_inventory(tmp_path: Path) -> None:
    _write_small_skills(tmp_path)
    groups = {
        "docs": [MCP_SERVERS["docs"][0]],
        "weather": [MCP_SERVERS["weather"][0]],
    }
    decision = ScriptedDecisionModel({})
    agent, _chat = build_agent(
        decision,
        skills_dir=tmp_path,
        mcp_client=FakeMCPClient(groups),
        policy=SystemOnePolicy(),
    )
    try:
        response = await agent.chat("A simple request.")
    finally:
        await agent.aclose()

    trace = response.trace
    assert trace is not None
    assert decision.calls == 0
    records = {record.stage: record for record in trace.decisions}
    assert all(record.outcome == "skipped" for record in records.values())
    assert records["mcp_servers"].candidate_count == 2
    assert records["tools"].candidate_count == len(LOCAL_TOOLS) + 2
    assert records["skills"].candidate_count == 3


# endregion: thresholds


# region: fallback
async def test_failed_decisions_keep_every_candidate() -> None:
    decision = build_decision_model(fail=True)
    agent, chat = build_agent(decision)
    try:
        response = await agent.chat(PROMPT)
    finally:
        await agent.aclose()

    trace = response.trace
    assert trace is not None
    assert decision.calls == 3
    assert [record.outcome for record in trace.decisions] == ["fallback", "fallback", "fallback"]
    assert all("unavailable" in (record.reason or "") for record in trace.decisions)

    advertised = {tool.name for tool in chat.requests[0].tools or []}
    assert "mcp__billing__invoice" in advertised
    assert "mcp__weather__forecast" in advertised
    assert "current_time" in advertised
    assert trace.iterations[0].advertised_skills == [
        "api-docs",
        "billing",
        "calendar",
        "email",
        "error-lookup",
        "weather",
    ]


# endregion: fallback
