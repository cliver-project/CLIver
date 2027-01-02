"""AgentCore System One auto decisions — MCP servers, tools, skills, constraints."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from cliver_core import AgentCore, ModelBinding, ModelBindings, Skill, SkillManager, SystemOnePolicy
from cliver_core.errors import ProviderError
from cliver_core.messages import CLIverMessage, CLIverMessageChunk
from cliver_core.provider import CLIverRequest, CLIverResponse, Provider
from cliver_core.system_one import Choice, ChoiceAnswer, Noul, NoulAnswer, SystemOneResult
from cliver_core.tool import CLIverTool


class _FakeDecisionModel:
    def __init__(self, *, scores: dict[str, float] | None = None, fits: dict[str, float] | None = None) -> None:
        self.scores = scores or {}
        self.fits = fits or {}
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None

    async def system_one(self, *, state: str, questions: dict, model: str, **options) -> SystemOneResult:
        self.calls.append({"state": state, "questions": questions, "model": model, "options": options})
        if self.error is not None:
            raise self.error
        answers = {}
        for name, question in questions.items():
            if isinstance(question, Choice):
                raw = {label: self.scores.get(label, 0.01) for label in question.criteria}
                total = sum(raw.values())
                probabilities = {label: value / total for label, value in raw.items()}
                best = max(probabilities, key=probabilities.get)
                answers[name] = ChoiceAnswer(choice=best, probabilities=probabilities, confidence=probabilities[best])
            elif isinstance(question, Noul):
                match = re.search(r"'([^']+)'", question.instructions)
                assert match is not None, question.instructions
                answers[name] = NoulAnswer(noul=self.fits.get(match.group(1), 0.8))
            else:  # pragma: no cover
                raise AssertionError(question)
        return SystemOneResult(answers=answers)


class _ScriptedProvider(Provider):
    protocol = "openai"
    brand = "scripted-chat"

    def __init__(self, text: str = "done") -> None:
        super().__init__(api_key="", base_url="")
        self.text = text
        self.requests: list[CLIverRequest] = []

    async def chat(self, request: CLIverRequest) -> CLIverResponse:
        self.requests.append(request)
        return CLIverResponse(message=CLIverMessage(role="assistant", content=self.text))

    async def stream(self, request):  # pragma: no cover
        raise AssertionError("stream() is not used here")


class _StreamingProvider(_ScriptedProvider):
    async def chat(self, request: CLIverRequest) -> CLIverResponse:  # pragma: no cover
        raise AssertionError("chat() is not used here")

    async def stream(self, request):
        self.requests.append(request)
        yield CLIverMessageChunk(native={"role": "assistant", "content": self.text})


class _FakeMCPClient:
    def __init__(self, groups: dict[str, list[CLIverTool]]) -> None:
        self.groups = groups
        self.started = False

    async def start(self) -> None:
        self.started = True

    async def get_tools_by_server(self, servers=None):
        if servers is None:
            return {name: list(tools) for name, tools in self.groups.items()}
        return {name: list(self.groups[name]) for name in servers if name in self.groups}

    async def get_tools(self, servers=None):
        groups = await self.get_tools_by_server(servers=servers)
        return [tool for tools in groups.values() for tool in tools]


def _tool(name: str, description: str = "tool description", **kwargs: Any) -> CLIverTool:
    return CLIverTool(
        name=name, description=description, parameters={}, execute=lambda **_k: [{"text": "ok"}], **kwargs
    )


def _write_skill(root: Path, name: str, description: str) -> None:
    skill_dir = root / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n# {name}\n\n{description}\n",
        encoding="utf-8",
    )


def _agent(
    *,
    decision: _FakeDecisionModel | None = None,
    tools: list[CLIverTool] | None = None,
    mcp_client=None,
    skill_manager=None,
    use_system_one: bool = True,
    policy: SystemOnePolicy | None = None,
    **kwargs: Any,
) -> tuple[AgentCore, _ScriptedProvider]:
    chat = _ScriptedProvider()
    system_one = None
    if decision is not None:
        system_one = ModelBinding.system_one(model="decision-model-preview", provider=decision)
    bindings = ModelBindings(llm=ModelBinding.llm(model="chat-model", provider=chat), system_one=system_one)
    agent = AgentCore(
        bindings,
        builtin_tools=list(tools or []),
        mcp_client=mcp_client,
        skill_manager=skill_manager,
        use_system_one=use_system_one,
        system_one_policy=policy,
        **kwargs,
    )
    return agent, chat


def _active_policy(**kwargs: Any) -> SystemOnePolicy:
    """A policy that activates every stage for small test inventories."""
    defaults = {"min_mcp_servers": 1, "min_tools": 1, "min_skills": 1}
    return SystemOnePolicy(**{**defaults, **kwargs})


@pytest.mark.asyncio
async def test_use_system_one_filters_tools_and_records_decision() -> None:
    decision = _FakeDecisionModel(scores={"tool_a": 0.1, "tool_b": 0.9})
    agent, chat = _agent(
        decision=decision,
        tools=[_tool("tool_a"), _tool("tool_b")],
        policy=_active_policy(top_k_tools=1, close_read=False),
    )

    response = await agent.chat("choose a tool")

    assert response.trace is not None
    assert [tool.name for tool in chat.requests[0].tools] == ["tool_b"]
    assert response.trace.iterations[0].advertised_tools == ["tool_b"]
    (record,) = response.trace.decisions
    assert record.stage == "tools"
    assert record.outcome == "selected"
    assert record.candidate_count == 2
    assert record.selected == ["tool_b"]


@pytest.mark.asyncio
async def test_flag_without_system_one_binding_is_a_no_op() -> None:
    agent, chat = _agent(decision=None, tools=[_tool("tool_a"), _tool("tool_b")])

    response = await agent.chat("go")

    assert response.trace is not None
    assert response.trace.decisions == []
    assert [tool.name for tool in chat.requests[0].tools] == ["tool_a", "tool_b"]


@pytest.mark.asyncio
async def test_default_thresholds_skip_simple_context(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    for name in ("alpha", "beta", "gamma"):
        _write_skill(root, name, f"{name} skill")
    groups = {
        "docs": [_tool("mcp__docs__search", "Search docs")],
        "weather": [_tool("mcp__weather__forecast", "Read forecasts")],
    }
    decision = _FakeDecisionModel(scores={"docs": 0.9})
    tools = [_tool(f"tool_{index}") for index in range(5)]
    agent, chat = _agent(
        decision=decision,
        tools=tools,
        mcp_client=_FakeMCPClient(groups),
        skill_manager=SkillManager(sources=[root]),
    )

    response = await agent.chat("simple request")

    assert response.trace is not None
    assert decision.calls == []
    records = {record.stage: record for record in response.trace.decisions}
    assert set(records) == {"mcp_servers", "tools", "skills"}
    assert all(record.outcome == "skipped" for record in records.values())
    assert records["mcp_servers"].candidate_count == 2
    assert records["tools"].candidate_count == 7
    assert records["skills"].candidate_count == 3
    advertised = {tool.name for tool in chat.requests[0].tools}
    for tool in (*tools, *groups["docs"], *groups["weather"]):
        assert tool.name in advertised
    system_prompt = next(message.content for message in chat.requests[0].messages if message.role == "system")
    for name in ("alpha", "beta", "gamma"):
        assert f"- {name}:" in system_prompt


def test_policy_without_flag_is_rejected() -> None:
    bindings = ModelBindings(llm=ModelBinding.llm(model="chat", provider=_ScriptedProvider()))
    with pytest.raises(ValueError, match="use_system_one"):
        AgentCore(bindings, system_one_policy=SystemOnePolicy())


@pytest.mark.asyncio
async def test_system_one_selects_skills_and_preserves_skill_control_tools(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    _write_skill(root, "alpha", "Alpha skill")
    _write_skill(root, "beta", "Beta skill")
    decision = _FakeDecisionModel(scores={"alpha": 0.1, "beta": 0.9})
    manager = SkillManager(sources=[root])
    agent, chat = _agent(
        decision=decision,
        tools=[_tool("tool_a")],
        skill_manager=manager,
        policy=_active_policy(top_k_skills=1, close_read=False),
    )

    response = await agent.chat("use the beta skill")

    assert response.trace is not None
    assert [tool.name for tool in chat.requests[0].tools] == ["tool_a", "FindSkills", "ActivateSkill"]
    system_prompt = next(message.content for message in chat.requests[0].messages if message.role == "system")
    assert "- beta:" in system_prompt
    assert "- alpha:" not in system_prompt
    skills_record = next(record for record in response.trace.decisions if record.stage == "skills")
    assert skills_record.outcome == "selected"
    assert skills_record.selected == ["beta"]


@pytest.mark.asyncio
async def test_pinned_run_skill_skips_skill_selection_and_respects_allowlist(tmp_path: Path) -> None:
    decision = _FakeDecisionModel(scores={"tool_a": 0.9, "tool_b": 0.1})
    skill = Skill(
        name="pinned",
        description="Pinned skill",
        body="Use tool_a.",
        base_dir=tmp_path,
        allowed_tools=["tool_a"],
    )
    agent, chat = _agent(
        decision=decision,
        tools=[_tool("tool_a"), _tool("tool_b")],
        policy=_active_policy(top_k_tools=1, close_read=False),
    )

    response = await agent.run_skill(skill, "go")

    assert response.trace is not None
    assert [tool.name for tool in chat.requests[0].tools] == ["tool_a"]
    assert [record.stage for record in response.trace.decisions] == ["tools"]  # pinned: no skill stage
    assert response.trace.decisions[0].outcome == "skipped"
    assert response.trace.skills[0].mode == "pinned"


@pytest.mark.asyncio
async def test_mcp_server_selection_narrows_tools_and_respects_allowlist() -> None:
    groups = {
        "docs": [_tool("mcp__docs__search", "Search docs")],
        "billing": [_tool("mcp__billing__invoice", "Read invoices")],
    }
    mcp = _FakeMCPClient(groups)
    decision = _FakeDecisionModel(scores={"docs": 0.9, "billing": 0.1})
    agent, chat = _agent(
        decision=decision,
        mcp_client=mcp,
        policy=_active_policy(top_k_mcp_servers=1, close_read=False),
    )

    response = await agent.chat("find documentation")

    assert mcp.started is True
    assert [tool.name for tool in chat.requests[0].tools] == ["mcp__docs__search"]
    assert response.trace is not None
    server_record = next(record for record in response.trace.decisions if record.stage == "mcp_servers")
    assert server_record.outcome == "selected"
    assert server_record.selected == ["docs"]

    # An explicit empty allowlist still means no servers, never all servers.
    empty_agent, empty_chat = _agent(
        decision=_FakeDecisionModel(scores={"docs": 0.9}),
        mcp_client=_FakeMCPClient(groups),
        policy=SystemOnePolicy(close_read=False),
    )
    await empty_agent.chat("find documentation", mcp_servers=[])
    assert not empty_chat.requests[0].tools


@pytest.mark.asyncio
async def test_mcp_allowlist_and_tool_filter_bound_server_selection() -> None:
    groups = {
        "docs": [_tool("mcp__docs__search", "Search docs")],
        "billing": [_tool("mcp__billing__invoice", "Read invoices")],
        "weather": [_tool("mcp__weather__forecast", "Read forecasts")],
    }
    decision = _FakeDecisionModel(scores={"docs": 0.9, "weather": 0.8, "billing": 0.1})
    agent, chat = _agent(
        decision=decision,
        mcp_client=_FakeMCPClient(groups),
        policy=_active_policy(top_k_mcp_servers=1, close_read=False),
    )

    await agent.chat("find documentation", mcp_servers=["docs", "weather"])

    assert [tool.name for tool in chat.requests[0].tools] == ["mcp__docs__search"]
    first_question = next(iter(decision.calls[0]["questions"].values()))
    assert set(first_question.criteria) == {"docs", "weather"}

    filtered_decision = _FakeDecisionModel(scores={"weather": 0.9})
    filtered_agent, filtered_chat = _agent(
        decision=filtered_decision,
        mcp_client=_FakeMCPClient(groups),
        policy=_active_policy(top_k_mcp_servers=1, close_read=False),
    )
    await filtered_agent.chat(
        "find documentation",
        mcp_servers=["docs", "weather"],
        tool_filter=lambda tool: tool.name != "mcp__docs__search",
    )

    assert [tool.name for tool in filtered_chat.requests[0].tools] == ["mcp__weather__forecast"]
    assert filtered_decision.calls == []


@pytest.mark.asyncio
async def test_explicit_selectors_take_precedence_over_auto_mode() -> None:
    decision = _FakeDecisionModel(scores={"tool_a": 0.1, "tool_b": 0.9})
    agent, chat = _agent(
        decision=decision,
        tools=[_tool("tool_a"), _tool("tool_b")],
        tool_selector=lambda tools, query: tools[:1],
    )

    response = await agent.chat("go")

    assert response.trace is not None
    assert [tool.name for tool in chat.requests[0].tools] == ["tool_a"]
    assert decision.calls == []
    (record,) = response.trace.decisions
    assert record.stage == "tools"
    assert record.outcome == "skipped"
    assert record.reason == "tool_selector owns tool selection"


@pytest.mark.asyncio
async def test_candidate_selector_owns_both_auto_surfaces(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    _write_skill(root, "alpha", "Alpha skill")
    _write_skill(root, "beta", "Beta skill")
    decision = _FakeDecisionModel(scores={"tool_a": 0.1, "tool_b": 0.9})
    chosen: dict[str, str] = {}

    def candidate_selector(tools, skills, query):
        chosen["skill"] = skills[0].name
        return tools[:1], skills[:1]

    agent, chat = _agent(
        decision=decision,
        tools=[_tool("tool_a"), _tool("tool_b")],
        skill_manager=SkillManager(sources=[root]),
        candidate_selector=candidate_selector,
    )

    response = await agent.chat("go")

    assert response.trace is not None
    assert [tool.name for tool in chat.requests[0].tools][:1] == ["tool_a"]
    system_prompt = next(message.content for message in chat.requests[0].messages if message.role == "system")
    assert f"- {chosen['skill']}:" in system_prompt
    assert all(f"- {name}:" not in system_prompt for name in ("alpha", "beta") if name != chosen["skill"])
    assert decision.calls == []
    records = {record.stage: record for record in response.trace.decisions}
    assert records["tools"].outcome == "skipped"
    assert records["tools"].reason == "candidate_selector owns tool selection"
    assert records["skills"].outcome == "skipped"
    assert records["skills"].reason == "candidate_selector owns skill selection"


@pytest.mark.asyncio
async def test_skill_selector_owns_skills_while_tools_still_auto_select(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    _write_skill(root, "alpha", "Alpha skill")
    _write_skill(root, "beta", "Beta skill")
    decision = _FakeDecisionModel(scores={"tool_a": 0.1, "tool_b": 0.9})
    agent, chat = _agent(
        decision=decision,
        tools=[_tool("tool_a"), _tool("tool_b")],
        skill_manager=SkillManager(sources=[root]),
        skill_selector=lambda skills, query: [skill for skill in skills if skill.name == "alpha"],
        policy=_active_policy(top_k_tools=1, close_read=False),
    )

    response = await agent.chat("go")

    assert response.trace is not None
    advertised = [tool.name for tool in chat.requests[0].tools]
    assert advertised[:1] == ["tool_b"]
    assert "FindSkills" in advertised and "ActivateSkill" in advertised
    system_prompt = next(message.content for message in chat.requests[0].messages if message.role == "system")
    assert "- alpha:" in system_prompt
    assert "- beta:" not in system_prompt
    records = {record.stage: record for record in response.trace.decisions}
    assert records["tools"].outcome == "selected"
    assert records["skills"].outcome == "skipped"
    assert records["skills"].reason == "skill_selector owns skill selection"
    assert len(decision.calls) == 1


@pytest.mark.asyncio
async def test_failure_in_one_stage_does_not_skip_later_stages(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    _write_skill(root, "alpha", "Alpha skill")
    _write_skill(root, "beta", "Beta skill")

    class FailFirstDecisionModel(_FakeDecisionModel):
        async def system_one(self, *, state: str, questions: dict, model: str, **options):
            if not self.calls:
                self.calls.append({"state": state, "questions": questions, "model": model, "options": options})
                raise ProviderError("decision unavailable first", retryable=True)
            return await super().system_one(state=state, questions=questions, model=model, **options)

    decision = FailFirstDecisionModel(scores={"alpha": 0.1, "beta": 0.9})
    agent, chat = _agent(
        decision=decision,
        tools=[_tool("tool_a"), _tool("tool_b")],
        skill_manager=SkillManager(sources=[root]),
        policy=_active_policy(top_k_tools=1, top_k_skills=1, close_read=False),
    )

    response = await agent.chat("go")

    assert response.trace is not None
    assert [tool.name for tool in chat.requests[0].tools][:2] == ["tool_a", "tool_b"]
    system_prompt = next(message.content for message in chat.requests[0].messages if message.role == "system")
    assert "- beta:" in system_prompt
    assert "- alpha:" not in system_prompt
    outcomes = {record.stage: record.outcome for record in response.trace.decisions}
    assert outcomes == {"tools": "fallback", "skills": "selected"}


@pytest.mark.asyncio
async def test_tool_filter_is_hard_and_system_one_failure_falls_back() -> None:
    decision = _FakeDecisionModel(scores={"tool_b": 0.9})
    agent, chat = _agent(
        decision=decision,
        tools=[_tool("tool_a"), _tool("tool_b")],
        policy=_active_policy(top_k_tools=1, close_read=False),
    )

    await agent.chat("go", tool_filter=lambda tool: tool.name != "tool_b")

    assert [tool.name for tool in chat.requests[0].tools] == ["tool_a"]
    assert all("tool_b" not in call["questions"]["tools_0"].criteria for call in decision.calls)

    failing = _FakeDecisionModel()
    failing.error = ProviderError("decision unavailable", retryable=True)
    fallback_agent, fallback_chat = _agent(
        decision=failing,
        tools=[_tool("tool_a"), _tool("tool_b")],
        policy=_active_policy(top_k_tools=1, close_read=False),
    )
    response = await fallback_agent.chat("go")

    assert response.trace is not None
    assert [tool.name for tool in fallback_chat.requests[0].tools] == ["tool_a", "tool_b"]
    assert response.trace.decisions[0].outcome == "fallback"
    assert "decision unavailable" in (response.trace.decisions[0].reason or "")


@pytest.mark.asyncio
async def test_streaming_trace_carries_decisions() -> None:
    chat = _StreamingProvider()
    decision = _FakeDecisionModel(scores={"tool_b": 0.9})
    bindings = ModelBindings(
        llm=ModelBinding.llm(model="chat-model", provider=chat),
        system_one=ModelBinding.system_one(model="decision-model-preview", provider=decision),
    )
    agent = AgentCore(
        bindings,
        builtin_tools=[_tool("tool_a"), _tool("tool_b")],
        use_system_one=True,
        system_one_policy=_active_policy(top_k_tools=1, close_read=False),
    )

    chunks = [chunk async for chunk in agent.stream("go")]

    trace = next(chunk.trace for chunk in chunks if chunk.trace is not None)
    assert trace.decisions[0].stage == "tools"
    assert trace.decisions[0].selected == ["tool_b"]
    assert trace.iterations[0].advertised_tools == ["tool_b"]
