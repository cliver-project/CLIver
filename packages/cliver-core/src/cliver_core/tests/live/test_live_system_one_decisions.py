"""Live: AgentCore auto System One decisions with the local laya model.

Uses a real in-process ``LocalSystemOneProvider(model="multilingual",
backend="laya")`` for every decision and a scripted chat provider for the
Re-Act loop, so no hosted API key is needed.  The local extra must be
installed (``make init-local`` or ``uv run --extra local-laya``); without it
the tests warn and skip.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from cliver_core import AgentCore, ModelBinding, ModelBindings, Skill, SkillManager, SystemOnePolicy
from cliver_core.errors import ProviderError
from cliver_core.local import LocalSystemOneProvider, local_system_one
from cliver_core.local.errors import LocalDependencyError, LocalDeviceError, LocalModelLoadError
from cliver_core.messages import CLIverMessage
from cliver_core.provider import CLIverRequest, CLIverResponse, Provider
from cliver_core.tests.live.support import LIVE_OFF_REASON, live_enabled, skip_with_warning
from cliver_core.tests.live.test_live_system_one import SKILL_NAMES, TOOL_NAMES, TOOLS, _write_skills
from cliver_core.tool import CLIverTool

pytestmark = pytest.mark.skipif(not live_enabled(), reason=LIVE_OFF_REASON)


class _ScriptedChatProvider(Provider):
    """A chat provider that records each request and finishes immediately."""

    protocol = "openai"
    brand = "scripted-chat"

    def __init__(self) -> None:
        super().__init__(api_key="", base_url="")
        self.requests: list[CLIverRequest] = []

    async def chat(self, request: CLIverRequest) -> CLIverResponse:
        self.requests.append(request)
        return CLIverResponse(message=CLIverMessage(role="assistant", content="Done."))

    async def stream(self, request: CLIverRequest):  # pragma: no cover
        raise AssertionError("stream() is not used here")
        yield  # pragma: no cover


class _FakeMCPClient:
    def __init__(self, groups: dict[str, list[CLIverTool]]) -> None:
        self.groups = groups
        self.started = False

    async def start(self) -> None:
        self.started = True

    async def get_tools_by_server(self, servers: list[str] | None = None) -> dict[str, list[CLIverTool]]:
        names = list(self.groups) if servers is None else [name for name in servers if name in self.groups]
        return {name: list(self.groups[name]) for name in names}

    async def get_tools(self, servers: list[str] | None = None) -> list[CLIverTool]:
        groups = await self.get_tools_by_server(servers=servers)
        return [tool for tools in groups.values() for tool in tools]


def _mcp_tool(name: str, description: str) -> CLIverTool:
    return CLIverTool(
        name=name,
        description=description,
        parameters={},
        execute=lambda **_kwargs: [{"text": "ok"}],
    )


async def _open_laya_provider() -> LocalSystemOneProvider:
    try:
        import laya  # noqa: F401
    except ImportError:
        skip_with_warning(
            "live verification skipped: the laya System One backend needs the local extra; "
            "install it with `uv run --extra local-laya` (or `make init-local`)"
        )
    provider = LocalSystemOneProvider(model="multilingual", backend="laya")
    try:
        await provider.preload()
    except (LocalDependencyError, LocalModelLoadError, LocalDeviceError) as exc:
        await provider.close()
        skip_with_warning(f"live verification skipped: local laya model unavailable ({exc})")
    return provider


def _bindings(provider: LocalSystemOneProvider, chat: _ScriptedChatProvider) -> ModelBindings:
    return ModelBindings(
        llm=ModelBinding.llm(model="scripted-chat", provider=chat),
        system_one=local_system_one(provider=provider),
    )


def _system_prompt(request: CLIverRequest) -> str:
    return next(message.content for message in request.messages if message.role == "system")


def _advertised_names(request: CLIverRequest) -> set[str]:
    return {tool.name for tool in request.tools or []}


def _visible_skills(prompt: str) -> set[str]:
    return {name for name in SKILL_NAMES if name in prompt}


@pytest.mark.asyncio
async def test_live_laya_selects_weather_and_finance_tools_and_skills(tmp_path: Path) -> None:
    provider = await _open_laya_provider()
    chat = _ScriptedChatProvider()
    agent = AgentCore(
        _bindings(provider, chat),
        builtin_tools=TOOLS,
        skill_manager=SkillManager([_write_skills(tmp_path)]),
        use_system_one=True,
        system_one_policy=SystemOnePolicy(min_tools=5, min_skills=4, top_k_tools=3, top_k_skills=2),
        run_timeout=180,
    )
    try:
        weather = await agent.chat("What is the weather in Beijing right now? Use a tool if one fits.")
        assert weather.trace is not None
        advertised = _advertised_names(chat.requests[-1]) - {"FindSkills", "ActivateSkill"}
        assert 0 < len(advertised) <= 3
        assert advertised <= TOOL_NAMES
        assert "query_weather" in advertised
        visible = _visible_skills(_system_prompt(chat.requests[-1]))
        assert 0 < len(visible) <= 2
        assert "weather-brief" in visible
        weather_decisions = {record.stage: record for record in weather.trace.decisions}
        assert weather_decisions["tools"].outcome == "selected"
        assert weather_decisions["skills"].outcome == "selected"

        finance = await agent.chat("Which stock is moving today? Look up the stock quote for AAPL.")
        assert finance.trace is not None
        advertised_finance = _advertised_names(chat.requests[-1]) - {"FindSkills", "ActivateSkill"}
        assert 0 < len(advertised_finance) <= 3
        assert advertised_finance <= TOOL_NAMES
        assert "query_stock" in advertised_finance
        visible_finance = _visible_skills(_system_prompt(chat.requests[-1]))
        assert 0 < len(visible_finance) <= 2
        assert "finance-report" in visible_finance
        finance_decisions = {record.stage: record for record in finance.trace.decisions}
        assert finance_decisions["tools"].outcome == "selected"
        assert finance_decisions["skills"].outcome == "selected"
    finally:
        await agent.aclose()
        await provider.close()


@pytest.mark.asyncio
async def test_live_laya_selects_the_relevant_mcp_server() -> None:
    groups = {
        "docs": [
            _mcp_tool("mcp__docs__search", "Search the documentation pages by keyword."),
            _mcp_tool("mcp__docs__read_page", "Read one documentation page by path."),
        ],
        "billing": [
            _mcp_tool("mcp__billing__invoice", "Read customer invoices and balances."),
            _mcp_tool("mcp__billing__refund", "Issue a refund for an invoice."),
        ],
        "calendar": [
            _mcp_tool("mcp__calendar__create_event", "Create a calendar meeting event."),
            _mcp_tool("mcp__calendar__list_events", "List calendar events for a day."),
        ],
    }
    provider = await _open_laya_provider()
    chat = _ScriptedChatProvider()
    agent = AgentCore(
        _bindings(provider, chat),
        mcp_client=_FakeMCPClient(groups),
        use_system_one=True,
        system_one_policy=SystemOnePolicy(min_mcp_servers=2, min_tools=1, top_k_mcp_servers=1, top_k_tools=5),
        run_timeout=180,
    )
    try:
        response = await agent.chat("Find the API documentation for rate limits.")

        assert response.trace is not None
        advertised = _advertised_names(chat.requests[-1])
        assert advertised == {"mcp__docs__search", "mcp__docs__read_page"}
        records = {record.stage: record for record in response.trace.decisions}
        assert records["mcp_servers"].outcome == "selected"
        assert records["mcp_servers"].selected == ["docs"]
        assert records["tools"].outcome == "selected"
        assert set(records["tools"].selected) == {"mcp__docs__search", "mcp__docs__read_page"}
    finally:
        await agent.aclose()
        await provider.close()


@pytest.mark.asyncio
async def test_live_laya_respects_hard_constraints(tmp_path: Path) -> None:
    groups = {
        "docs": [
            _mcp_tool("mcp__docs__search", "Search the documentation pages by keyword."),
            _mcp_tool("mcp__docs__read_page", "Read one documentation page by path."),
        ],
        "billing": [
            _mcp_tool("mcp__billing__invoice", "Read customer invoices and balances."),
        ],
    }
    provider = await _open_laya_provider()
    try:
        allowlist_chat = _ScriptedChatProvider()
        allowlist_agent = AgentCore(
            _bindings(provider, allowlist_chat),
            mcp_client=_FakeMCPClient(groups),
            use_system_one=True,
            system_one_policy=SystemOnePolicy(min_mcp_servers=0, min_tools=0, top_k_mcp_servers=1, top_k_tools=5),
            run_timeout=180,
        )
        try:
            await allowlist_agent.chat(
                "Read the latest billing invoice for account 42.",
                mcp_servers=["docs"],
            )
            assert _advertised_names(allowlist_chat.requests[-1]) == {
                "mcp__docs__search",
                "mcp__docs__read_page",
            }
        finally:
            await allowlist_agent.aclose()

        filter_chat = _ScriptedChatProvider()
        filter_agent = AgentCore(
            _bindings(provider, filter_chat),
            mcp_client=_FakeMCPClient(groups),
            use_system_one=True,
            system_one_policy=SystemOnePolicy(min_mcp_servers=0, min_tools=0, top_k_mcp_servers=1, top_k_tools=5),
            run_timeout=180,
        )
        try:
            await filter_agent.chat(
                "Search the documentation.",
                mcp_servers=["docs"],
                tool_filter=lambda tool: tool.name != "mcp__docs__search",
            )
            assert _advertised_names(filter_chat.requests[-1]) == {"mcp__docs__read_page"}
        finally:
            await filter_agent.aclose()

        pinned = Skill(
            name="stock-lookup",
            description="Look up a stock quote.",
            body="Use query_stock for stock quotes.",
            base_dir=tmp_path,
            allowed_tools=["query_stock"],
        )
        pinned_chat = _ScriptedChatProvider()
        pinned_agent = AgentCore(
            _bindings(provider, pinned_chat),
            builtin_tools=TOOLS,
            use_system_one=True,
            system_one_policy=SystemOnePolicy(min_tools=0, top_k_tools=3),
            run_timeout=180,
        )
        try:
            response = await pinned_agent.run_skill(pinned, "Look up the stock quote for AAPL.")
            assert response.trace is not None
            assert _advertised_names(pinned_chat.requests[-1]) == {"query_stock"}
            assert [record.stage for record in response.trace.decisions] == ["tools"]
            assert response.trace.decisions[0].outcome == "selected"
            assert response.trace.skills[0].mode == "pinned"
        finally:
            await pinned_agent.aclose()
    finally:
        await provider.close()


class _CountingLayaProvider(LocalSystemOneProvider):
    def __init__(self) -> None:
        super().__init__(model="multilingual", backend="laya")
        self.calls = 0

    async def system_one(self, *, state: Any, questions: dict, model: str, **options: Any):
        self.calls += 1
        return await super().system_one(state=state, questions=questions, model=model, **options)


@pytest.mark.asyncio
async def test_live_laya_default_thresholds_skip_simple_inventory(tmp_path: Path) -> None:
    provider = _CountingLayaProvider()
    try:
        await provider.preload()
    except (LocalDependencyError, LocalModelLoadError, LocalDeviceError) as exc:
        await provider.close()
        skip_with_warning(f"live verification skipped: local laya model unavailable ({exc})")
    root = tmp_path / "skills"
    for name in ("alpha", "beta", "gamma"):
        skill_dir = root / name
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {name} skill\n---\n\n# {name}\n",
            encoding="utf-8",
        )
    groups = {
        "docs": [_mcp_tool("mcp__docs__search", "Search the documentation pages by keyword.")],
        "weather": [_mcp_tool("mcp__weather__forecast", "Read the weather forecast.")],
    }
    tools = list(TOOLS[:5])
    chat = _ScriptedChatProvider()
    agent = AgentCore(
        _bindings(provider, chat),
        builtin_tools=tools,
        mcp_client=_FakeMCPClient(groups),
        skill_manager=SkillManager([root]),
        use_system_one=True,
        run_timeout=180,
    )
    try:
        response = await agent.chat("A simple request.")

        assert response.trace is not None
        assert provider.calls == 0
        records = {record.stage: record for record in response.trace.decisions}
        assert set(records) == {"mcp_servers", "tools", "skills"}
        assert all(record.outcome == "skipped" for record in records.values())
        assert records["mcp_servers"].candidate_count == 2
        assert records["tools"].candidate_count == 7
        assert records["skills"].candidate_count == 3
        advertised = _advertised_names(chat.requests[-1])
        for tool in (*tools, *groups["docs"], *groups["weather"]):
            assert tool.name in advertised
        system_prompt = _system_prompt(chat.requests[-1])
        for name in ("alpha", "beta", "gamma"):
            assert f"- {name}:" in system_prompt
    finally:
        await agent.aclose()
        await provider.close()


class _FailOnceLayaProvider(LocalSystemOneProvider):
    """Fail the first System One request, then answer with the real model."""

    def __init__(self) -> None:
        super().__init__(model="multilingual", backend="laya")
        self.failed = False

    async def system_one(self, *, state: Any, questions: dict, model: str, **options: Any):
        if not self.failed:
            self.failed = True
            raise ProviderError("injected decision failure", retryable=True)
        return await super().system_one(state=state, questions=questions, model=model, **options)


@pytest.mark.asyncio
async def test_live_laya_failure_in_one_stage_keeps_candidates_and_runs_later_stages(tmp_path: Path) -> None:
    provider = _FailOnceLayaProvider()
    try:
        await provider.preload()
    except (LocalDependencyError, LocalModelLoadError, LocalDeviceError) as exc:
        await provider.close()
        skip_with_warning(f"live verification skipped: local laya model unavailable ({exc})")
    chat = _ScriptedChatProvider()
    agent = AgentCore(
        _bindings(provider, chat),
        builtin_tools=TOOLS,
        skill_manager=SkillManager([_write_skills(tmp_path)]),
        use_system_one=True,
        system_one_policy=SystemOnePolicy(min_tools=1, min_skills=1, top_k_tools=1, top_k_skills=1),
        run_timeout=180,
    )
    try:
        response = await agent.chat("What is the weather in Beijing right now?")

        assert response.trace is not None
        advertised = _advertised_names(chat.requests[-1]) - {"FindSkills", "ActivateSkill"}
        assert advertised == TOOL_NAMES
        visible = _visible_skills(_system_prompt(chat.requests[-1]))
        assert len(visible) == 1
        outcomes = {record.stage: record.outcome for record in response.trace.decisions}
        assert outcomes == {"tools": "fallback", "skills": "selected"}
        fallback = next(record for record in response.trace.decisions if record.stage == "tools")
        assert "injected decision failure" in (fallback.reason or "")
    finally:
        await agent.aclose()
        await provider.close()
