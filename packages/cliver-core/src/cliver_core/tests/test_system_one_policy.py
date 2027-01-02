"""SystemOnePolicy and SystemOneRouter — core auto decisions, offline."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from cliver_core.bindings import ModelBinding
from cliver_core.errors import ProviderError
from cliver_core.skill import Skill
from cliver_core.system_one import (
    Choice,
    ChoiceAnswer,
    Noul,
    NoulAnswer,
    SystemOnePolicy,
    SystemOneResult,
    SystemOneRouter,
)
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


def _tool(name: str, description: str = "description", **kwargs: Any) -> CLIverTool:
    return CLIverTool(
        name=name,
        description=description,
        parameters={},
        execute=lambda **_kwargs: [{"text": "ok"}],
        **kwargs,
    )


def _skill(name: str) -> Skill:
    return Skill(name=name, description=f"{name} description", body=f"{name} body", base_dir=Path("."))


def _router(model: _FakeDecisionModel, **policy_kwargs: Any) -> SystemOneRouter:
    binding = ModelBinding.system_one(model="decision-model-preview", provider=model)
    return SystemOneRouter(binding=binding, policy=SystemOnePolicy(**policy_kwargs))


def test_policy_defaults_are_thresholded_and_validated() -> None:
    policy = SystemOnePolicy()

    assert (policy.min_mcp_servers, policy.min_tools, policy.min_skills) == (3, 10, 5)
    assert (policy.top_k_mcp_servers, policy.top_k_tools, policy.top_k_skills) == (3, 10, 5)
    assert policy.close_read is None

    with pytest.raises(ValueError):
        SystemOnePolicy(top_k_tools=0)
    with pytest.raises(ValueError):
        SystemOnePolicy(fit_threshold=1.5)
    with pytest.raises(ValueError):
        SystemOnePolicy(timeout=0)
    with pytest.raises(ValueError):
        SystemOnePolicy(shortlist=2, top_k_tools=3)
    with pytest.raises(ValueError):
        SystemOnePolicy(shortlist=16, close_read=True)


@pytest.mark.asyncio
async def test_router_default_thresholds_skip_simple_inventories() -> None:
    model = _FakeDecisionModel()
    router = _router(model)

    servers = {f"server_{index}": [_tool(f"mcp__server_{index}__tool")] for index in range(2)}
    tools = [_tool(f"tool_{index}") for index in range(5)]
    skills = [_skill(f"skill_{index}") for index in range(3)]

    assert (await router.select_mcp_servers(servers, "pick")).outcome == "skipped"
    assert (await router.select_tools(tools, "pick")).outcome == "skipped"
    assert (await router.select_skills(skills, "pick")).outcome == "skipped"
    assert model.calls == []


@pytest.mark.asyncio
async def test_router_selects_tools_and_skills_and_runs_even_under_top_k() -> None:
    model = _FakeDecisionModel(scores={"tool_a": 0.9, "tool_b": 0.1, "skill_a": 0.2, "skill_b": 0.8})
    router = _router(
        model,
        min_mcp_servers=1,
        min_tools=1,
        min_skills=1,
        top_k_tools=1,
        top_k_skills=1,
        close_read=False,
    )

    selected_tools = await router.select_tools([_tool("tool_a"), _tool("tool_b")], "pick")
    selected_skills = await router.select_skills([_skill("skill_a"), _skill("skill_b")], "pick")

    assert selected_tools.outcome == "selected"
    assert [tool.name for tool in selected_tools.selected] == ["tool_a"]
    assert selected_tools.candidate_count == 2
    assert selected_skills.outcome == "selected"
    assert [skill.name for skill in selected_skills.selected] == ["skill_b"]
    assert len(model.calls) == 2  # explicit min=1: two candidates still trigger the model


@pytest.mark.asyncio
async def test_router_uses_a_decision_even_when_default_top_k_would_cover_all_candidates() -> None:
    model = _FakeDecisionModel()
    router = _router(model, min_tools=1, close_read=False)

    decision = await router.select_tools([_tool("tool_a"), _tool("tool_b")], "pick")

    assert decision.outcome == "selected"
    assert [tool.name for tool in decision.selected] == ["tool_a", "tool_b"]
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_router_skips_singletons_and_empty_queries_without_calling_the_model() -> None:
    model = _FakeDecisionModel()
    router = _router(model, min_tools=1, close_read=False)

    singleton = await router.select_tools([_tool("only")], "pick")
    blank = await router.select_tools([_tool("a"), _tool("b")], "   ")

    assert singleton.outcome == "skipped"
    assert [tool.name for tool in singleton.selected] == ["only"]
    assert blank.outcome == "skipped"
    assert "empty query" in (blank.reason or "")
    assert [tool.name for tool in blank.selected] == ["a", "b"]
    assert model.calls == []


@pytest.mark.asyncio
async def test_router_fails_open_on_provider_error() -> None:
    model = _FakeDecisionModel()
    model.error = ProviderError("unavailable", retryable=True)
    router = _router(model, min_tools=1, close_read=False)
    tools = [_tool("a"), _tool("b")]

    decision = await router.select_tools(tools, "pick")

    assert decision.outcome == "fallback"
    assert decision.selected == tools
    assert "unavailable" in (decision.reason or "")


@pytest.mark.asyncio
async def test_router_fails_open_on_duplicate_candidate_names() -> None:
    model = _FakeDecisionModel()
    router = _router(model, min_tools=1, close_read=False)
    tools = [_tool("dup", "first"), _tool("dup", "second")]

    decision = await router.select_tools(tools, "pick")

    assert decision.outcome == "fallback"
    assert decision.selected == tools
    assert "duplicate" in (decision.reason or "")
    assert model.calls == []


@pytest.mark.asyncio
async def test_router_selects_mcp_servers_with_tool_summaries() -> None:
    model = _FakeDecisionModel(scores={"docs": 0.9, "billing": 0.1})
    router = _router(model, min_mcp_servers=1, top_k_mcp_servers=1, close_read=False)
    servers = {
        "docs": [_tool("mcp__docs__search", "Search documentation")],
        "billing": [_tool("mcp__billing__invoice", "Read invoices")],
    }

    decision = await router.select_mcp_servers(servers, "find documentation")

    assert decision.outcome == "selected"
    assert decision.selected == ["docs"]
    assert decision.candidate_count == 2
    (call,) = model.calls
    (question,) = call["questions"].values()
    assert isinstance(question, Choice)
    assert set(question.criteria) == {"docs", "billing"}
    assert "mcp__docs__search" in question.criteria["docs"]
    assert "Search documentation" in question.criteria["docs"]


@pytest.mark.asyncio
async def test_router_server_selection_skips_single_or_empty_inventory() -> None:
    model = _FakeDecisionModel()
    router = _router(model)

    single = await router.select_mcp_servers({"docs": [_tool("mcp__docs__search")]}, "query")
    empty = await router.select_mcp_servers({}, "query")

    assert single.outcome == "skipped"
    assert single.selected == ["docs"]
    assert empty.outcome == "skipped"
    assert empty.selected == []
    assert model.calls == []
