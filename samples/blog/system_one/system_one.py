"""Narrow MCP servers, tools, and skills with a System One decision model.

Run it:

    python samples/blog/system_one/system_one.py
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cliver_core import AgentCore, CLIverMessage, ModelBinding, ModelBindings, SystemOnePolicy
from cliver_core.errors import ProviderError
from cliver_core.provider import CLIverRequest, CLIverResponse, Provider
from cliver_core.skill import SkillManager
from cliver_core.system_one import Choice, ChoiceAnswer, Noul, NoulAnswer, SystemOneResult
from cliver_core.tool import CLIverTool

SKILLS_DIR = Path(__file__).with_name("skills")
PROMPT = "Search the API docs for rate limits and summarize the error codes."


# region: inventory
def _tool(name: str, description: str) -> CLIverTool:
    return CLIverTool(
        name=name,
        description=description,
        parameters={},
        execute=lambda **_kwargs: [{"text": "ok"}],
    )


MCP_SERVERS: dict[str, list[CLIverTool]] = {
    "docs": [
        _tool("mcp__docs__search", "Search the API documentation by keyword."),
        _tool("mcp__docs__read_page", "Read one API documentation page by path."),
        _tool("mcp__docs__find_endpoint", "Find an API endpoint by name."),
        _tool("mcp__docs__list_versions", "List the available API versions."),
        _tool("mcp__docs__get_changelog", "Read the API changelog."),
        _tool("mcp__docs__read_schema", "Read a request or response schema."),
        _tool("mcp__docs__list_examples", "List API usage examples."),
        _tool("mcp__docs__read_guide", "Read an API guide."),
        _tool("mcp__docs__search_errors", "Search API error codes."),
        _tool("mcp__docs__read_deprecations", "Read API deprecation notices."),
    ],
    "billing": [
        _tool("mcp__billing__invoice", "Read customer invoices and balances."),
        _tool("mcp__billing__refund", "Issue a refund for an invoice."),
    ],
    "calendar": [
        _tool("mcp__calendar__create_event", "Create a calendar meeting event."),
        _tool("mcp__calendar__list_events", "List calendar events for a day."),
    ],
    "weather": [
        _tool("mcp__weather__forecast", "Read the weather forecast for a city."),
        _tool("mcp__weather__alerts", "List active weather alerts."),
    ],
}

LOCAL_TOOLS = [
    _tool("current_time", "Return the current UTC time."),
    _tool("send_email", "Send an email to one recipient."),
]


class FakeMCPClient:
    """Read-only stand-in for an ``MCPClient`` with four server inventories."""

    def __init__(self, groups: dict[str, list[CLIverTool]] | None = None) -> None:
        self.groups = MCP_SERVERS if groups is None else groups

    async def start(self) -> None:
        return None

    async def get_tools_by_server(self, servers: list[str] | None = None) -> dict[str, list[CLIverTool]]:
        names = list(self.groups) if servers is None else [name for name in servers if name in self.groups]
        return {name: list(self.groups[name]) for name in names}

    async def get_tools(self, servers: list[str] | None = None) -> list[CLIverTool]:
        groups = await self.get_tools_by_server(servers=servers)
        return [tool for tools in groups.values() for tool in tools]


# endregion: inventory


# region: decision
class ScriptedDecisionModel:
    """Deterministic stand-in for a real System One provider.

    A real binding talks to Bailian, TypeSafe, or local ``laya``; this one
    scores candidates by name and answers every close-read question with 0.95.
    """

    def __init__(self, scores: Mapping[str, float], *, fail: bool = False) -> None:
        self.scores = dict(scores)
        self.fail = fail
        self.calls = 0

    async def system_one(
        self,
        *,
        state: str,
        questions: Mapping[str, Any],
        model: str,
        **options: Any,
    ) -> SystemOneResult:
        self.calls += 1
        if self.fail:
            raise ProviderError("decision model unavailable", retryable=True)
        answers = {}
        for question_name, question in questions.items():
            if isinstance(question, Choice):
                weights = {label: self.scores.get(label, 0.01) for label in question.criteria}
                total = sum(weights.values())
                probabilities = {label: weight / total for label, weight in weights.items()}
                best = max(probabilities, key=probabilities.__getitem__)
                answers[question_name] = ChoiceAnswer(
                    choice=best,
                    probabilities=probabilities,
                    confidence=probabilities[best],
                )
            elif isinstance(question, Noul):
                answers[question_name] = NoulAnswer(noul=0.95)
        return SystemOneResult(answers=answers)


# endregion: decision


# region: scores
def build_decision_model(*, fail: bool = False) -> ScriptedDecisionModel:
    return ScriptedDecisionModel(
        {
            # MCP servers
            "docs": 0.90,
            "billing": 0.20,
            "calendar": 0.10,
            "weather": 0.05,
            # API docs tools
            "mcp__docs__search": 0.90,
            "mcp__docs__read_page": 0.80,
            "mcp__docs__find_endpoint": 0.70,
            # Skills
            "api-docs": 0.90,
            "error-lookup": 0.70,
        },
        fail=fail,
    )


# endregion: scores


# region: chat
class ChatProvider(Provider):
    """Record what the main model was shown, then finish the run."""

    protocol = "openai"
    brand = "scripted-chat"

    def __init__(self) -> None:
        super().__init__(api_key="", base_url="")
        self.requests: list[CLIverRequest] = []

    async def chat(self, request: CLIverRequest) -> CLIverResponse:
        self.requests.append(request)
        return CLIverResponse(
            message=CLIverMessage(role="assistant", content="Rate limits are covered in the API docs."),
        )

    async def stream(self, request: CLIverRequest):  # pragma: no cover
        raise AssertionError("stream() is not used in this sample")


# endregion: chat


# region: agent
def build_agent(
    decision: ScriptedDecisionModel,
    *,
    skills_dir: Path | None = None,
    mcp_client: Any | None = None,
    local_tools: Sequence[CLIverTool] = LOCAL_TOOLS,
    policy: SystemOnePolicy | None = None,
) -> tuple[AgentCore, ChatProvider]:
    chat = ChatProvider()
    bindings = ModelBindings(
        llm=ModelBinding.llm(model="scripted-chat", provider=chat),
        system_one=ModelBinding.system_one(model="scripted-decision", provider=decision),
    )
    agent = AgentCore(
        bindings,
        builtin_tools=list(local_tools),
        mcp_client=mcp_client if mcp_client is not None else FakeMCPClient(),
        skill_manager=SkillManager([skills_dir or SKILLS_DIR]),
        use_system_one=True,
        # The min_* thresholds keep their defaults (3 servers / 10 tools / 5 skills).
        system_one_policy=policy or SystemOnePolicy(top_k_mcp_servers=1, top_k_tools=3, top_k_skills=2),
    )
    return agent, chat


# endregion: agent


# region: run
async def run() -> None:
    decision = build_decision_model()
    agent, chat = build_agent(decision)
    try:
        response = await agent.chat(PROMPT, run_id="system-one-demo")
    finally:
        await agent.aclose()

    trace = response.trace
    assert trace is not None
    print(f"answer: {response.message.content}")
    print(f"decision calls: {decision.calls}")
    for record in trace.decisions:
        print(f"{record.stage}: {record.outcome} {record.candidate_count} -> {', '.join(record.selected) or '-'}")
    print("main model tools:", ", ".join(tool.name for tool in chat.requests[0].tools or []))
    print("main model skills:", ", ".join(trace.iterations[0].advertised_skills))


# endregion: run


async def main() -> None:
    await run()


if __name__ == "__main__":
    asyncio.run(main())
