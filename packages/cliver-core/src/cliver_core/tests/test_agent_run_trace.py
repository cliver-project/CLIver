"""Application-facing AgentRunTrace — additive over the existing events/trace."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cliver_core import AgentCore, AgentRunTrace, AgentSkillTrace
from cliver_core.bindings import ModelBinding, ModelBindings
from cliver_core.errors import ProviderError
from cliver_core.messages import CLIverMessage, CLIverMessageChunk, ToolCall, UsageInfo
from cliver_core.policy import Decision
from cliver_core.provider import CLIverRequest, CLIverResponse, Provider
from cliver_core.skill import SkillManager
from cliver_core.skill_tools import ACTIVATE_SKILL_TOOL, READ_SKILL_FILE_TOOL
from cliver_core.tool import tool


@tool(name="echo", description="Echo text.", safety="safe")
def echo(message: str) -> list[dict]:
    return [{"text": f"echo: {message}"}]


@tool(name="other", description="Another tool.", safety="safe")
def other() -> list[dict]:
    return [{"text": "other"}]


@tool(name="ask", description="Needs permission.", safety="mutating")
def ask() -> list[dict]:
    return [{"text": "allowed"}]


@tool(name="boom", description="Always fails.", safety="safe")
def boom() -> list[dict]:
    raise RuntimeError("kaboom")


@tool(name="soft_fail", description="Returns an error result.", safety="safe")
def soft_fail() -> list[dict]:
    return [{"error": "bad input"}]


def _usage(input_tokens: int, output_tokens: int) -> UsageInfo:
    return UsageInfo(input_tokens=input_tokens, output_tokens=output_tokens)


class _ScriptedProvider(Provider):
    protocol = "openai"
    brand = "mock-trace"

    def __init__(self, responses: list[CLIverResponse]) -> None:
        super().__init__(api_key="", base_url="")
        self.responses = list(responses)
        self.requests: list[CLIverRequest] = []

    async def chat(self, request: CLIverRequest) -> CLIverResponse:
        self.requests.append(request)
        return self.responses.pop(0)

    async def stream(self, request):  # pragma: no cover
        raise AssertionError("stream() is not used here")


class _FailingProvider(Provider):
    protocol = "openai"
    brand = "mock-primary"

    def __init__(self, error: ProviderError) -> None:
        super().__init__(api_key="", base_url="")
        self.error = error
        self.requests: list[CLIverRequest] = []

    async def chat(self, request: CLIverRequest) -> CLIverResponse:
        self.requests.append(request)
        raise self.error

    async def stream(self, request):  # pragma: no cover
        raise AssertionError("stream() is not used here")


class _StreamingScriptedProvider(Provider):
    protocol = "openai"
    brand = "mock-stream-trace"

    def __init__(self, turns: list[tuple[dict, UsageInfo | None]]) -> None:
        super().__init__(api_key="", base_url="")
        self.turns = list(turns)
        self.requests: list[CLIverRequest] = []

    async def chat(self, request: CLIverRequest) -> CLIverResponse:  # pragma: no cover
        raise AssertionError("chat() is not used here")

    async def stream(self, request: CLIverRequest):
        self.requests.append(request)
        native, usage = self.turns.pop(0)
        if native.get("content"):
            yield CLIverMessageChunk(content=native["content"])
        yield CLIverMessageChunk(native=native, usage=usage)


def _final(text: str = "done", *, usage: UsageInfo | None = None) -> CLIverResponse:
    return CLIverResponse(message=CLIverMessage(role="assistant", content=text), usage=usage)


def _tool_turn(*calls: tuple[str, str, dict], usage: UsageInfo | None = None) -> CLIverResponse:
    return CLIverResponse(
        message=CLIverMessage(
            role="assistant",
            content=None,
            tool_calls=[ToolCall(id=call_id, name=name, args=args) for call_id, name, args in calls],
        ),
        usage=usage,
    )


def _agent(responses: list[CLIverResponse] | None = None, tools: list | None = None, **options):
    provider = _ScriptedProvider(responses or [_final()])
    bindings = ModelBindings(llm=ModelBinding.llm(model="trace-model", provider=provider))
    return AgentCore(bindings, builtin_tools=list(tools if tools is not None else [echo]), **options), provider


def _write_skill(root: Path, name: str, *, body: str = "Skill instructions.", allowed_tools: str = "") -> Path:
    skill_dir = root / name
    skill_dir.mkdir(parents=True)
    frontmatter = f"---\nname: {name}\ndescription: {name} skill.\n"
    if allowed_tools:
        frontmatter += f"allowed-tools: {allowed_tools}\n"
    frontmatter += "---\n\n"
    (skill_dir / "SKILL.md").write_text(frontmatter + body + "\n", encoding="utf-8")
    return skill_dir


@pytest.mark.asyncio
async def test_chat_trace_records_iterations_tool_calls_and_usage() -> None:
    agent, provider = _agent(
        [
            _tool_turn(("c1", "echo", {"message": "hi"}), usage=_usage(3, 4)),
            _final("done", usage=_usage(5, 6)),
        ]
    )

    response = await agent.chat("go", system_prompt="top-secret-system-instructions", run_id="trace-1")

    trace = response.trace
    assert isinstance(trace, AgentRunTrace)
    assert trace.schema_version == "1"
    assert trace.run_id == "trace-1"
    assert trace.status == "completed"
    assert trace.usage_total == _usage(8, 10)
    assert trace.duration_ms is not None and trace.duration_ms >= 0

    assert [iteration.index for iteration in trace.iterations] == [0, 1]
    first, second = trace.iterations
    assert first.model == "trace-model"
    assert first.provider == "mock-trace"
    assert first.outcome == "tool_calls"
    assert first.tool_call_ids == ["c1"]
    assert first.advertised_tools == ["echo"]
    assert first.advertised_skills == []
    assert first.usage == _usage(3, 4)
    assert len(first.attempts) == 1
    assert first.attempts[0].outcome == "completed"
    assert first.attempts[0].provider == "mock-trace"
    assert first.duration_ms is not None and first.duration_ms >= 0

    assert second.outcome == "final_answer"
    assert second.tool_call_ids == []
    assert second.usage == _usage(5, 6)

    (call,) = trace.tool_calls
    assert call.tool_call_id == "c1"
    assert call.name == "echo"
    assert call.iteration == 0
    assert call.args == {"message": "hi"}
    assert call.status == "completed"
    assert call.result_preview == "echo: hi"
    assert call.error is None
    assert call.duration_ms is not None

    # Existing surfaces are preserved.
    assert response.run_id == "trace-1"
    assert [request.run_id for request in provider.requests] == ["trace-1", "trace-1"]
    assert response.message.trace is not None
    assert len(response.message.trace) == 2

    # Compact default: no system prompt / full messages in the trace payload.
    dumped = trace.model_dump_json()
    assert "top-secret-system-instructions" not in dumped
    assert '"messages"' not in dumped


@pytest.mark.asyncio
async def test_trace_records_tool_errors_denials_and_unavailable_calls() -> None:
    async def deny(context):
        return Decision.deny("not trusted")

    agent, _ = _agent(
        [
            _tool_turn(
                ("e1", "boom", {}),
                ("e2", "ask", {}),
                ("e3", "ghost", {}),
                ("e4", "soft_fail", {}),
            ),
            _final(),
        ],
        [boom, ask, soft_fail],
        permission_callback=deny,
    )

    response = await agent.chat("go")

    by_id = {call.tool_call_id: call for call in response.trace.tool_calls}
    assert by_id["e1"].status == "error"
    assert by_id["e1"].error == "kaboom"
    assert by_id["e2"].status == "denied"
    assert "Permission denied: not trusted" in (by_id["e2"].error or "")
    assert by_id["e3"].status == "error"
    assert "not available" in (by_id["e3"].error or "")
    assert by_id["e4"].status == "error"
    assert by_id["e4"].error == "bad input"
    assert by_id["e4"].result_preview == "Error: bad input"


@pytest.mark.asyncio
async def test_trace_records_model_failover_attempts() -> None:
    primary = _FailingProvider(ProviderError("429 rate limited", retryable=True))
    backup_provider = _ScriptedProvider([_final("backup answer", usage=_usage(2, 3))])
    agent = AgentCore(
        ModelBindings(
            llm=[
                ModelBinding.llm(model="primary-model", provider=primary),
                ModelBinding.llm(model="backup-model", provider=backup_provider),
            ]
        )
    )

    response = await agent.chat("go", run_id="failover-trace")

    trace = response.trace
    assert trace.run_id == "failover-trace"
    (iteration,) = trace.iterations
    assert iteration.model == "backup-model"
    assert iteration.provider == "mock-trace"
    assert [attempt.outcome for attempt in iteration.attempts] == ["error", "completed"]
    failed, succeeded = iteration.attempts
    assert failed.model == "primary-model"
    assert failed.provider == "mock-primary"
    assert failed.error == "429 rate limited"
    assert failed.retryable is True
    assert succeeded.model == "backup-model"
    assert succeeded.provider == "mock-trace"
    assert iteration.duration_ms == pytest.approx(sum(attempt.latency_ms or 0.0 for attempt in iteration.attempts))


@pytest.mark.asyncio
async def test_trace_records_skill_activation_narrowing_and_skill_files(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    skill_dir = _write_skill(
        root,
        "alpha",
        body="Use echo carefully.",
        allowed_tools="echo",
    )
    (skill_dir / "refs").mkdir()
    (skill_dir / "refs" / "note.txt").write_text("note body", encoding="utf-8")
    manager = SkillManager(sources=[root])
    agent, _ = _agent(
        [
            _tool_turn(("act1", ACTIVATE_SKILL_TOOL, {"name": "alpha"})),
            _tool_turn(
                ("read1", READ_SKILL_FILE_TOOL, {"path": "refs/note.txt"}),
                ("echo1", "echo", {"message": "hi"}),
            ),
            _final(),
        ],
        [echo, other],
        skill_manager=manager,
    )

    response = await agent.chat("go")

    trace = response.trace
    assert [iteration.index for iteration in trace.iterations] == [0, 1, 2]
    assert trace.iterations[0].advertised_skills == ["alpha"]
    assert trace.iterations[0].active_skill is None
    assert "FindSkills" in trace.iterations[0].advertised_tools
    assert "ActivateSkill" in trace.iterations[0].advertised_tools
    assert "other" in trace.iterations[0].advertised_tools

    # After activation, the advertised tools are narrowed to the skill's
    # allowed tools, plus ReadSkillFile because the skill bundles files.
    assert trace.iterations[1].active_skill == "alpha"
    assert trace.iterations[1].advertised_tools == ["echo", "ReadSkillFile"]
    assert trace.iterations[1].tool_call_ids == ["read1", "echo1"]
    assert trace.iterations[2].active_skill == "alpha"
    assert trace.iterations[2].outcome == "final_answer"

    (skill,) = trace.skills
    assert isinstance(skill, AgentSkillTrace)
    assert skill.name == "alpha"
    assert skill.mode == "activated"
    assert skill.allowed_tools == ["echo"]
    assert skill.activation_iteration == 0
    assert skill.activation_tool_call_id == "act1"
    assert skill.files_read == ["refs/note.txt"]
    assert trace.tool_calls[0].name == ACTIVATE_SKILL_TOOL
    assert trace.tool_calls[0].status == "completed"


@pytest.mark.asyncio
async def test_run_skill_trace_records_the_pinned_skill(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    _write_skill(root, "alpha", allowed_tools="echo")
    agent, _ = _agent([_final()], [echo, other], skill_manager=SkillManager(sources=[root]))

    response = await agent.run_skill("alpha", "go")

    trace = response.trace
    (skill,) = trace.skills
    assert skill.name == "alpha"
    assert skill.mode == "pinned"
    assert skill.allowed_tools == ["echo"]
    assert skill.activation_iteration is None
    (iteration,) = trace.iterations
    assert iteration.active_skill == "alpha"
    assert iteration.advertised_tools == ["echo"]
    assert iteration.advertised_skills == []


@pytest.mark.asyncio
async def test_stream_trace_is_on_the_terminal_chunk(tmp_path: Path) -> None:
    provider = _StreamingScriptedProvider(
        [
            (
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "echo", "arguments": '{"message": "hi"}'},
                        }
                    ],
                },
                _usage(1, 2),
            ),
            ({"role": "assistant", "content": "done"}, _usage(3, 4)),
        ]
    )
    agent = AgentCore(
        ModelBindings(llm=ModelBinding.llm(model="stream-model", provider=provider)),
        builtin_tools=[echo],
    )

    chunks = [chunk async for chunk in agent.stream("go", run_id="stream-trace")]

    trace_chunks = [chunk for chunk in chunks if chunk.trace is not None]
    assert len(trace_chunks) == 1
    trace = trace_chunks[0].trace
    assert isinstance(trace, AgentRunTrace)
    assert trace_chunks[0].run_id == "stream-trace"
    assert trace.run_id == "stream-trace"
    assert trace.status == "completed"
    assert trace.usage_total == _usage(4, 6)
    assert [iteration.outcome for iteration in trace.iterations] == ["tool_calls", "final_answer"]
    assert trace.iterations[0].advertised_tools == ["echo"]
    (call,) = trace.tool_calls
    assert call.tool_call_id == "c1"
    assert call.args == {"message": "hi"}
    assert call.status == "completed"
    assert call.result_preview == "echo: hi"

    # Existing streaming diagnostic sentinel is unchanged.
    sentinel = next(chunk for chunk in chunks if "__llm_trace__" in chunk.vendor_ext)
    assert len(json.loads(sentinel.vendor_ext["__llm_trace__"])) == 2


@pytest.mark.asyncio
async def test_stream_skill_trace_includes_the_pinned_skill(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    _write_skill(root, "alpha", allowed_tools="echo")
    provider = _StreamingScriptedProvider([({"role": "assistant", "content": "ok"}, None)])
    agent = AgentCore(
        ModelBindings(llm=ModelBinding.llm(model="stream-model", provider=provider)),
        builtin_tools=[echo, other],
        skill_manager=SkillManager(sources=[root]),
    )

    chunks = [chunk async for chunk in agent.stream_skill("alpha", "go")]

    trace = next(chunk.trace for chunk in chunks if chunk.trace is not None)
    (skill,) = trace.skills
    assert skill.name == "alpha"
    assert skill.mode == "pinned"
    assert skill.allowed_tools == ["echo"]
    assert trace.iterations[0].active_skill == "alpha"
    assert trace.iterations[0].advertised_tools == ["echo"]


@pytest.mark.asyncio
async def test_trace_status_for_max_iterations_and_tool_failure_stop() -> None:
    agent, _ = _agent([_tool_turn(("c1", "echo", {"message": "hi"}))])
    response = await agent.chat("go", max_iterations=1)
    assert response.trace.status == "max_iterations"
    assert len(response.trace.iterations) == 1

    agent2, _ = _agent(
        [_tool_turn(("e1", "boom", {}))],
        [boom],
        max_consecutive_errors=1,
    )
    response2 = await agent2.chat("go")
    assert response2.trace.status == "stopped"
    assert response2.trace.tool_calls[0].status == "error"
