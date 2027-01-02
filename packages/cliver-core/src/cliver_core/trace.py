"""Application-facing trace of one AgentCore run.

``AgentRunTrace`` is a compact, versioned summary intended for application-side
analysis (for example evaluating skill design and tool-use efficiency).  It is
additive: the existing inference/tool/pipeline events and the raw diagnostic
``message.trace`` / ``__llm_trace__`` payload keep their existing shapes.

The default trace carries names, counts, timings, usage, statuses, arguments,
and short result previews.  It deliberately does not carry full prompts,
message bodies, or tool schemas.
"""

from __future__ import annotations

import contextlib
import time
from contextvars import ContextVar
from typing import Any, Iterator, Literal, Sequence

from pydantic import BaseModel, Field

from cliver_core.events import ToolEvent, ToolEventType
from cliver_core.messages import ToolCall, UsageInfo
from cliver_core.skill_tools import ACTIVATE_SKILL_TOOL, READ_SKILL_FILE_TOOL

TRACE_SCHEMA_VERSION = "1"

TraceStatus = Literal["completed", "max_iterations", "stopped"]
ToolCallStatus = Literal["pending", "completed", "error", "denied"]
SkillMode = Literal["pinned", "activated"]
IterationOutcome = Literal["tool_calls", "final_answer"]


class AgentModelAttemptTrace(BaseModel):
    """One model-call attempt inside an iteration (failover attempts included)."""

    model: str
    provider: str | None = None
    outcome: Literal["completed", "error"]
    latency_ms: float | None = None
    error: str | None = None
    retryable: bool | None = None


class AgentToolCallTrace(BaseModel):
    """One model-proposed tool call and its execution outcome."""

    tool_call_id: str
    name: str
    iteration: int | None = None
    args: dict[str, Any] | None = None
    status: ToolCallStatus = "pending"
    duration_ms: float | None = None
    error: str | None = None
    result_preview: str | None = None


class AgentIterationTrace(BaseModel):
    """One Re-Act iteration: one model response and the tools it proposed."""

    index: int
    model: str
    provider: str | None = None
    duration_ms: float | None = None
    usage: UsageInfo | None = None
    advertised_tools: list[str] = Field(default_factory=list)
    advertised_skills: list[str] = Field(default_factory=list)
    hosted_tool_calls: list[str] = Field(default_factory=list)
    active_skill: str | None = None
    compacted: bool = False
    tool_call_ids: list[str] = Field(default_factory=list)
    outcome: IterationOutcome = "final_answer"
    attempts: list[AgentModelAttemptTrace] = Field(default_factory=list)


class AgentSkillTrace(BaseModel):
    """A skill pinned for the run or activated by the model during it."""

    name: str
    mode: SkillMode
    source: str | None = None
    allowed_tools: list[str] = Field(default_factory=list)
    activation_iteration: int | None = None
    activation_tool_call_id: str | None = None
    files_read: list[str] = Field(default_factory=list)


class AgentDecisionTrace(BaseModel):
    """One System One decision stage: what was considered and what survived."""

    stage: Literal["mcp_servers", "tools", "skills"]
    outcome: Literal["selected", "skipped", "fallback"]
    candidate_count: int
    selected: list[str] = Field(default_factory=list)
    reason: str | None = None


class AgentRunTrace(BaseModel):
    """Compact, versioned trace of one ``chat`` / ``stream`` / skill run."""

    schema_version: str = TRACE_SCHEMA_VERSION
    run_id: str | None = None
    status: TraceStatus = "completed"
    duration_ms: float | None = None
    usage_total: UsageInfo | None = None
    iterations: list[AgentIterationTrace] = Field(default_factory=list)
    tool_calls: list[AgentToolCallTrace] = Field(default_factory=list)
    skills: list[AgentSkillTrace] = Field(default_factory=list)
    decisions: list[AgentDecisionTrace] = Field(default_factory=list)


class RunTraceRecorder:
    """Mutable accumulator used by AgentCore while a run executes."""

    def __init__(self, run_id: str | None, decisions: Sequence[AgentDecisionTrace] | None = None) -> None:
        self.run_id = run_id
        self._started = time.monotonic()
        self._iterations: list[AgentIterationTrace] = []
        self._tool_calls: dict[str, AgentToolCallTrace] = {}
        self._tool_order: list[str] = []
        self._skills: list[AgentSkillTrace] = []
        self._decisions = [decision.model_copy(deep=True) for decision in decisions or ()]

    def record_proposed_tool_calls(self, iteration: int, tool_calls: Sequence[ToolCall]) -> None:
        for call in tool_calls:
            existing = self._tool_calls.get(call.id)
            if existing is None:
                self._tool_calls[call.id] = AgentToolCallTrace(
                    tool_call_id=call.id,
                    name=call.name,
                    iteration=iteration,
                    args=dict(call.args) if call.args is not None else None,
                )
                self._tool_order.append(call.id)
            else:
                existing.iteration = iteration
                if existing.args is None and call.args is not None:
                    existing.args = dict(call.args)

    def record_tool_event(self, event: ToolEvent) -> None:
        call = self._tool_calls.get(event.tool_call_id)
        if call is None:
            call = AgentToolCallTrace(
                tool_call_id=event.tool_call_id,
                name=event.tool_name,
                args=event.args,
            )
            self._tool_calls[event.tool_call_id] = call
            self._tool_order.append(event.tool_call_id)
        if event.args is not None:
            call.args = event.args
        if event.event is ToolEventType.START:
            return
        if event.event is ToolEventType.PERMISSION_DENIED:
            call.status = "denied"
            call.error = event.error
        elif event.event is ToolEventType.ERROR:
            call.status = "error"
            call.error = event.error
            call.duration_ms = event.duration_ms
        elif event.event is ToolEventType.END:
            if call.status != "denied":
                preview = event.result or ""
                if preview.startswith("Error: "):
                    call.status = "error"
                    call.error = preview[len("Error: ") :].strip()
                else:
                    call.status = "completed"
            call.duration_ms = event.duration_ms
            call.result_preview = event.result

    def record_iteration(self, iteration: AgentIterationTrace) -> None:
        self._iterations.append(iteration)

    def record_activated_skill(self, skill: Any, iteration: int, tool_call_ids: Sequence[str]) -> None:
        """Record a model-driven activation once per run."""
        if any(entry.name == skill.name and entry.mode == "activated" for entry in self._skills):
            return
        call_id = next(
            (
                call_id
                for call_id in tool_call_ids
                if (call := self._tool_calls.get(call_id)) is not None
                and call.name == ACTIVATE_SKILL_TOOL
                and call.status != "error"
            ),
            None,
        )
        if call_id is None:
            call_id = next(
                (
                    call_id
                    for call_id in tool_call_ids
                    if (call := self._tool_calls.get(call_id)) is not None and call.name == ACTIVATE_SKILL_TOOL
                ),
                None,
            )
        self._skills.append(
            AgentSkillTrace(
                name=skill.name,
                mode="activated",
                source=str(skill.source) if getattr(skill, "source", "") else None,
                allowed_tools=list(getattr(skill, "allowed_tools", None) or ()),
                activation_iteration=iteration,
                activation_tool_call_id=call_id,
            )
        )

    def build(
        self,
        *,
        status: TraceStatus = "completed",
        usage_total: UsageInfo | None = None,
    ) -> AgentRunTrace:
        tool_calls = [self._tool_calls[call_id].model_copy(deep=True) for call_id in self._tool_order]
        skills = [skill.model_copy(deep=True) for skill in self._skills]
        if skills:
            files = _read_skill_files(tool_calls)
            if files:
                skills[-1].files_read = files
        return AgentRunTrace(
            run_id=self.run_id,
            status=status,
            duration_ms=(time.monotonic() - self._started) * 1000,
            usage_total=usage_total.model_copy(deep=True) if usage_total is not None else None,
            iterations=[iteration.model_copy(deep=True) for iteration in self._iterations],
            tool_calls=tool_calls,
            skills=skills,
            decisions=[decision.model_copy(deep=True) for decision in self._decisions],
        )


def _read_skill_files(tool_calls: Sequence[AgentToolCallTrace]) -> list[str]:
    files: list[str] = []
    for call in tool_calls:
        if call.name != READ_SKILL_FILE_TOOL or call.status != "completed" or not isinstance(call.args, dict):
            continue
        path = call.args.get("path")
        if isinstance(path, str) and path:
            files.append(path)
    return files


def attach_pinned_skill(
    trace: AgentRunTrace,
    *,
    name: str,
    source: str | None,
    allowed_tools: Sequence[str] | None,
) -> AgentRunTrace:
    """Add the ``run_skill`` pinned skill to a trace produced by its inner chat."""
    entry = AgentSkillTrace(
        name=name,
        mode="pinned",
        source=source,
        allowed_tools=list(allowed_tools or ()),
        files_read=_read_skill_files(trace.tool_calls),
    )
    iterations = [
        iteration.model_copy(update={"active_skill": iteration.active_skill or name}) for iteration in trace.iterations
    ]
    remaining = [skill for skill in trace.skills if skill.mode != "pinned"]
    return trace.model_copy(update={"skills": [entry, *remaining], "iterations": iterations})


_trace_var: ContextVar[RunTraceRecorder | None] = ContextVar("cliver_run_trace_recorder", default=None)


def current_trace_recorder() -> RunTraceRecorder | None:
    return _trace_var.get()


@contextlib.contextmanager
def trace_scope(recorder: RunTraceRecorder | None) -> Iterator[None]:
    """Make ``recorder`` ambient for tool events emitted inside the block."""
    if recorder is None:
        yield
        return
    token = _trace_var.set(recorder)
    try:
        yield
    finally:
        _trace_var.reset(token)


def record_tool_event(event: ToolEvent) -> None:
    """Feed a ToolEvent to the ambient run recorder, when one is active."""
    recorder = _trace_var.get()
    if recorder is not None:
        recorder.record_tool_event(event)


__all__ = [
    "AgentDecisionTrace",
    "AgentIterationTrace",
    "AgentModelAttemptTrace",
    "AgentRunTrace",
    "AgentSkillTrace",
    "AgentToolCallTrace",
    "RunTraceRecorder",
    "TRACE_SCHEMA_VERSION",
    "attach_pinned_skill",
    "current_trace_recorder",
    "record_tool_event",
    "trace_scope",
]
