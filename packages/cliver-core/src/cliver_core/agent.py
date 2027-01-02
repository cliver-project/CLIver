"""AgentCore — Re-Act loop with CLIverMessage, Provider, and MCPClient.

MCPClient is imported lazily inside methods so that AgentCore itself has no
module-level third-party dependencies beyond pydantic; importing cliver_core
stays light even though the MCP SDK is a hard dependency.

No langchain dependency.  Core ships no compression policy: a caller-supplied
:class:`~cliver_core.compaction.ContextCompactor` is the context-window seam.
Failover never crosses purposes: a retryable provider failure moves to the
next binding mounted for the same purpose.
"""

import asyncio
import inspect
import itertools
import logging
import math
import time
from dataclasses import dataclass, field, replace
from types import TracebackType
from typing import TYPE_CHECKING, Any, AsyncIterator, Awaitable, Callable, Mapping, Sequence, TypeVar

from cliver_core import capabilities
from cliver_core.bindings import CapabilityNotSupported, ModelBinding, ModelBindings
from cliver_core.compaction import (
    CompactionContext,
    CompactionPlan,
    ContextCompactor,
    materialize_compaction,
    validate_compacted_history,
)
from cliver_core.errors import ProviderError, RunTimeoutError
from cliver_core.events import (
    EventHandler,
    ToolEvent,
    ToolEventType,
    dispatch_event,
)
from cliver_core.media import MediaContent
from cliver_core.media_jobs import MediaJob
from cliver_core.messages import (
    CLIverMessage,
    CLIverMessageChunk,
    ToolCall,
    UsageInfo,
)
from cliver_core.policy import (
    Decision,
    DecisionAction,
    ExecutionPolicy,
    PermissionCallback,
    ToolCallContext,
    ToolCategory,
    policy_scope,
)
from cliver_core.provider import (
    CLIverRequest,
    CLIverResponse,
    EmbeddingsResult,
    RerankItem,
)
from cliver_core.run_ids import resolve_run_id
from cliver_core.run_state import ToolRunState, tool_run_state_scope
from cliver_core.skill import Skill, SkillError, SkillManager, SkillNotFoundError
from cliver_core.skill_tools import (
    ACTIVATE_SKILL_TOOL,
    READ_SKILL_FILE_TOOL,
    SKILL_TOOL_NAMES,
    SkillRunState,
    SkillSearch,
    SkillSelector,
    format_skill_body,
    format_skill_catalog,
    make_activate_skill_tool,
    make_find_skills_tool,
    make_read_skill_file_tool,
)
from cliver_core.structured import (
    STRUCTURED_MODES,
    StructuredMode,
    StructuredOutputError,
    StructuredResponse,
    corrective_message,
    format_error_for_retry,
    parse_structured,
    protocol_options,
    schema_instruction,
)
from cliver_core.system_one import (
    Question,
    SystemOneDecision,
    SystemOnePolicy,
    SystemOneResult,
    SystemOneRouter,
)
from cliver_core.timeouts import timeout_after
from cliver_core.tool import CLIverTool, ToolRegistry
from cliver_core.trace import (
    AgentDecisionTrace,
    AgentIterationTrace,
    AgentModelAttemptTrace,
    RunTraceRecorder,
    attach_pinned_skill,
    record_tool_event,
    trace_scope,
)

if TYPE_CHECKING:
    from cliver_core.mcp import MCPClient


logger = logging.getLogger(__name__)

_MAX_CONSECUTIVE_ERRORS = 5

_T = TypeVar("_T")


class _Unset:
    """Sentinel for "the call site did not supply a per-call override"."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "UNSET"


_UNSET = _Unset()


def _validate_timeout(name: str, value: float | None) -> float | None:
    """Normalize a timeout: ``None`` (no timeout) or positive finite seconds."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number of seconds or None")
    return float(value)


def _validate_context_compactor(name: str, value: ContextCompactor | None) -> ContextCompactor | None:
    """A compactor is a sync or async callable; ``None`` disables the seam."""
    if value is None:
        return None
    if not callable(value):
        raise ValueError(f"{name} must be a callable or None")
    return value


def _validate_max_iterations(value: int | None) -> int | None:
    """``None`` means run until the model gives a final answer (no cap)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("max_iterations must be a positive integer or None")
    return value


@dataclass
class _PreparedRun:
    """Per-call preamble output shared by ``chat()`` and ``stream()``."""

    messages: list[CLIverMessage]
    tools: list[CLIverTool]
    options: dict[str, Any]
    execution_policy: ExecutionPolicy | None
    parallel_tool_calls: bool
    tool_timeout: float | None
    skill_state: SkillRunState | None
    decisions: list[AgentDecisionTrace] = field(default_factory=list)


@dataclass
class _PreparedSkill:
    """The skill-pinning preamble shared by ``run_skill()`` and ``stream_skill()``."""

    system_prompt: str | None
    tool_filter: Callable[[CLIverTool], bool] | None
    execution_policy: ExecutionPolicy | None
    skill: Skill


# App seam: narrow the tools advertised for a call to the candidates relevant
# to the user's query (popularity today, encoder/system-1 relevance later).
# Returning fewer tools — or none — is the app's policy, never core's.
ToolSelector = Callable[[Sequence[CLIverTool], str], Sequence[CLIverTool] | Awaitable[Sequence[CLIverTool]]]

# App seam: the cross-category guardrail.  It sees the run's gathered tools
# and the full skill catalogue, and returns the candidates for this query —
# e.g. suppressing a skill a tool already covers.  This is the only seam
# that can enforce tool-over-skill precedence structurally; the policy
# (lexical, encoder, system-1) stays in the application.
CandidateSelector = Callable[
    [Sequence[CLIverTool], Sequence[Skill], str],
    tuple[Sequence[CLIverTool], Sequence[Skill]] | Awaitable[tuple[Sequence[CLIverTool], Sequence[Skill]]],
]


class AgentCore:
    """Re-Act loop: send messages to LLM, execute tools, repeat.

    One AgentCore instance per model/provider combination.
    For multiple models, create multiple AgentCore instances
    (they can share the same ``mcp_client``, ``builtin_tools``, and
    ``skill_manager``).

    **Instance state** (bound at construction, reused across calls):
        bindings (``bindings.llm`` = chat model), builtin_tools, mcp_client,
        skill_manager, skill_selector, skill_search, skill_summary_limit,
        tool_selector, candidate_selector, permission_callback,
        execution_policy, safety_overrides, max_consecutive_errors,
        parallel_tool_calls, tool_timeout, run_timeout, context_compactor,
        on_event, builtin_system_prompt

    **Call state** (passed per chat/stream, varies each turn):
        user_input, system_prompt, conversation, extra_tools, mcp_servers,
        options, skill_dispatch, parallel_tool_calls, tool_timeout,
        run_timeout, context_compactor, run_id

    ``system_prompt`` (call-time) is appended to ``builtin_system_prompt``
    (construction-time) — the caller only needs to pass persona / extra context.

    ``bindings`` carries every model purpose — ``llm`` (required) drives
    chat/stream, and the remaining purposes (embed, rerank, image, tts, ...)
    back the embedded model APIs below.  An unbound non-llm purpose raises
    :class:`CapabilityNotSupported` — "not supported".  ``self.llm`` is the
    primary chat :class:`~cliver_core.bindings.ModelBinding`; its provider is
    built on first use, so read the provider via ``self.llm.build_provider()``
    (its ``.provider`` attribute stays ``None`` until then).  A purpose may
    mount several bindings; a retryable provider failure hands the call to
    the next binding of the same purpose (see :meth:`ModelBindings.get_all`).
    """

    def __init__(
        self,
        bindings: ModelBindings,
        builtin_tools: list[CLIverTool] | None = None,
        mcp_client: "MCPClient | None" = None,
        skill_manager: SkillManager | None = None,
        *,
        skill_selector: SkillSelector | None = None,
        skill_search: SkillSearch | None = None,
        skill_summary_limit: int = 10,
        tool_selector: ToolSelector | None = None,
        candidate_selector: CandidateSelector | None = None,
        use_system_one: bool = False,
        system_one_policy: SystemOnePolicy | None = None,
        permission_callback: PermissionCallback | None = None,
        execution_policy: ExecutionPolicy | None = None,
        safety_overrides: dict[str, ToolCategory] | None = None,
        on_event: EventHandler | None = None,
        max_consecutive_errors: int = _MAX_CONSECUTIVE_ERRORS,
        parallel_tool_calls: bool = False,
        tool_timeout: float | None = None,
        run_timeout: float | None = None,
        context_compactor: ContextCompactor | None = None,
        builtin_system_prompt: str | None = None,
        logger: logging.Logger | None = None,
    ):
        # Every model purpose lives in ``bindings`` — chat included: the
        # Re-Act loop's provider + model come from ``bindings.llm``.  A list
        # mount keeps its first element as the primary; the rest are
        # same-purpose fallbacks used on retryable failures.
        llm_bindings = bindings.get_all("llm") if bindings is not None else []
        if not llm_bindings:
            raise ValueError(
                "AgentCore requires an LLM binding — set bindings.llm "
                "(ModelBinding.llm(model='...', api_key='...', base_url='...')) for chat/stream."
            )
        self.llm = llm_bindings[0]
        self.bindings = bindings
        self.tool_registry = ToolRegistry(builtin_tools or [])
        self.mcp_client = mcp_client
        self.skill_manager = skill_manager
        if skill_summary_limit < 0:
            raise ValueError("skill_summary_limit must be >= 0")
        # Skill dispatch (model-driven selection): the app may rank the
        # prompt summary (``skill_selector``) and replace search
        # (``skill_search``); both are optional and stay outside core.
        self.skill_selector = skill_selector
        self.skill_search = skill_search
        self.skill_summary_limit = skill_summary_limit
        # Candidate guardrails: the app may narrow tools alone
        # (``tool_selector``) or tools and skills together
        # (``candidate_selector``) for the current query (sync or async).
        self.tool_selector = tool_selector
        self.candidate_selector = candidate_selector
        if system_one_policy is not None and not use_system_one:
            raise ValueError("system_one_policy requires use_system_one=True")
        if system_one_policy is not None and not isinstance(system_one_policy, SystemOnePolicy):
            raise TypeError("system_one_policy must be a SystemOnePolicy")
        self.use_system_one = bool(use_system_one)
        self.system_one_policy = system_one_policy or SystemOnePolicy()
        # Permission axis: ASK-category tools consult ``permission_callback``
        # (allow/deny) before running; SAFE tools skip it.  Categories come
        # from ``safety_overrides`` first, then each tool's ``safety`` flag.
        # Environment axis: ``execution_policy`` is ambient during a chat/
        # stream call (see ``policy_scope``) so executing tools can apply
        # env/cwd/scopes without threading it through every signature.
        self.permission_callback = permission_callback
        self.execution_policy = execution_policy
        self.safety_overrides = safety_overrides or {}
        self.on_event = on_event
        self.max_consecutive_errors = max_consecutive_errors
        # Execution defaults: tools sequential unless asked, no per-tool or
        # run-level deadline unless set.  All three have per-call overrides.
        self.parallel_tool_calls = parallel_tool_calls
        self.tool_timeout = _validate_timeout("tool_timeout", tool_timeout)
        self.run_timeout = _validate_timeout("run_timeout", run_timeout)
        # Context-window seam: a caller-supplied trim/compact hook called
        # before every model call.  Core ships no policy of its own.
        self.context_compactor = _validate_context_compactor("context_compactor", context_compactor)
        self._builtin_system_prompt = builtin_system_prompt
        self.logger = logger or logging.getLogger(__name__)
        # Lifecycle: a closed agent rejects every public entry point.  The
        # close task is shared so concurrent aclose() callers await the same
        # shutdown pass.
        self._closed = False
        self._close_task: asyncio.Task | None = None
        # Media jobs this agent started.  They hold a provider from these
        # bindings, so they cannot outlive aclose().
        self._media_jobs: set[MediaJob] = set()

    @classmethod
    def open(cls, bindings: ModelBindings, **agent_kwargs: Any) -> "AgentCore":
        """Construct an agent for use as an async context manager.

        ``async with AgentCore.open(bindings) as agent:`` closes the agent
        (and the providers its bindings built) on exit — normal or
        exceptional.  Caller-supplied providers and the MCP client stay open;
        whoever built them owns them.  The constructor itself is also an
        async context manager, so ``async with AgentCore(bindings) as agent``
        is equivalent; ``open`` exists to make the lifecycle explicit.
        """
        return cls(bindings, **agent_kwargs)

    # ── Public API ────────────────────────────────────────────

    async def chat(
        self,
        user_input: str,
        *,
        system_prompt: str | None = None,
        conversation: list[CLIverMessage] | None = None,
        media: list[MediaContent] | None = None,
        extra_tools: list[CLIverTool] | None = None,
        mcp_servers: list[str] | None = None,
        tool_filter: Callable[[CLIverTool], bool] | None = None,
        options: dict[str, Any] | None = None,
        max_iterations: int | None = 50,
        execution_policy: ExecutionPolicy | None = None,
        parallel_tool_calls: bool | None = None,
        tool_timeout: float | None | _Unset = _UNSET,
        run_timeout: float | None | _Unset = _UNSET,
        context_compactor: ContextCompactor | None | _Unset = _UNSET,
        skill_dispatch: bool = True,
        on_event: EventHandler | None = None,
        run_id: str | None = None,
    ) -> CLIverResponse:
        """Non-streaming chat.  Returns the final response.

        ``response.usage`` is the final model call's usage, unchanged from
        earlier releases.  ``response.usage_total`` is the sum across every
        Re-Act iteration, including the intermediate calls that requested
        tools, so callers can meter a whole run without recomputing it from
        events.

        ``media`` is attached to the user message as content blocks
        (images as data URLs, audio/video as text placeholders).

        ``options`` are wire request options for the model: the active llm
        binding's defaults (``binding.params``) apply underneath, and the call
        site wins on conflict (presence wins, an explicit ``None`` included).
        After a failover switch, the new binding's defaults apply to its
        calls.

        ``execution_policy`` is ambient around tool execution for this call
        (call-site wins over the constructor default; ``None`` means neither
        is set).

        ``parallel_tool_calls`` overrides the constructor default for this
        call (``None`` inherits).  In parallel mode permission checks still
        run sequentially in tool-call order, executions run concurrently,
        and results are appended in the original order.

        ``tool_timeout`` bounds each tool's execution in seconds — omit it to
        inherit the constructor default, pass ``None`` to disable the
        timeout for this call.  A timeout becomes a normal tool-error
        result plus a ``tool.error`` event; the permission prompt is never
        timed.

        ``run_timeout`` is the whole run's wall-clock budget in seconds —
        it covers the preamble (skill preload, MCP start, selection, message
        building), every model call, every tool batch, and failover.  Omit
        it to inherit the constructor default, pass ``None`` to disable it
        for this call.  Expiry raises :class:`~cliver_core.errors.RunTimeoutError`;
        caller cancellation still raises ``CancelledError``.  A synchronous
        tool already running in a worker thread cannot be killed — the run
        ends and the thread finishes in the background.

        ``context_compactor`` is the context-window seam: a sync or async
        callable invoked before every model call with the run's non-system
        history (see :class:`~cliver_core.compaction.CompactionContext`).  It
        returns a replacement history or ``None`` to leave it unchanged; an
        invalid replacement raises ``ValueError`` before the model call.
        Omit it to inherit the constructor default, pass ``None`` to disable
        it for this call.  Core ships no summarization policy.

        ``skill_dispatch`` advertises the skill catalogue, ``FindSkills`` and
        ``ActivateSkill`` for this call (requires a ``skill_manager``);
        :meth:`run_skill` turns it off because the skill is already pinned.

        ``on_event`` is a call-site event handler; it runs after the
        instance handler and receives the same tool events.  Nothing is
        stored on the agent, so concurrent calls can each observe their own.

        ``run_id`` correlates the whole run: the response, every inference
        event, every tool event, and the terminal stream chunks share it.
        Omitted → generated once (32-hex); supplied → must be a non-empty
        string.  ``request_id`` stays the per-model-call id.
        """
        self._ensure_open()
        max_iterations = _validate_max_iterations(max_iterations)
        run_id = resolve_run_id(run_id)
        timeout = self._effective_run_timeout(run_timeout)
        compactor = self._effective_context_compactor(context_compactor)
        return await self._with_run_deadline(
            self._chat_impl(
                user_input,
                system_prompt=system_prompt,
                conversation=conversation,
                media=media,
                extra_tools=extra_tools,
                mcp_servers=mcp_servers,
                tool_filter=tool_filter,
                options=options,
                max_iterations=max_iterations,
                execution_policy=execution_policy,
                parallel_tool_calls=parallel_tool_calls,
                tool_timeout=tool_timeout,
                context_compactor=compactor,
                skill_dispatch=skill_dispatch,
                on_event=on_event,
                run_id=run_id,
            ),
            timeout,
            run_id,
        )

    async def _chat_impl(
        self,
        user_input: str,
        *,
        system_prompt: str | None = None,
        conversation: list[CLIverMessage] | None = None,
        media: list[MediaContent] | None = None,
        extra_tools: list[CLIverTool] | None = None,
        mcp_servers: list[str] | None = None,
        tool_filter: Callable[[CLIverTool], bool] | None = None,
        options: dict[str, Any] | None = None,
        max_iterations: int | None = 50,
        execution_policy: ExecutionPolicy | None = None,
        parallel_tool_calls: bool | None = None,
        tool_timeout: float | None | _Unset = _UNSET,
        context_compactor: ContextCompactor | None = None,
        skill_dispatch: bool = True,
        on_event: EventHandler | None = None,
        run_id: str | None = None,
    ) -> CLIverResponse:
        prepared = await self._prepare_run(
            user_input,
            system_prompt=system_prompt,
            conversation=conversation,
            media=media,
            extra_tools=extra_tools,
            mcp_servers=mcp_servers,
            tool_filter=tool_filter,
            options=options,
            execution_policy=execution_policy,
            parallel_tool_calls=parallel_tool_calls,
            tool_timeout=tool_timeout,
            skill_dispatch=skill_dispatch,
        )
        decision_kwargs = {"decisions": prepared.decisions} if prepared.decisions else {}
        return await self._run_loop(
            prepared.messages,
            prepared.tools,
            prepared.options,
            max_iterations,
            execution_policy=prepared.execution_policy,
            parallel_tool_calls=prepared.parallel_tool_calls,
            tool_timeout=prepared.tool_timeout,
            skill_state=prepared.skill_state,
            context_compactor=context_compactor,
            run_id=run_id,
            **_on_event_kwargs(on_event),
            **decision_kwargs,
        )

    async def stream(
        self,
        user_input: str,
        *,
        system_prompt: str | None = None,
        conversation: list[CLIverMessage] | None = None,
        media: list[MediaContent] | None = None,
        extra_tools: list[CLIverTool] | None = None,
        mcp_servers: list[str] | None = None,
        tool_filter: Callable[[CLIverTool], bool] | None = None,
        options: dict[str, Any] | None = None,
        max_iterations: int | None = 50,
        execution_policy: ExecutionPolicy | None = None,
        parallel_tool_calls: bool | None = None,
        tool_timeout: float | None | _Unset = _UNSET,
        run_timeout: float | None | _Unset = _UNSET,
        context_compactor: ContextCompactor | None | _Unset = _UNSET,
        skill_dispatch: bool = True,
        on_event: EventHandler | None = None,
        run_id: str | None = None,
    ) -> AsyncIterator[CLIverMessageChunk]:
        """Streaming chat.  Yields chunks, executes tools between iterations.

        ``options`` merge exactly as in :meth:`chat` — binding defaults under,
        call-site over.  ``execution_policy`` is ambient around tool
        execution, exactly as in :meth:`chat` — the scope never spans yields,
        so a consumer abandoning the stream leaks nothing.
        ``parallel_tool_calls``, ``tool_timeout``, ``run_timeout``,
        ``context_compactor``, ``skill_dispatch`` and ``on_event`` match
        :meth:`chat`.  ``run_id``
        follows :meth:`chat`'s contract, with one streaming nuance: ordinary
        delta chunks leave it unset; the terminal ``__llm_trace__`` and
        stop/iteration-limit chunks carry it.  Validation runs on the first
        pull, like the rest of the generator body.

        The run deadline starts at the first pull; no timer spans a yield.
        Each pull is bounded by the remaining budget, so time a consumer
        spends parked between pulls counts toward the wall clock.  On
        expiry the inner generators are closed and ``RunTimeoutError`` is
        raised.
        """
        self._ensure_open()
        max_iterations = _validate_max_iterations(max_iterations)
        run_id = resolve_run_id(run_id)
        timeout = self._effective_run_timeout(run_timeout)
        compactor = self._effective_context_compactor(context_compactor)
        inner = self._stream_impl(
            user_input,
            system_prompt=system_prompt,
            conversation=conversation,
            media=media,
            extra_tools=extra_tools,
            mcp_servers=mcp_servers,
            tool_filter=tool_filter,
            options=options,
            max_iterations=max_iterations,
            execution_policy=execution_policy,
            parallel_tool_calls=parallel_tool_calls,
            tool_timeout=tool_timeout,
            context_compactor=compactor,
            skill_dispatch=skill_dispatch,
            on_event=on_event,
            run_id=run_id,
        )
        guarded = self._stream_with_deadline(inner, timeout, run_id)
        try:
            async for chunk in guarded:
                yield chunk
        finally:
            await guarded.aclose()

    async def _stream_with_deadline(
        self,
        inner: AsyncIterator[CLIverMessageChunk],
        timeout: float | None,
        run_id: str | None,
    ) -> AsyncIterator[CLIverMessageChunk]:
        """Apply the run's wall-clock budget to a streaming iterator."""
        try:
            if timeout is None:
                async for chunk in inner:
                    yield chunk
                return

            loop = asyncio.get_running_loop()
            deadline_at = loop.time() + timeout
            while True:
                remaining = deadline_at - loop.time()
                if remaining <= 0:
                    raise RunTimeoutError(timeout, run_id)
                try:
                    async with timeout_after(remaining, error_factory=lambda: RunTimeoutError(timeout, run_id)):
                        chunk = await anext(inner)
                except StopAsyncIteration:
                    return
                yield chunk
        finally:
            await inner.aclose()

    async def _stream_impl(
        self,
        user_input: str,
        *,
        system_prompt: str | None = None,
        conversation: list[CLIverMessage] | None = None,
        media: list[MediaContent] | None = None,
        extra_tools: list[CLIverTool] | None = None,
        mcp_servers: list[str] | None = None,
        tool_filter: Callable[[CLIverTool], bool] | None = None,
        options: dict[str, Any] | None = None,
        max_iterations: int | None = 50,
        execution_policy: ExecutionPolicy | None = None,
        parallel_tool_calls: bool | None = None,
        tool_timeout: float | None | _Unset = _UNSET,
        context_compactor: ContextCompactor | None = None,
        skill_dispatch: bool = True,
        on_event: EventHandler | None = None,
        run_id: str | None = None,
    ) -> AsyncIterator[CLIverMessageChunk]:
        prepared = await self._prepare_run(
            user_input,
            system_prompt=system_prompt,
            conversation=conversation,
            media=media,
            extra_tools=extra_tools,
            mcp_servers=mcp_servers,
            tool_filter=tool_filter,
            options=options,
            execution_policy=execution_policy,
            parallel_tool_calls=parallel_tool_calls,
            tool_timeout=tool_timeout,
            skill_dispatch=skill_dispatch,
        )
        decision_kwargs = {"decisions": prepared.decisions} if prepared.decisions else {}
        iterator = self._run_stream_loop(
            prepared.messages,
            prepared.tools,
            prepared.options,
            max_iterations,
            execution_policy=prepared.execution_policy,
            parallel_tool_calls=prepared.parallel_tool_calls,
            tool_timeout=prepared.tool_timeout,
            skill_state=prepared.skill_state,
            context_compactor=context_compactor,
            run_id=run_id,
            **_on_event_kwargs(on_event),
            **decision_kwargs,
        )
        try:
            async for chunk in iterator:
                yield chunk
        finally:
            await iterator.aclose()

    async def chat_structured(
        self,
        user_input: str,
        *,
        schema: Any,
        mode: StructuredMode = "auto",
        retries: int = 1,
        system_prompt: str | None = None,
        conversation: list[CLIverMessage] | None = None,
        media: list[MediaContent] | None = None,
        extra_tools: list[CLIverTool] | None = None,
        mcp_servers: list[str] | None = None,
        tool_filter: Callable[[CLIverTool], bool] | None = None,
        options: dict[str, Any] | None = None,
        max_iterations: int | None = 50,
        execution_policy: ExecutionPolicy | None = None,
        parallel_tool_calls: bool | None = None,
        tool_timeout: float | None | _Unset = _UNSET,
        run_timeout: float | None | _Unset = _UNSET,
        context_compactor: ContextCompactor | None | _Unset = _UNSET,
        skill_dispatch: bool = True,
        on_event: EventHandler | None = None,
        run_id: str | None = None,
    ) -> StructuredResponse:
        """Chat whose final answer must conform to *schema*.

        ``schema`` is a pydantic model class (the value comes back validated)
        or a JSON-Schema dict (the value is the parsed dict).  A schema
        instruction is always appended to the single system message — the
        model is asked for one bare JSON object — and ``mode`` adds the
        protocol's wire option on top:

        * ``auto`` — the broadest option: OpenAI-protocol ``response_format
          = {"type": "json_object"}``; Anthropic-protocol ``output_config``
          with the JSON schema.
        * ``json_schema`` — the strict schema option where the protocol has
          one (OpenAI ``json_schema`` block, Anthropic ``output_config``).
        * ``json_object`` — JSON mode only; prompt fallback on Anthropic.
        * ``prompt`` — no wire option at all: instruction and validation only.

        Options the caller sets in ``options`` always win over the mapping.
        The protocol is read from the primary ``llm`` binding — if fallbacks
        speak a different protocol, pass ``mode="prompt"`` or explicit
        options.  The wire mapping is protocol-level; no brand branches.

        A failed parse/validation retries up to ``retries`` more times.  The
        retry history is the original user turn (media included) plus only
        the most recent bad answer; older attempts are dropped.  It is
        followed by a corrective user turn built from a bounded, targeted
        error diff (pydantic errors reduced to ``path: message`` lines), so
        retries do not accumulate stale answers or validation noise.  The
        caller's ``conversation`` list is never mutated.  ``usage_total``
        sums every attempt; ``run_id`` is generated once and shared by every
        attempt's events.  ``run_timeout`` bounds the whole structured run —
        retries on one clock — not each attempt.  When every attempt fails,
        :class:`StructuredOutputError` carries the diagnostics, including the
        full ``last_error`` text.

        Every other parameter matches :meth:`chat`.
        """
        self._ensure_open()
        max_iterations = _validate_max_iterations(max_iterations)
        if mode not in STRUCTURED_MODES:
            raise ValueError(f"mode must be one of {list(STRUCTURED_MODES)}, got {mode!r}")
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise ValueError("retries must be a non-negative integer")
        run_id = resolve_run_id(run_id)
        timeout = self._effective_run_timeout(run_timeout)
        compactor = self._effective_context_compactor(context_compactor)
        return await self._with_run_deadline(
            self._chat_structured_impl(
                user_input,
                schema=schema,
                mode=mode,
                retries=retries,
                system_prompt=system_prompt,
                conversation=conversation,
                media=media,
                extra_tools=extra_tools,
                mcp_servers=mcp_servers,
                tool_filter=tool_filter,
                options=options,
                max_iterations=max_iterations,
                execution_policy=execution_policy,
                parallel_tool_calls=parallel_tool_calls,
                tool_timeout=tool_timeout,
                context_compactor=compactor,
                skill_dispatch=skill_dispatch,
                on_event=on_event,
                run_id=run_id,
            ),
            timeout,
            run_id,
        )

    async def _chat_structured_impl(
        self,
        user_input: str,
        *,
        schema: Any,
        mode: StructuredMode,
        retries: int,
        system_prompt: str | None,
        conversation: list[CLIverMessage] | None,
        media: list[MediaContent] | None,
        extra_tools: list[CLIverTool] | None,
        mcp_servers: list[str] | None,
        tool_filter: Callable[[CLIverTool], bool] | None,
        options: dict[str, Any] | None,
        max_iterations: int | None,
        execution_policy: ExecutionPolicy | None,
        parallel_tool_calls: bool | None,
        tool_timeout: float | None | _Unset,
        context_compactor: ContextCompactor | None,
        skill_dispatch: bool,
        on_event: EventHandler | None,
        run_id: str,
    ) -> StructuredResponse:
        instructed_system = "\n\n".join(part for part in (system_prompt, schema_instruction(schema)) if part)
        attempt_options = protocol_options(self.llm.protocol, schema=schema, mode=mode, options=options)
        # The original user turn, media embedded — reused when a retry has to
        # replay it into the conversation.  Built once; chat() builds its own
        # copy for the attempt that sends it directly.
        original_user = self._build_messages(user_input, None, None, media)[-1]
        base_history: list[CLIverMessage] = list(conversation or [])
        history = base_history
        next_input = user_input
        next_media = media
        usage_total: UsageInfo | None = None
        last_content: str | None = None
        for attempt in range(1, retries + 2):
            response = await self.chat(
                next_input,
                system_prompt=instructed_system,
                conversation=history,
                media=next_media,
                extra_tools=extra_tools,
                mcp_servers=mcp_servers,
                tool_filter=tool_filter,
                options=attempt_options,
                max_iterations=max_iterations,
                execution_policy=execution_policy,
                parallel_tool_calls=parallel_tool_calls,
                tool_timeout=tool_timeout,
                run_timeout=None,  # the structured run owns the clock
                context_compactor=context_compactor,
                skill_dispatch=skill_dispatch,
                on_event=on_event,
                run_id=run_id,
            )
            usage_total = _merge_usage(usage_total, response.usage_total)
            content = response.message.content if isinstance(response.message.content, str) else None
            last_content = content
            try:
                value = parse_structured(content, schema)
            except ValueError as exc:
                last_error = str(exc)
                if attempt == retries + 1:
                    raise StructuredOutputError(
                        f"Structured output failed after {attempt} attempt(s): {last_error}",
                        attempts=attempt,
                        last_error=last_error,
                        raw_content=last_content,
                        run_id=run_id,
                        response=response,
                    ) from exc
                # Rebuild the retry history: the original task plus only the
                # most recent bad answer.  Older attempts (their answers and
                # their corrective turns) add tokens without adding signal;
                # the corrective turn itself carries a bounded error diff.
                history = [
                    *base_history,
                    original_user,
                    CLIverMessage(role="assistant", content=content or ""),
                ]
                next_input = corrective_message(format_error_for_retry(exc))
                next_media = None
                continue
            return StructuredResponse(
                value=value,
                response=response,
                attempts=attempt,
                usage_total=usage_total,
                run_id=run_id,
            )
        raise AssertionError("unreachable — every loop path returns or raises")  # pragma: no cover

    async def run_skill(
        self,
        skill: Skill | str,
        user_input: str,
        *,
        system_prompt: str | None = None,
        conversation: list[CLIverMessage] | None = None,
        media: list[MediaContent] | None = None,
        extra_tools: list[CLIverTool] | None = None,
        mcp_servers: list[str] | None = None,
        options: dict[str, Any] | None = None,
        max_iterations: int | None = 50,
        execution_policy: ExecutionPolicy | None = None,
        parallel_tool_calls: bool | None = None,
        tool_timeout: float | None | _Unset = _UNSET,
        run_timeout: float | None | _Unset = _UNSET,
        context_compactor: ContextCompactor | None | _Unset = _UNSET,
        on_event: EventHandler | None = None,
        run_id: str | None = None,
    ) -> CLIverResponse:
        """Run one skill: pin its instructions, restrict tools, run the loop.

        ``skill`` is a skill name (resolved through this agent's
        :class:`~cliver_core.skill.SkillManager`) or an already-loaded
        :class:`~cliver_core.skill.Skill` object — a router that picked it
        from ``list_skills()`` can pass it directly.  The skill body is
        appended to the single system message (caller ``system_prompt``
        first, skill instructions after); a declared ``allowed-tools``
        frontmatter narrows the advertised tools to that set for the run —
        a non-empty allowlist matching zero available tools fails fast; an
        absent or empty list leaves tools unchanged.  The other call
        parameters mirror :meth:`chat` (except ``tool_filter`` and
        ``skill_dispatch``).

        ``execution_policy`` follows the skill's Option A semantics: a
        call-site policy applies verbatim; otherwise an agent-level policy
        is reused with ``cwd`` pinned to the skill's directory (so relative
        paths and bundled scripts resolve inside the skill); no agent
        policy → no ambient policy at all.

        ``run_id`` is resolved once here and forwarded to the inner
        :meth:`chat`, so the whole skill run — preamble included — shares one
        id.

        ``run_timeout`` bounds the whole skill run — skill loading,
        allowlist preflight and the delegated chat — on one clock; the inner
        :meth:`chat` inherits that deadline instead of starting its own.

        ``context_compactor`` follows :meth:`chat`'s contract and applies to
        the delegated chat.
        """
        self._ensure_open()
        max_iterations = _validate_max_iterations(max_iterations)
        run_id = resolve_run_id(run_id)
        timeout = self._effective_run_timeout(run_timeout)
        compactor = self._effective_context_compactor(context_compactor)
        return await self._with_run_deadline(
            self._run_skill_impl(
                skill,
                user_input,
                system_prompt=system_prompt,
                conversation=conversation,
                media=media,
                extra_tools=extra_tools,
                mcp_servers=mcp_servers,
                options=options,
                max_iterations=max_iterations,
                execution_policy=execution_policy,
                parallel_tool_calls=parallel_tool_calls,
                tool_timeout=tool_timeout,
                context_compactor=compactor,
                on_event=on_event,
                run_id=run_id,
            ),
            timeout,
            run_id,
        )

    async def stream_skill(
        self,
        skill: Skill | str,
        user_input: str,
        *,
        system_prompt: str | None = None,
        conversation: list[CLIverMessage] | None = None,
        media: list[MediaContent] | None = None,
        extra_tools: list[CLIverTool] | None = None,
        mcp_servers: list[str] | None = None,
        options: dict[str, Any] | None = None,
        max_iterations: int | None = 50,
        execution_policy: ExecutionPolicy | None = None,
        parallel_tool_calls: bool | None = None,
        tool_timeout: float | None | _Unset = _UNSET,
        run_timeout: float | None | _Unset = _UNSET,
        context_compactor: ContextCompactor | None | _Unset = _UNSET,
        on_event: EventHandler | None = None,
        run_id: str | None = None,
    ) -> AsyncIterator[CLIverMessageChunk]:
        """Streaming counterpart of :meth:`run_skill`.

        Pins the skill exactly as :meth:`run_skill` does and yields the same
        chunks as :meth:`stream`, with the same deadline, failover, and
        event contracts.
        """
        self._ensure_open()
        max_iterations = _validate_max_iterations(max_iterations)
        run_id = resolve_run_id(run_id)
        timeout = self._effective_run_timeout(run_timeout)
        compactor = self._effective_context_compactor(context_compactor)
        inner = self._stream_skill_impl(
            skill,
            user_input,
            system_prompt=system_prompt,
            conversation=conversation,
            media=media,
            extra_tools=extra_tools,
            mcp_servers=mcp_servers,
            options=options,
            max_iterations=max_iterations,
            execution_policy=execution_policy,
            parallel_tool_calls=parallel_tool_calls,
            tool_timeout=tool_timeout,
            context_compactor=compactor,
            on_event=on_event,
            run_id=run_id,
        )
        guarded = self._stream_with_deadline(inner, timeout, run_id)
        try:
            async for chunk in guarded:
                yield chunk
        finally:
            await guarded.aclose()

    async def _run_skill_impl(
        self,
        skill: Skill | str,
        user_input: str,
        *,
        system_prompt: str | None = None,
        conversation: list[CLIverMessage] | None = None,
        media: list[MediaContent] | None = None,
        extra_tools: list[CLIverTool] | None = None,
        mcp_servers: list[str] | None = None,
        options: dict[str, Any] | None = None,
        max_iterations: int | None = 50,
        execution_policy: ExecutionPolicy | None = None,
        parallel_tool_calls: bool | None = None,
        tool_timeout: float | None | _Unset = _UNSET,
        context_compactor: ContextCompactor | None = None,
        on_event: EventHandler | None = None,
        run_id: str | None = None,
    ) -> CLIverResponse:
        prepared = await self._prepare_skill_run(
            skill,
            user_input,
            system_prompt=system_prompt,
            extra_tools=extra_tools,
            mcp_servers=mcp_servers,
            execution_policy=execution_policy,
        )
        response = await self.chat(
            user_input,
            system_prompt=prepared.system_prompt,
            conversation=conversation,
            media=media,
            extra_tools=extra_tools,
            mcp_servers=mcp_servers,
            tool_filter=prepared.tool_filter,
            options=options,
            max_iterations=max_iterations,
            execution_policy=prepared.execution_policy,
            parallel_tool_calls=parallel_tool_calls,
            tool_timeout=tool_timeout,
            run_timeout=None,
            context_compactor=context_compactor,
            skill_dispatch=False,
            run_id=run_id,
            **_on_event_kwargs(on_event),
        )
        trace = getattr(response, "trace", None)
        if trace is None:
            return response
        skill = prepared.skill
        enriched = attach_pinned_skill(
            trace,
            name=skill.name,
            source=str(skill.source) if skill.source else None,
            allowed_tools=skill.allowed_tools,
        )
        return response.model_copy(update={"trace": enriched})

    async def _stream_skill_impl(
        self,
        skill: Skill | str,
        user_input: str,
        *,
        system_prompt: str | None = None,
        conversation: list[CLIverMessage] | None = None,
        media: list[MediaContent] | None = None,
        extra_tools: list[CLIverTool] | None = None,
        mcp_servers: list[str] | None = None,
        options: dict[str, Any] | None = None,
        max_iterations: int | None = 50,
        execution_policy: ExecutionPolicy | None = None,
        parallel_tool_calls: bool | None = None,
        tool_timeout: float | None | _Unset = _UNSET,
        context_compactor: ContextCompactor | None = None,
        on_event: EventHandler | None = None,
        run_id: str | None = None,
    ) -> AsyncIterator[CLIverMessageChunk]:
        prepared = await self._prepare_skill_run(
            skill,
            user_input,
            system_prompt=system_prompt,
            extra_tools=extra_tools,
            mcp_servers=mcp_servers,
            execution_policy=execution_policy,
        )
        iterator = self._stream_impl(
            user_input,
            system_prompt=prepared.system_prompt,
            conversation=conversation,
            media=media,
            extra_tools=extra_tools,
            mcp_servers=mcp_servers,
            tool_filter=prepared.tool_filter,
            options=options,
            max_iterations=max_iterations,
            execution_policy=prepared.execution_policy,
            parallel_tool_calls=parallel_tool_calls,
            tool_timeout=tool_timeout,
            context_compactor=context_compactor,
            skill_dispatch=False,
            on_event=on_event,
            run_id=run_id,
        )
        try:
            async for chunk in iterator:
                trace = getattr(chunk, "trace", None)
                if trace is not None:
                    skill = prepared.skill
                    enriched = attach_pinned_skill(
                        trace,
                        name=skill.name,
                        source=str(skill.source) if skill.source else None,
                        allowed_tools=skill.allowed_tools,
                    )
                    chunk = chunk.model_copy(update={"trace": enriched})
                yield chunk
        finally:
            await iterator.aclose()

    async def _prepare_skill_run(
        self,
        skill: Skill | str,
        user_input: str,
        *,
        system_prompt: str | None,
        extra_tools: list[CLIverTool] | None,
        mcp_servers: list[str] | None,
        execution_policy: ExecutionPolicy | None,
    ) -> _PreparedSkill:
        """Resolve the skill, build its system prompt, tool filter, and policy."""
        await self._preload_skills()
        if isinstance(skill, str):
            manager = self.skill_manager
            if manager is None:
                raise SkillError(
                    "no SkillManager configured — pass skill_manager=... to AgentCore to enable run_skill()"
                )
            loaded = manager.get_skill(skill)
            if loaded is None:
                available = manager.get_skill_names()
                raise SkillNotFoundError(
                    f"skill '{skill}' not found. Available skills: {', '.join(available) or '(none)'}"
                )
        else:
            loaded = skill

        skill_prompt = format_skill_body(loaded)
        combined_system = "\n\n".join(part for part in (system_prompt, skill_prompt) if part) or None

        tool_filter: Callable[[CLIverTool], bool] | None = None
        allowed = frozenset(loaded.allowed_tools or ())
        if allowed:
            pool, _ = await self._candidate_pool(extra_tools, mcp_servers, None, user_input)
            advertised = await self._finalize_tools(pool, None, None, user_input)
            names = {t.name for t in advertised}
            if not (allowed & names):
                raise SkillError(
                    f"skill '{loaded.name}' allows only tools {sorted(allowed)}, none of which are "
                    f"available (available: {sorted(names)}). Register the tools or connect the "
                    "MCP servers the skill needs."
                )
            dropped = sorted(allowed - names)
            if dropped:
                self.logger.warning(
                    "skill '%s' allows tools that are not currently available (dropped for this run): %s",
                    loaded.name,
                    ", ".join(dropped),
                )

            def skill_tool_filter(candidate: CLIverTool) -> bool:
                return candidate.name in allowed

            tool_filter = skill_tool_filter

        if execution_policy is not None:
            effective_policy: ExecutionPolicy | None = execution_policy
        elif self.execution_policy is not None:
            effective_policy = replace(self.execution_policy, cwd=loaded.base_dir)
        else:
            effective_policy = None

        return _PreparedSkill(
            system_prompt=combined_system,
            tool_filter=tool_filter,
            execution_policy=effective_policy,
            skill=loaded,
        )

    # ── Embedded model APIs (bindings-gated) ──────────────────
    #
    # Each method works only when a model is bound for its purpose in
    # ``bindings``; otherwise it raises CapabilityNotSupported.  The bound
    # ModelBinding is passed to the standalone implementation in
    # ``cliver_core.capabilities`` as-is — model configuration (provider,
    # endpoint, model name, defaults) stays encapsulated in the binding and
    # is never re-passed as loose arguments; only call-site parameters are.
    # ``submit_*()`` variants return a MediaJob immediately — the generation
    # runs in the background on the current event loop.

    async def image(
        self,
        prompt: str,
        *,
        media: list[MediaContent] | None = None,
        output_dir: str | None = None,
        **options,
    ) -> CLIverResponse:
        """Generate an image with the bound image model → ``capabilities.generate_image``.

        With several image bindings, a retryable failure (rate limit,
        timeout, 5xx) moves to the next binding of the same purpose.
        """
        return await self._media_with_failover(
            "image",
            lambda binding: capabilities.generate_image(
                prompt=prompt,
                binding=binding,
                media=media,
                output_dir=output_dir,
                **options,
            ),
        )

    def submit_image(self, prompt: str, **kwargs) -> MediaJob:
        """Start image generation; returns a MediaJob (see :meth:`image`)."""
        return self._submit("image", lambda: self.image(prompt, **kwargs))

    async def video(
        self,
        prompt: str,
        *,
        media: list[MediaContent] | None = None,
        output_dir: str | None = None,
        **options,
    ) -> CLIverResponse:
        """Generate a video with the bound video model → ``capabilities.generate_video``.

        With several video bindings, a retryable failure (rate limit,
        timeout, 5xx) moves to the next binding of the same purpose.
        """
        return await self._media_with_failover(
            "video",
            lambda binding: capabilities.generate_video(
                prompt=prompt,
                binding=binding,
                media=media,
                output_dir=output_dir,
                **options,
            ),
        )

    def submit_video(self, prompt: str, **kwargs) -> MediaJob:
        """Start video generation; returns a MediaJob (see :meth:`video`)."""
        return self._submit("video", lambda: self.video(prompt, **kwargs))

    async def tts(self, prompt: str, *, output_dir: str | None = None, **options) -> CLIverResponse:
        """Synthesize speech from *prompt* with the bound TTS model → ``capabilities.text_to_speech``.

        With several ``tts`` bindings, a retryable failure moves to the next
        binding of the same purpose.
        """
        return await self._media_with_failover(
            "tts",
            lambda binding: capabilities.text_to_speech(
                text=prompt,
                binding=binding,
                output_dir=output_dir,
                **options,
            ),
        )

    def submit_tts(self, prompt: str, **kwargs) -> MediaJob:
        """Start speech synthesis; returns a MediaJob (see :meth:`tts`)."""
        return self._submit("tts", lambda: self.tts(prompt, **kwargs))

    async def audio(self, prompt: str, *, output_dir: str | None = None, **options) -> CLIverResponse:
        """Legacy alias of :meth:`tts` (uses the ``audio`` binding)."""
        return await self._media_with_failover(
            "audio",
            lambda binding: capabilities.text_to_speech(
                text=prompt,
                binding=binding,
                output_dir=output_dir,
                **options,
            ),
        )

    def submit_audio(self, prompt: str, **kwargs) -> MediaJob:
        """Start audio generation; returns a MediaJob (see :meth:`audio`)."""
        return self._submit("audio", lambda: self.audio(prompt, **kwargs))

    async def asr(
        self,
        audio: MediaContent | bytes | str,
        *,
        language: str | None = None,
        **options,
    ) -> CLIverResponse:
        """Transcribe *audio* with the bound ASR model → ``capabilities.transcribe_audio``.

        *audio* may be a :class:`MediaContent`, raw ``bytes`` (assumed WAV),
        or a file path / URL.  ``language=None`` leaves any binding default in
        place.  With several ``asr`` bindings, a retryable failure moves to
        the next binding of the same purpose.
        """
        return await self._media_with_failover(
            "asr",
            lambda binding: capabilities.transcribe_audio(
                audio=audio,
                binding=binding,
                language=language,
                **options,
            ),
        )

    def submit_asr(self, audio: MediaContent | bytes | str, **kwargs) -> MediaJob:
        """Start transcription; returns a MediaJob (see :meth:`asr`)."""
        return self._submit("asr", lambda: self.asr(audio, **kwargs))

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_k: int | None = None,
        **options,
    ) -> list[RerankItem]:
        """Rerank *documents* against *query* with the bound rerank model → ``capabilities.rerank``.

        ``top_k=None`` leaves any binding default in place.  With several
        ``rerank`` bindings, a retryable provider failure moves to the next
        binding of the same purpose.
        """
        return await self._typed_with_failover(
            "rerank",
            lambda binding: capabilities.rerank(
                query=query,
                documents=documents,
                binding=binding,
                top_k=top_k,
                **options,
            ),
        )

    async def embed(self, texts: str | list[str], **options) -> EmbeddingsResult:
        """Embed *texts* with the bound embedding model → ``capabilities.embed``.

        With several ``embed`` bindings, a retryable provider failure moves to
        the next binding of the same purpose.
        """
        return await self._typed_with_failover(
            "embed",
            lambda binding: capabilities.embed(
                texts=texts,
                binding=binding,
                **options,
            ),
        )

    async def system_one(
        self,
        state: Any,
        questions: Mapping[str, Question],
        **options,
    ) -> SystemOneResult:
        """Predict structured answers for *questions* about *state*.

        A System One model reads the state plus typed questions and returns
        probabilities — a ``Choice``, a ``Score``, or a ``Noul`` (P(true)) —
        never generated text.  The call runs on ``bindings.system_one``;
        ``**options`` (``path``, ``timeout``, vendor knobs) override the
        binding's default call options.  With several ``system_one`` bindings,
        a retryable provider failure moves to the next binding of the same
        purpose.
        """

        async def call(binding: ModelBinding) -> Any:
            async with binding.lease_provider() as provider:
                return await provider.system_one(
                    state=state,
                    questions=questions,
                    model=binding.model,
                    **{**binding.call_defaults(), **options},
                )

        return await self._typed_with_failover("system_one", call)

    # ── Embedded API plumbing ─────────────────────────────────

    def _bindings_for(self, purpose: str) -> list[ModelBinding]:
        """Every binding for *purpose* (primary first) or fail with the binding hint."""
        self._ensure_open()
        bindings = self.bindings.get_all(purpose)
        if not bindings:
            example = "tts" if purpose == "audio" else purpose  # 'audio' is a legacy alias of tts
            raise CapabilityNotSupported(
                f"No model bound for '{purpose}' — set bindings.{purpose} "
                f"(e.g. ModelBinding.{example}(model='...', api_key='...', base_url='...')) to enable it."
            )
        return bindings

    def _require_binding(self, purpose: str) -> ModelBinding:
        return self._bindings_for(purpose)[0]

    async def _media_with_failover(
        self,
        purpose: str,
        call: Callable[[ModelBinding], Awaitable[CLIverResponse]],
    ) -> CLIverResponse:
        """Run a media capability across *purpose*'s bindings, primary first.

        Media failures are friendly ``CLIverResponse`` objects (``media`` is
        empty) carrying the swallowed error's ``retryable`` flag, so only a
        retryable failure advances to the next binding.  When every binding
        fails, the last response is returned — the same result a single
        binding gives today.
        """
        bindings = self._bindings_for(purpose)
        last = len(bindings) - 1
        for index, binding in enumerate(bindings):
            response = await call(binding)
            if response.media or not response.retryable or index == last:
                return response
        raise AssertionError("unreachable")  # pragma: no cover

    async def _typed_with_failover(
        self,
        purpose: str,
        call: Callable[[ModelBinding], Awaitable[Any]],
    ) -> Any:
        """Run a typed capability across *purpose*'s bindings, primary first.

        Typed capabilities (embed / rerank) raise instead of returning a
        failure response: only a retryable :class:`ProviderError` advances to
        the next binding, and the last error propagates when all fail.
        """
        bindings = self._bindings_for(purpose)
        last = len(bindings) - 1
        for index, binding in enumerate(bindings):
            try:
                return await call(binding)
            except ProviderError as exc:
                if not exc.retryable or index == last:
                    raise
        raise AssertionError("unreachable")  # pragma: no cover

    def _submit(self, purpose: str, factory: Callable[[], Awaitable[Any]]) -> MediaJob:
        """Schedule *factory* as a background job and return its handle.

        The binding is checked synchronously, so unsupported capabilities
        fail fast at submit time.  *factory* is a zero-arg callable (not a
        coroutine) so nothing is left un-awaited when the check fails.
        """
        self._ensure_open()
        self._require_binding(purpose)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError as exc:
            raise RuntimeError(
                "submit_*() requires a running event loop — use the awaitable "
                f"form (agent.{purpose}(...)) outside async code."
            ) from exc
        job = MediaJob(purpose, loop.create_task(factory()))
        self._media_jobs.add(job)
        job._task.add_done_callback(lambda _task: self._media_jobs.discard(job))
        return job

    # ── Lifecycle ─────────────────────────────────────────────

    async def arefresh_credentials(self) -> None:
        """Rotate the credentials of every binding on this agent.

        Delegates to :meth:`ModelBindings.arefresh` — primary and fallback
        bindings across every purpose.  Rotation is explicit: nothing refreshes
        automatically on a 401; the application decides when (TTL timer, or
        catch :class:`ProviderError` and call this).  In-flight calls finish on
        the provider they captured; replaced providers close at
        :meth:`aclose`.
        """
        self._ensure_open()
        await self.bindings.arefresh()

    async def aclose(self) -> None:
        """Release resources — close the providers the bindings built.

        Covers ``bindings.llm`` too: a chat provider the binding built (from
        ``api_key`` / ``base_url``) is closed here.  A caller-supplied
        ``provider=`` is never closed — whoever built it owns it.

        Idempotent and single-flight: concurrent callers await the same
        shutdown pass.  Once closed, every public entry point raises
        ``RuntimeError``; build a new agent for a new event loop.
        """
        if self._close_task is None:
            self._close_task = asyncio.ensure_future(self._close())
        await asyncio.shield(self._close_task)

    async def __aenter__(self) -> "AgentCore":
        """Return this agent for ``async with`` — see :meth:`open`."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close on context exit; an in-flight exception keeps propagating."""
        await self.aclose()

    async def _close(self) -> None:
        self._closed = True
        # Media jobs hold this agent's providers; cancel and drain them
        # before the providers go away.  A job that ignores cancellation
        # delays close (there is no way to force-kill a task).
        jobs = list(self._media_jobs)
        for job in jobs:
            job.cancel()
        if jobs:
            await asyncio.gather(*(job._task for job in jobs), return_exceptions=True)
        await self.bindings.aclose()

    def _ensure_open(self) -> None:
        """Reject calls on a closed agent with a clear error."""
        if self._closed:
            raise RuntimeError("AgentCore is closed — build a new agent for a new event loop")

    async def _preload_skills(self) -> None:
        """Load the skill cache off the loop before its synchronous accessors run."""
        if self.skill_manager is not None:
            await self.skill_manager.apreload()

    async def _prepare_run(
        self,
        user_input: str,
        *,
        system_prompt: str | None,
        conversation: list[CLIverMessage] | None,
        media: list[MediaContent] | None,
        extra_tools: list[CLIverTool] | None,
        mcp_servers: list[str] | None,
        tool_filter: Callable[[CLIverTool], bool] | None,
        options: dict[str, Any] | None,
        execution_policy: ExecutionPolicy | None,
        parallel_tool_calls: bool | None,
        tool_timeout: float | None | _Unset,
        skill_dispatch: bool,
    ) -> _PreparedRun:
        """The per-call preamble shared by ``chat()`` and ``stream()``.

        Runs inside the run deadline, so skill preloading, MCP startup,
        candidate selection, and message building are all bounded.
        """
        await self._preload_skills()
        effective_parallel = self.parallel_tool_calls if parallel_tool_calls is None else parallel_tool_calls
        effective_timeout = (
            self.tool_timeout if tool_timeout is _UNSET else _validate_timeout("tool_timeout", tool_timeout)
        )
        skill_state = self._skill_run_state(skill_dispatch)
        if self.mcp_client:
            await self.mcp_client.start()
        router = self._system_one_router()
        decisions: list[AgentDecisionTrace] = []
        mcp_tools: list[CLIverTool] | None = None
        if router is not None and self.mcp_client is not None:
            groups = await self.mcp_client.get_tools_by_server(servers=mcp_servers)
            eligible = {
                name: [tool for tool in tools if tool_filter is None or tool_filter(tool)]
                for name, tools in groups.items()
            }
            eligible = {name: tools for name, tools in eligible.items() if tools}
            decision = await router.select_mcp_servers(eligible, user_input)
            decisions.append(self._decision_record("mcp_servers", decision, list(decision.selected)))
            mcp_tools = [tool for name in decision.selected for tool in eligible[name]]
        pool, candidate_skills = await self._candidate_pool(
            extra_tools,
            mcp_servers,
            skill_state,
            user_input,
            mcp_tools=mcp_tools,
        )
        all_tools = await self._finalize_tools(
            pool,
            tool_filter,
            skill_state,
            user_input,
            router=router,
            decisions=decisions,
        )
        catalog = await self._skill_catalog_text(
            skill_state,
            user_input,
            candidate_skills,
            router=router,
            decisions=decisions,
        )
        if catalog:
            system_prompt = "\n\n".join(part for part in (system_prompt, catalog) if part)
        messages = self._build_messages(user_input, system_prompt, conversation, media)
        effective = execution_policy if execution_policy is not None else self.execution_policy
        return _PreparedRun(
            messages=messages,
            tools=all_tools,
            options=options or {},
            execution_policy=effective,
            parallel_tool_calls=effective_parallel,
            tool_timeout=effective_timeout,
            skill_state=skill_state,
            decisions=decisions,
        )

    def _effective_run_timeout(self, run_timeout: float | None | _Unset) -> float | None:
        """Per-call override for the run deadline (``_UNSET`` inherits)."""
        if run_timeout is _UNSET:
            return self.run_timeout
        return _validate_timeout("run_timeout", run_timeout)

    def _effective_context_compactor(
        self, context_compactor: ContextCompactor | None | _Unset
    ) -> ContextCompactor | None:
        """Per-call override for the context compactor (``_UNSET`` inherits)."""
        if context_compactor is _UNSET:
            return self.context_compactor
        return _validate_context_compactor("context_compactor", context_compactor)

    async def _compact_history(
        self,
        compactor: ContextCompactor,
        messages: list[CLIverMessage],
        *,
        iteration: int,
        run_id: str | None,
        model: str,
        last_usage: UsageInfo | None,
        record_usage: Callable[[UsageInfo], None],
    ) -> list[CLIverMessage]:
        """Run the seam once before a model call; core re-attaches the system message.

        The compactor sees a fresh list of the non-system history; ``None``
        leaves the history untouched.  A returned plan is materialized by
        core (validate, prepend the summary, record its usage); a returned
        history is validated as-is.  Nothing unvalidated reaches a provider.
        Exceptions propagate to the caller and run inside the run deadline.
        """
        system = messages[0] if messages and messages[0].role == "system" else None
        context = CompactionContext(
            messages=list(messages[1:] if system is not None else messages),
            iteration=iteration,
            run_id=run_id,
            model=model,
            last_usage=last_usage,
            record_usage=record_usage,
        )
        result = compactor(context)
        if inspect.isawaitable(result):
            result = await result
        if result is None:
            return messages
        if isinstance(result, CompactionPlan):
            compacted = materialize_compaction(result, context)
        else:
            compacted = validate_compacted_history(result)
        return ([system] if system is not None else []) + compacted

    async def _with_run_deadline(self, awaitable: Awaitable[_T], timeout: float | None, run_id: str) -> _T:
        """Await *awaitable* under the run's wall-clock budget."""
        if timeout is None:
            return await awaitable
        async with timeout_after(timeout, error_factory=lambda: RunTimeoutError(timeout, run_id)):
            return await awaitable

    # ── Re-Act Loop (non-streaming) ───────────────────────────

    async def _run_loop(
        self,
        messages: list[CLIverMessage],
        tools: list[CLIverTool],
        options: dict[str, Any],
        max_iterations: int | None,
        execution_policy: ExecutionPolicy | None = None,
        parallel_tool_calls: bool = False,
        tool_timeout: float | None = None,
        skill_state: SkillRunState | None = None,
        context_compactor: ContextCompactor | None = None,
        on_event: EventHandler | None = None,
        run_id: str | None = None,
        decisions: list[AgentDecisionTrace] | None = None,
    ) -> CLIverResponse:
        consecutive_errors = 0
        consecutive_denials = 0
        diagnostic_trace: list[dict] = []
        total_usage: UsageInfo | None = None
        last_usage: UsageInfo | None = None

        def record_usage(usage: UsageInfo) -> None:
            nonlocal total_usage
            total_usage = _merge_usage(total_usage, usage)

        # One tool-state object per run, shared across every tool batch.
        run_state = ToolRunState()
        recorder = RunTraceRecorder(run_id, decisions=decisions)
        # Ordered llm candidates — primary first, then same-purpose fallbacks.
        # ``active`` is sticky for this run: after a switch, later iterations
        # keep using the binding that worked.  Providers are built lazily and
        # cached by their binding.
        candidates = self.bindings.get_all("llm")
        active = 0

        iterations = itertools.count() if max_iterations is None else range(max_iterations)
        for _iteration in iterations:
            advertised_tools = [tool.name for tool in tools]
            advertised_skills = list(skill_state.advertised) if skill_state is not None else []
            active_skill = (
                skill_state.active.name if skill_state is not None and skill_state.active is not None else None
            )
            compacted = False
            # The context-window seam runs once per iteration, before the
            # failover retries: every binding in this iteration sees the same
            # history.
            if context_compactor is not None:
                before_compaction = messages
                messages = await self._compact_history(
                    context_compactor,
                    messages,
                    iteration=_iteration,
                    run_id=run_id,
                    model=candidates[active].model,
                    last_usage=last_usage,
                    record_usage=record_usage,
                )
                compacted = messages is not before_compaction
            attempts: list[AgentModelAttemptTrace] = []
            while True:
                binding = candidates[active]
                request = CLIverRequest(
                    messages=messages,
                    tools=tools or None,
                    model=binding.model,
                    options={**binding.params, **options},
                    run_id=run_id,
                )
                attempt_started = time.monotonic()
                provider_name: str | None = None
                try:
                    # The lease keeps a rotated-out provider open for exactly
                    # the duration of this model call.
                    async with binding.lease_provider() as provider:
                        provider_name = provider.provider_name()
                        response = await provider.chat(request)
                except ProviderError as exc:
                    attempts.append(
                        AgentModelAttemptTrace(
                            model=binding.model,
                            provider=provider_name,
                            outcome="error",
                            latency_ms=(time.monotonic() - attempt_started) * 1000,
                            error=str(exc),
                            retryable=exc.retryable,
                        )
                    )
                    if exc.retryable and active + 1 < len(candidates):
                        active += 1
                        continue
                    raise
                attempts.append(
                    AgentModelAttemptTrace(
                        model=binding.model,
                        provider=provider_name,
                        outcome="completed",
                        latency_ms=(time.monotonic() - attempt_started) * 1000,
                    )
                )
                break
            total_usage = _merge_usage(total_usage, response.usage)
            last_usage = response.usage
            msg = response.message
            tool_calls = msg.tool_calls or []
            hosted_tool_calls = self._hosted_tool_types(msg)
            recorder.record_proposed_tool_calls(_iteration, tool_calls)
            recorder.record_iteration(
                AgentIterationTrace(
                    index=_iteration,
                    model=binding.model,
                    provider=provider_name,
                    duration_ms=sum(attempt.latency_ms or 0.0 for attempt in attempts),
                    usage=response.usage,
                    advertised_tools=advertised_tools,
                    advertised_skills=advertised_skills,
                    hosted_tool_calls=hosted_tool_calls,
                    active_skill=active_skill,
                    compacted=compacted,
                    tool_call_ids=[tc.id for tc in tool_calls],
                    outcome="tool_calls" if tool_calls else "final_answer",
                    attempts=attempts,
                )
            )

            # Collect diagnostic data for this Re-Act iteration
            diagnostic_trace.append(
                {
                    "iteration": _iteration,
                    "model": binding.model,
                    "provider": provider.provider_name(),
                    "request": response.request_info,
                    "response": msg.native,
                    "message": msg.model_dump(exclude={"native", "native_protocol", "trace"}),
                }
            )

            if not tool_calls:
                msg.trace = diagnostic_trace
                return response.model_copy(
                    update={
                        "usage_total": total_usage,
                        "run_id": run_id,
                        "trace": recorder.build(status="completed", usage_total=total_usage),
                    }
                )

            messages.append(msg)
            # The policy is ambient around tool execution only — tools are
            # its sole consumer, and a scope that spans yields (streaming)
            # would leak into a consumer that abandons the generator.  The
            # run state is the same object for every batch of this run.
            with policy_scope(execution_policy), tool_run_state_scope(run_state), trace_scope(recorder):
                consecutive_errors, consecutive_denials, stop = await self._execute_tool_calls(
                    messages,
                    tool_calls,
                    consecutive_errors,
                    consecutive_denials,
                    tools,
                    parallel=parallel_tool_calls,
                    tool_timeout=tool_timeout,
                    run_id=run_id,
                    **_on_event_kwargs(on_event),
                )
            tools = self._narrow_tools_for_active_skill(tools, skill_state)
            self._record_trace_skill(recorder, skill_state, _iteration, tool_calls)
            if stop:
                return CLIverResponse(
                    message=CLIverMessage(
                        role="assistant",
                        content="Tool calls failed repeatedly. Please check the tool arguments or try a different "
                        "approach.",
                        trace=diagnostic_trace,
                    ),
                    usage=response.usage,
                    usage_total=total_usage,
                    run_id=run_id,
                    trace=recorder.build(status="stopped", usage_total=total_usage),
                )

        return CLIverResponse(
            message=CLIverMessage(
                role="assistant",
                content="Reached maximum iterations without a final answer.",
                trace=diagnostic_trace,
            ),
            usage_total=total_usage,
            run_id=run_id,
            trace=recorder.build(status="max_iterations", usage_total=total_usage),
        )

    # ── Re-Act Loop (streaming) ───────────────────────────────

    async def _run_stream_loop(
        self,
        messages: list[CLIverMessage],
        tools: list[CLIverTool],
        options: dict[str, Any],
        max_iterations: int | None,
        execution_policy: ExecutionPolicy | None = None,
        parallel_tool_calls: bool = False,
        tool_timeout: float | None = None,
        skill_state: SkillRunState | None = None,
        context_compactor: ContextCompactor | None = None,
        on_event: EventHandler | None = None,
        run_id: str | None = None,
        decisions: list[AgentDecisionTrace] | None = None,
    ) -> AsyncIterator[CLIverMessageChunk]:
        import json

        consecutive_errors = 0
        consecutive_denials = 0
        diagnostic_trace: list[dict] = []
        total_usage: UsageInfo | None = None
        last_usage: UsageInfo | None = None

        def record_usage(usage: UsageInfo) -> None:
            nonlocal total_usage
            total_usage = _merge_usage(total_usage, usage)

        run_state = ToolRunState()
        recorder = RunTraceRecorder(run_id, decisions=decisions)
        # Same sticky same-purpose failover as the non-streaming loop.  A
        # stream may switch bindings only before it has yielded a chunk for
        # this iteration — once bytes reached the consumer, a retry would
        # duplicate output.
        candidates = self.bindings.get_all("llm")
        active = 0

        iterations = itertools.count() if max_iterations is None else range(max_iterations)
        for _iteration in iterations:
            advertised_tools = [tool.name for tool in tools]
            advertised_skills = list(skill_state.advertised) if skill_state is not None else []
            active_skill = (
                skill_state.active.name if skill_state is not None and skill_state.active is not None else None
            )
            compacted = False
            # Same seam placement as the non-streaming loop: once per
            # iteration, before any binding attempt.
            if context_compactor is not None:
                before_compaction = messages
                messages = await self._compact_history(
                    context_compactor,
                    messages,
                    iteration=_iteration,
                    run_id=run_id,
                    model=candidates[active].model,
                    last_usage=last_usage,
                    record_usage=record_usage,
                )
                compacted = messages is not before_compaction
            attempts: list[AgentModelAttemptTrace] = []
            while True:
                binding = candidates[active]
                request = CLIverRequest(
                    messages=messages,
                    tools=tools or None,
                    model=binding.model,
                    options={**binding.params, **options},
                    run_id=run_id,
                )

                final_native: dict[str, Any] | None = None
                final_usage: UsageInfo | None = None
                emitted = False
                stream_iter: AsyncIterator[CLIverMessageChunk] | None = None
                attempt_started = time.monotonic()
                attempt_end: float | None = None
                provider_name: str | None = None
                # The lease spans the whole pull sequence, yields included:
                # the provider (and its HTTP stream) is in use until the
                # iterator is closed, even while the consumer is parked.
                async with binding.lease_provider() as provider:
                    provider_name = provider.provider_name()
                    try:
                        stream_iter = provider.stream(request)
                        async for raw in stream_iter:
                            if raw.native is not None:
                                # Terminal chunk — the SDK-aggregated native assistant
                                # message; consumed here, not forwarded.
                                final_native = raw.native
                                final_usage = raw.usage
                                attempt_end = time.monotonic()
                                continue
                            if raw.content or raw.vendor_ext:
                                emitted = True
                                yield CLIverMessageChunk(
                                    content=raw.content,
                                    vendor_ext=raw.vendor_ext,
                                )
                    except ProviderError as exc:
                        attempts.append(
                            AgentModelAttemptTrace(
                                model=binding.model,
                                provider=provider_name,
                                outcome="error",
                                latency_ms=(time.monotonic() - attempt_started) * 1000,
                                error=str(exc),
                                retryable=exc.retryable,
                            )
                        )
                        if exc.retryable and not emitted and active + 1 < len(candidates):
                            active += 1
                            continue
                        raise
                    finally:
                        # Close the provider iterator on every path — normal end,
                        # failover, run deadline, or consumer abandonment — so the
                        # underlying HTTP stream is released before unwinding.
                        if stream_iter is not None:
                            aclose = getattr(stream_iter, "aclose", None)
                            if aclose is not None:
                                await aclose()
                if attempt_end is None:
                    attempt_end = time.monotonic()
                attempts.append(
                    AgentModelAttemptTrace(
                        model=binding.model,
                        provider=provider_name,
                        outcome="completed",
                        latency_ms=(attempt_end - attempt_started) * 1000,
                    )
                )
                break

            if final_native is None:
                raise RuntimeError("Provider stream ended without a final native message")
            total_usage = _merge_usage(total_usage, final_usage)
            last_usage = final_usage
            # One conversion, exactly like the non-streaming path — the
            # streamed assistant keeps its native wire form and
            # passthrough-converts on the next request.
            assistant = CLIverMessage.from_native(final_native, provider.protocol)
            tool_calls = assistant.tool_calls or []
            hosted_tool_calls = self._hosted_tool_types(assistant)
            recorder.record_proposed_tool_calls(_iteration, tool_calls)
            recorder.record_iteration(
                AgentIterationTrace(
                    index=_iteration,
                    model=binding.model,
                    provider=provider_name,
                    duration_ms=sum(attempt.latency_ms or 0.0 for attempt in attempts),
                    usage=final_usage,
                    advertised_tools=advertised_tools,
                    advertised_skills=advertised_skills,
                    hosted_tool_calls=hosted_tool_calls,
                    active_skill=active_skill,
                    compacted=compacted,
                    tool_call_ids=[tc.id for tc in tool_calls],
                    outcome="tool_calls" if tool_calls else "final_answer",
                    attempts=attempts,
                )
            )

            # Collect diagnostic data for this streaming iteration.
            # Streaming has no response object — the request echo is built
            # inline and the message entry is fields-only.
            diagnostic_trace.append(
                {
                    "iteration": _iteration,
                    "model": binding.model,
                    "provider": provider.provider_name(),
                    "request": {
                        "model": request.model,
                        "options": request.options,
                        "system_prompt": next(
                            (m.content for m in request.messages if m.role == "system"),
                            None,
                        ),
                        "messages": [
                            m.model_dump(exclude={"native", "native_protocol", "trace"}) for m in request.messages
                        ],
                        "tools": [t.model_dump(exclude={"execute", "execute_async"}) for t in (request.tools or [])],
                    },
                    "message": assistant.model_dump(exclude={"native", "native_protocol"}),
                    "usage": final_usage.model_dump() if final_usage else None,
                    "usage_total": total_usage.model_dump() if total_usage else None,
                }
            )

            if not tool_calls:
                # Final answer — emit trace as a sentinel chunk
                yield CLIverMessageChunk(
                    run_id=run_id,
                    vendor_ext={"__llm_trace__": json.dumps(diagnostic_trace)},
                    trace=recorder.build(status="completed", usage_total=total_usage),
                )
                return

            messages.append(assistant)

            # Same scoping rule as the non-streaming loop: ambient around
            # tool execution only, never across a yield.  The run state is
            # shared by every batch of this run.
            with policy_scope(execution_policy), tool_run_state_scope(run_state), trace_scope(recorder):
                consecutive_errors, consecutive_denials, stop = await self._execute_tool_calls(
                    messages,
                    tool_calls,
                    consecutive_errors,
                    consecutive_denials,
                    tools,
                    parallel=parallel_tool_calls,
                    tool_timeout=tool_timeout,
                    run_id=run_id,
                    **_on_event_kwargs(on_event),
                )
            tools = self._narrow_tools_for_active_skill(tools, skill_state)
            self._record_trace_skill(recorder, skill_state, _iteration, tool_calls)
            if stop:
                yield CLIverMessageChunk(
                    run_id=run_id,
                    content="Tool calls failed repeatedly. Please check the tool arguments or try a different "
                    "approach.",
                )
                yield CLIverMessageChunk(
                    run_id=run_id,
                    vendor_ext={"__llm_trace__": json.dumps(diagnostic_trace)},
                    trace=recorder.build(status="stopped", usage_total=total_usage),
                )
                return

        yield CLIverMessageChunk(
            run_id=run_id,
            content="Reached maximum iterations without a final answer.",
        )
        yield CLIverMessageChunk(
            run_id=run_id,
            vendor_ext={"__llm_trace__": json.dumps(diagnostic_trace)},
            trace=recorder.build(status="max_iterations", usage_total=total_usage),
        )

    # ── Tool execution (shared by both loops) ─────────────────

    @staticmethod
    def _hosted_tool_types(message: CLIverMessage) -> list[str]:
        """Provider-hosted tool item types returned on one assistant message."""
        return [
            str(item.get("type"))
            for item in (message.hosted_tool_calls or ())
            if isinstance(item, dict) and item.get("type")
        ]

    @staticmethod
    def _record_trace_skill(
        recorder: RunTraceRecorder,
        skill_state: SkillRunState | None,
        iteration: int,
        tool_calls: Sequence[ToolCall],
    ) -> None:
        if skill_state is None or skill_state.active is None:
            return
        call_ids = [call.id for call in tool_calls if call.name == ACTIVATE_SKILL_TOOL]
        recorder.record_activated_skill(skill_state.active, iteration, call_ids)

    @staticmethod
    def _narrow_tools_for_active_skill(tools: list[CLIverTool], skill_state: SkillRunState | None) -> list[CLIverTool]:
        """Apply a newly activated skill to the next iteration's tool list.

        ``allowed-tools`` narrows the regular tools; an absent/empty allowlist
        changes nothing (same rule as :meth:`run_skill`).  A skill with bundled
        files also gets ``ReadSkillFile``, which survives narrowing because the
        skill body may rely on it.  Runs once per activation.
        """
        if skill_state is None or skill_state.active is None or skill_state.narrowed:
            return tools
        skill_state.narrowed = True
        allowed = frozenset(skill_state.active.allowed_tools or ())
        if allowed:
            tools = [tool for tool in tools if tool.name in allowed]
        if skill_state.active.files and not any(tool.name == READ_SKILL_FILE_TOOL for tool in tools):
            tools = [*tools, make_read_skill_file_tool(skill_state)]
        return tools

    async def _execute_tool_calls(
        self,
        messages: list[CLIverMessage],
        tool_calls: list[ToolCall],
        consecutive_errors: int,
        consecutive_denials: int,
        tools: list[CLIverTool],
        *,
        parallel: bool = False,
        tool_timeout: float | None = None,
        on_event: EventHandler | None = None,
        run_id: str | None = None,
    ) -> tuple[int, int, bool]:
        """Execute a batch of tool calls and append results to messages.

        ``tools`` is the exact set this call advertised to the model
        (``_gather_tools`` output) — execution resolves against it, and only
        it: a registry tool, skill tool, or MCP server tool that was not
        advertised is rejected before the permission check.

        ``parallel`` runs the tool bodies concurrently; permission checks
        stay sequential in tool-call order, and results are appended in the
        original order either way.  A batch that stops the loop (streak cap)
        has already run every call in parallel mode — sequential mode stops
        before the remaining calls.

        ``tool_timeout`` bounds each call's execution, never its permission
        check.

        Denials share the consecutive cap with errors: five in a row of
        either (or mixed, since each resets the other's streak) stops the
        loop with the failure response.

        Returns (consecutive_errors, consecutive_denials, should_stop).
        """
        by_name = {t.name: t for t in tools}

        if parallel and len(tool_calls) > 1:
            results = await self._execute_tool_calls_parallel(
                tool_calls, by_name, tool_timeout, on_event, run_id=run_id
            )
            for tc, result in zip(tool_calls, results, strict=True):
                messages.append(
                    CLIverMessage(
                        role="tool",
                        content=self._format_tool_result(result),
                        tool_call_id=tc.id,
                    )
                )
                consecutive_errors, consecutive_denials, stop = self._track_tool_result(
                    result, consecutive_errors, consecutive_denials
                )
                if stop:
                    return consecutive_errors, consecutive_denials, True
            return consecutive_errors, consecutive_denials, False

        for tc in tool_calls:
            result = await self._execute_tool(
                tc,
                by_name.get(tc.name),
                tool_timeout=tool_timeout,
                on_event=on_event,
                run_id=run_id,
            )
            messages.append(
                CLIverMessage(
                    role="tool",
                    content=self._format_tool_result(result),
                    tool_call_id=tc.id,
                )
            )
            consecutive_errors, consecutive_denials, stop = self._track_tool_result(
                result, consecutive_errors, consecutive_denials
            )
            if stop:
                return consecutive_errors, consecutive_denials, True

        return consecutive_errors, consecutive_denials, False

    async def _execute_tool_calls_parallel(
        self,
        tool_calls: list[ToolCall],
        by_name: dict[str, CLIverTool],
        tool_timeout: float | None,
        on_event: EventHandler | None,
        *,
        run_id: str | None = None,
    ) -> list[list[dict]]:
        """Check permissions in order, then run the approved bodies at once.

        Returns results in the original tool-call order.  Every call emits
        ``tool.start``; denied calls emit ``tool.permission_denied`` and
        ``tool.end`` while the checks run, and all allowed bodies are
        launched together afterwards.
        """
        results: list[list[dict] | None] = [None] * len(tool_calls)
        launches: list[tuple[int, ToolCall, CLIverTool | None]] = []

        for index, tc in enumerate(tool_calls):
            tool = by_name.get(tc.name)
            start = time.monotonic()
            await self._emit(
                ToolEvent(
                    event=ToolEventType.START,
                    run_id=run_id,
                    tool_name=tc.name,
                    tool_call_id=tc.id,
                    args=tc.args,
                ),
                on_event,
            )
            if tool is None:
                results[index] = await self._reject_unavailable(tc, on_event=on_event, start=start, run_id=run_id)
                continue
            denial = await self._check_permission(tc, tool)
            if denial is None:
                launches.append((index, tc, tool))
                continue
            await self._emit(
                ToolEvent(
                    event=ToolEventType.PERMISSION_DENIED,
                    run_id=run_id,
                    tool_name=tc.name,
                    tool_call_id=tc.id,
                    args=tc.args,
                    error=denial[0]["error"],
                ),
                on_event,
            )
            await self._emit(
                ToolEvent(
                    event=ToolEventType.END,
                    run_id=run_id,
                    tool_name=tc.name,
                    tool_call_id=tc.id,
                    result=_truncate(self._format_tool_result(denial), 500),
                    duration_ms=(time.monotonic() - start) * 1000,
                ),
                on_event,
            )
            results[index] = denial

        async def run(index: int, tc: ToolCall, tool: CLIverTool | None) -> None:
            results[index] = await self._execute_tool_body(
                tc,
                tool,
                tool_timeout=tool_timeout,
                on_event=on_event,
                start=time.monotonic(),
                run_id=run_id,
            )

        if launches:
            await asyncio.gather(*(run(*launch) for launch in launches))
        return [result if result is not None else [] for result in results]

    def _track_tool_result(
        self,
        result: list[dict],
        consecutive_errors: int,
        consecutive_denials: int,
    ) -> tuple[int, int, bool]:
        """Update the error/denial streaks from one result; True stops the loop."""
        if self._is_denied(result):
            return 0, consecutive_denials + 1, consecutive_denials + 1 >= self.max_consecutive_errors
        if self._is_error(result):
            return consecutive_errors + 1, 0, consecutive_errors + 1 >= self.max_consecutive_errors
        return 0, 0, False

    # ── Helpers ────────────────────────────────────────────────

    def _build_messages(
        self,
        user_input: str,
        system_prompt: str | None,
        conversation: list[CLIverMessage] | None,
        media: list[MediaContent] | None = None,
    ) -> list[CLIverMessage]:
        # Merge builtin system prompt + caller's extra context into one message.
        # Conversation shaping (Anthropic's _split_system, the message's native
        # builders) expects a single system message — merging here avoids
        # provider-level complexity.
        parts: list[str] = []
        if self._builtin_system_prompt:
            parts.append(self._builtin_system_prompt)
        if system_prompt:
            parts.append(system_prompt)
        merged_system = "\n\n".join(parts) if parts else None

        messages: list[CLIverMessage] = []
        if merged_system:
            messages.append(CLIverMessage(role="system", content=merged_system))
        if conversation:
            messages.extend(conversation)

        if media:
            # Embed media into the user message as content blocks
            content_parts: list[dict] = [{"type": "text", "text": user_input}]
            from cliver_core.media import add_media_content_to_message_parts

            add_media_content_to_message_parts(content_parts, media)
            messages.append(CLIverMessage(role="user", content=content_parts))
        else:
            messages.append(CLIverMessage(role="user", content=user_input))
        return messages

    def _skill_run_state(self, enabled: bool) -> SkillRunState | None:
        """Per-run activation state; None disables skill dispatch entirely."""
        if not enabled or self.skill_manager is None:
            return None
        return SkillRunState()

    def _system_one_router(self) -> SystemOneRouter | None:
        if not self.use_system_one:
            return None
        binding = getattr(self.bindings, "system_one", None)
        if binding is None:
            logger.debug("use_system_one=True but no system_one binding is configured; auto decisions stay off")
            return None
        return SystemOneRouter(binding=binding, policy=self.system_one_policy)

    @staticmethod
    def _decision_record(
        stage: str,
        decision: SystemOneDecision,
        selected_names: Sequence[str],
    ) -> AgentDecisionTrace:
        return AgentDecisionTrace(
            stage=stage,
            outcome=decision.outcome,
            candidate_count=decision.candidate_count,
            selected=list(selected_names) if decision.outcome == "selected" else [],
            reason=decision.reason,
        )

    async def _skill_catalog_text(
        self,
        skill_state: SkillRunState | None,
        user_input: str,
        skills: list[Skill] | None = None,
        *,
        router: SystemOneRouter | None = None,
        decisions: list[AgentDecisionTrace] | None = None,
    ) -> str | None:
        """Render the system-prompt skill summary for this call.

        ``skills`` is the guardrail's candidate pool; ``None`` means the full
        catalogue (direct callers).  ``skill_selector`` still runs on top
        (sync or async); ``total`` is always the full catalogue size.  No
        manager or no skills → no section.
        """
        if skill_state is None or self.skill_manager is None:
            return None
        all_skills = self.skill_manager.list_skills()
        if not all_skills:
            return None
        selected = list(skills) if skills is not None else list(all_skills)
        if self.skill_selector is not None:
            selected = self.skill_selector(selected, user_input)
            if inspect.isawaitable(selected):
                selected = await selected
            selected = list(selected)
        elif self.candidate_selector is None:
            selected = sorted(selected, key=lambda skill: skill.name)
        if router is not None and decisions is not None:
            if self.skill_selector is not None or self.candidate_selector is not None:
                owner = "skill_selector" if self.skill_selector is not None else "candidate_selector"
                decisions.append(
                    AgentDecisionTrace(
                        stage="skills",
                        outcome="skipped",
                        candidate_count=len(selected),
                        reason=f"{owner} owns skill selection",
                    )
                )
            else:
                decision = await router.select_skills(selected, user_input)
                decisions.append(self._decision_record("skills", decision, [skill.name for skill in decision.selected]))
                selected = list(decision.selected)
        shown = selected[: self.skill_summary_limit]
        skill_state.advertised = [skill.name for skill in shown]
        return format_skill_catalog(shown, total=len(all_skills))

    async def _candidate_pool(
        self,
        extra: list[CLIverTool] | None,
        mcp_servers: list[str] | None,
        skill_state: SkillRunState | None,
        user_input: str,
        *,
        mcp_tools: list[CLIverTool] | None = None,
    ) -> tuple[list[CLIverTool], list[Skill]]:
        """Gather the raw candidates and apply the cross-category guardrail.

        Skills are candidates only while dispatch is on; ``run_skill`` pins
        its skill, so the selector receives an empty skill list there.
        """
        tools = list(self.tool_registry.all_tools)
        if mcp_tools is not None:
            tools.extend(mcp_tools)
        elif self.mcp_client:
            tools.extend(await self.mcp_client.get_tools(servers=mcp_servers))
        if extra:
            tools.extend(extra)
        skills = list(self.skill_manager.list_skills()) if skill_state is not None and self.skill_manager else []
        if self.candidate_selector is not None:
            selected = self.candidate_selector(tools, skills, user_input)
            if inspect.isawaitable(selected):
                selected = await selected
            tools, skills = list(selected[0]), list(selected[1])
        return tools, skills

    async def _finalize_tools(
        self,
        tools: list[CLIverTool],
        tool_filter: Callable[[CLIverTool], bool] | None,
        skill_state: SkillRunState | None,
        user_input: str,
        *,
        router: SystemOneRouter | None = None,
        decisions: list[AgentDecisionTrace] | None = None,
    ) -> list[CLIverTool]:
        """Apply the tool-only guardrail, the per-call filter, and skill tools."""
        tools = list(tools)
        if self.tool_selector is not None:
            selected = self.tool_selector(tools, user_input)
            if inspect.isawaitable(selected):
                selected = await selected
            tools = list(selected)
        if tool_filter:
            tools = [t for t in tools if tool_filter(t)]
        if router is not None and decisions is not None:
            if self.tool_selector is not None or self.candidate_selector is not None:
                owner = "tool_selector" if self.tool_selector is not None else "candidate_selector"
                decisions.append(
                    AgentDecisionTrace(
                        stage="tools",
                        outcome="skipped",
                        candidate_count=len(tools),
                        reason=f"{owner} owns tool selection",
                    )
                )
            else:
                decision = await router.select_tools(tools, user_input)
                decisions.append(self._decision_record("tools", decision, [tool.name for tool in decision.selected]))
                tools = list(decision.selected)
        # Skill-control tools are infrastructure, appended after the caller's
        # filter so a tool filter can never orphan one from the other.
        if skill_state is not None and self.skill_manager is not None:
            regular_names = {t.name for t in tools}
            collisions = regular_names & SKILL_TOOL_NAMES
            if collisions:
                raise ValueError(
                    f"tool name(s) {sorted(collisions)} are reserved for skill dispatch — "
                    "rename the tool or configure no skill_manager"
                )
            tools.append(make_find_skills_tool(self.skill_manager, self.skill_search))
            tools.append(make_activate_skill_tool(self.skill_manager, skill_state, regular_names))
        return tools

    async def _execute_tool(
        self,
        tc: ToolCall,
        tool: CLIverTool | None = None,
        *,
        tool_timeout: float | None = None,
        on_event: EventHandler | None = None,
        run_id: str | None = None,
    ) -> list[dict]:
        """Execute a single tool call. Emits TOOL_START, TOOL_PERMISSION_DENIED,
        TOOL_END, or TOOL_ERROR events.

        ``tool`` is the advertised definition for this call.  ``None`` means
        the model called a tool this run did not advertise — the call is
        rejected before the permission check, so a filtered or disallowed
        tool can never run (and never prompts).  ``on_event`` is the call-site
        handler (see :meth:`chat`).  ``tool_timeout`` bounds execution only —
        the permission check (which may prompt a human) is never timed.
        """
        start = time.monotonic()
        await self._emit(
            ToolEvent(
                event=ToolEventType.START,
                run_id=run_id,
                tool_name=tc.name,
                tool_call_id=tc.id,
                args=tc.args,
            ),
            on_event,
        )
        if tool is None:
            return await self._reject_unavailable(tc, on_event=on_event, start=start, run_id=run_id)
        denial = await self._check_permission(tc, tool)
        if denial is not None:
            await self._emit(
                ToolEvent(
                    event=ToolEventType.PERMISSION_DENIED,
                    run_id=run_id,
                    tool_name=tc.name,
                    tool_call_id=tc.id,
                    args=tc.args,
                    error=denial[0]["error"],
                ),
                on_event,
            )
            await self._emit(
                ToolEvent(
                    event=ToolEventType.END,
                    run_id=run_id,
                    tool_name=tc.name,
                    tool_call_id=tc.id,
                    result=_truncate(self._format_tool_result(denial), 500),
                    duration_ms=(time.monotonic() - start) * 1000,
                ),
                on_event,
            )
            return denial
        return await self._execute_tool_body(
            tc,
            tool,
            tool_timeout=tool_timeout,
            on_event=on_event,
            start=start,
            run_id=run_id,
        )

    async def _execute_tool_body(
        self,
        tc: ToolCall,
        tool: CLIverTool | None,
        *,
        tool_timeout: float | None,
        on_event: EventHandler | None,
        start: float,
        run_id: str | None = None,
    ) -> list[dict]:
        """Run one approved call (START already emitted) and emit END/ERROR.

        Only a raise from the tool body (or its timeout) becomes a tool-error
        result.  A handler raise propagates unchanged, matching the inference
        surface — handler exceptions are never swallowed.
        """
        try:
            result = await self._execute_with_timeout(tc, tool, tool_timeout)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            duration = (time.monotonic() - start) * 1000
            self.logger.warning("Tool '%s' failed: %s", tc.name, e)
            await self._emit(
                ToolEvent(
                    event=ToolEventType.ERROR,
                    run_id=run_id,
                    tool_name=tc.name,
                    tool_call_id=tc.id,
                    error=str(e),
                    duration_ms=duration,
                ),
                on_event,
            )
            return [{"error": str(e)}]
        await self._emit(
            ToolEvent(
                event=ToolEventType.END,
                run_id=run_id,
                tool_name=tc.name,
                tool_call_id=tc.id,
                result=_truncate(self._format_tool_result(result), 500),
                duration_ms=(time.monotonic() - start) * 1000,
            ),
            on_event,
        )
        return result

    async def _execute_with_timeout(
        self,
        tc: ToolCall,
        tool: CLIverTool | None,
        tool_timeout: float | None,
    ) -> list[dict]:
        """Dispatch the call, cancelling it once ``tool_timeout`` elapses."""
        if tool_timeout is None:
            return await self._dispatch_tool(tc, tool)
        try:
            return await asyncio.wait_for(self._dispatch_tool(tc, tool), timeout=tool_timeout)
        except asyncio.TimeoutError:
            raise TimeoutError(f"Tool '{tc.name}' timed out after {tool_timeout:g}s") from None

    async def _dispatch_tool(self, tc: ToolCall, tool: CLIverTool | None) -> list[dict]:
        """Run an advertised tool; the caller has already guarded ``None``.

        Routing follows the tool's ``origin``: ``"mcp"`` tools go through the
        MCP client, everything else executes the advertised definition
        (``"local"``).  A tool's name is never used to decide routing — a
        local tool may be named ``mcp__...``.  There is deliberately no
        registry fallback: advertisement is the execution boundary.
        """
        if tool is None:
            return [{"error": f"Tool '{tc.name}' is not available for this call"}]
        if tool.origin == "mcp":
            if not self.mcp_client:
                return [{"error": "No MCP client configured"}]
            return await self.mcp_client.call_tool(tc.name, tc.args)
        # Async tools run on this loop — their timeout/cancellation reaches
        # them, and they may use loop-bound resources.  Sync tools run in the
        # executor so a blocking body never stalls the loop.
        if tool.execute_async is not None:
            return await tool.execute_async(**tc.args)
        if inspect.iscoroutinefunction(tool.execute):
            return await tool.execute(**tc.args)
        return await asyncio.to_thread(tool.execute, **tc.args)

    async def _reject_unavailable(
        self,
        tc: ToolCall,
        *,
        on_event: EventHandler | None,
        start: float,
        run_id: str | None = None,
    ) -> list[dict]:
        """Return the normal error result for an unadvertised tool call."""
        message = f"Tool '{tc.name}' is not available for this call"
        self.logger.warning("Rejected unadvertised tool call: %s", tc.name)
        await self._emit(
            ToolEvent(
                event=ToolEventType.ERROR,
                run_id=run_id,
                tool_name=tc.name,
                tool_call_id=tc.id,
                error=message,
                duration_ms=(time.monotonic() - start) * 1000,
            ),
            on_event,
        )
        return [{"error": message}]

    async def _emit(self, event: ToolEvent, on_event: EventHandler | None = None) -> None:
        record_tool_event(event)
        await dispatch_event(self.on_event, event)
        await dispatch_event(on_event, event)

    def _tool_category(self, name: str, tool: CLIverTool | None) -> ToolCategory:
        """Resolve a tool's permission category: overrides first, then the
        tool's ``safety`` flag.  Unknown tools (and unannotated MCP tools)
        fail closed to ASK."""
        override = self.safety_overrides.get(name)
        if override is not None:
            return override
        if tool is not None and tool.safety == "safe":
            return ToolCategory.SAFE
        return ToolCategory.ASK

    async def _check_permission(self, tc: ToolCall, tool: CLIverTool | None) -> list[dict] | None:
        """Gate one tool call: ``None`` means it may run, a result list means
        it is denied.  Callback exceptions fail closed — a broken permission
        prompt never widens permissions."""
        if self.permission_callback is None:
            return None
        if self._tool_category(tc.name, tool) is not ToolCategory.ASK:
            return None
        context = ToolCallContext(
            tool_name=tc.name,
            args=tc.args,
            server=tc.name.split("__")[1] if tc.name.startswith("mcp__") else None,
            category=ToolCategory.ASK,
        )
        try:
            decision = await self.permission_callback(context)
        except Exception as e:
            decision = Decision.deny(f"permission callback failed: {e}")
        if decision.action is DecisionAction.ALLOW:
            return None
        reason = decision.reason or "denied by permission callback"
        return [{"error": f"Permission denied: {reason}", "denied": True}]

    @staticmethod
    def _is_error(result: list[dict]) -> bool:
        """Check if any result dict contains an 'error' key."""
        if not result:
            return False
        return any(isinstance(r, dict) and "error" in r for r in result)

    @staticmethod
    def _is_denied(result: list[dict]) -> bool:
        """Check if a result is a permission denial (counted separately from
        errors: the tool never ran)."""
        if not result:
            return False
        return any(isinstance(r, dict) and r.get("denied") is True for r in result)

    @staticmethod
    def _format_tool_result(result: list[dict]) -> str:
        """Format tool result for a ToolMessage."""
        if not result:
            return "(no output)"

        if len(result) == 1 and isinstance(result[0], dict):
            r = result[0]
            if "error" in r:
                return f"Error: {r['error']}"
            if "text" in r:
                return str(r["text"])
            if "tool_result" in r:
                return str(r["tool_result"])

        import json

        return json.dumps(result, ensure_ascii=False, default=str)


def _merge_usage(total: UsageInfo | None, usage: UsageInfo | None) -> UsageInfo | None:
    """Add one model call's usage to a run total.

    ``None`` usage means the provider did not report it, so it contributes
    nothing. Cache-read counts are summed across the calls that reported
    them: a known count is never erased by a call that omitted it.
    """
    if usage is None:
        return total
    if total is None:
        return usage
    return UsageInfo(
        input_tokens=total.input_tokens + usage.input_tokens,
        output_tokens=total.output_tokens + usage.output_tokens,
        cache_read_input_tokens=_merge_optional(
            total.cache_read_input_tokens,
            usage.cache_read_input_tokens,
        ),
    )


def _merge_optional(left: int | None, right: int | None) -> int | None:
    """Sum two optional counts; ``None`` means "not reported"."""
    if left is None:
        return right
    if right is None:
        return left
    return left + right


def _on_event_kwargs(on_event: EventHandler | None) -> dict[str, EventHandler]:
    """Forward a call-site handler only when one was given.

    Keeps the default call path unchanged, so overrides of the internal
    loop methods that predate per-call handlers keep working.
    """
    return {"on_event": on_event} if on_event is not None else {}


def _truncate(text: str, max_len: int) -> str:
    """Truncate a string for event display."""
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."
