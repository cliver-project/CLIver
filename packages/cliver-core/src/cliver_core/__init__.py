"""cliver-core — the embeddable AgentCore library."""

from cliver_core import presets  # noqa: I001 — submodule, imported as a namespace
from cliver_core.agent import AgentCore, CandidateSelector, ToolSelector
from cliver_core.bindings import (
    CapabilityNotSupported,
    ModelBinding,
    ModelBindings,
)
from cliver_core.capabilities import (
    embed,
    generate_image,
    generate_video,
    rerank,
    text_to_speech,
    transcribe_audio,
)
from cliver_core.client_options import ClientOptions
from cliver_core.compaction import CompactionContext, CompactionPlan, CompactionSplit, ContextCompactor
from cliver_core.compactors import LlmCompactor
from cliver_core.errors import LoopAffinityError, MediaReferenceError, ProviderError, RunTimeoutError
from cliver_core.events import EventHandler
from cliver_core.media import MediaContent
from cliver_core.media_jobs import MediaJob
from cliver_core.messages import (
    CLIverMessage,
    CLIverMessageChunk,
    ToolCall,
    UsageInfo,
)
from cliver_core.pipeline import (
    FailurePolicy,
    InputBuilder,
    PipelineContext,
    PipelineResult,
    PipelineStep,
    SkillPipeline,
    StepOutput,
    StepResult,
    StepRunResult,
    StepRunner,
)
from cliver_core.policy import (
    SAFE_ENV_VARS,
    Decision,
    DecisionAction,
    EnvSpec,
    ExecutionPolicy,
    PermissionCallback,
    ToolCallContext,
    ToolCategory,
)
from cliver_core.skill import Skill, SkillError, SkillManager, SkillNotFoundError
from cliver_core.skill_tools import SkillSearch, SkillSelector
from cliver_core.system_one import SystemOnePolicy
from cliver_core.structured import StructuredOutputError, StructuredResponse
from cliver_core.tool import CLIverTool, ToolRegistry, tool
from cliver_core.trace import (
    AgentDecisionTrace,
    AgentIterationTrace,
    AgentModelAttemptTrace,
    AgentRunTrace,
    AgentSkillTrace,
    AgentToolCallTrace,
)

__all__ = [
    "AgentCore",
    "CapabilityNotSupported",
    "ClientOptions",
    "CLIverMessage",
    "CLIverMessageChunk",
    "CompactionContext",
    "CompactionPlan",
    "CompactionSplit",
    "ContextCompactor",
    "LlmCompactor",
    "LoopAffinityError",
    "MediaJob",
    "MediaReferenceError",
    "ModelBinding",
    "ModelBindings",
    "ProviderError",
    "RunTimeoutError",
    "ToolCall",
    "UsageInfo",
    "CLIverTool",
    "CandidateSelector",
    "ToolRegistry",
    "ToolSelector",
    "tool",
    "EventHandler",
    "MediaContent",
    # Application-facing agent-run trace
    "AgentDecisionTrace",
    "AgentIterationTrace",
    "AgentModelAttemptTrace",
    "AgentRunTrace",
    "AgentSkillTrace",
    "AgentToolCallTrace",
    # Agent Skills (SKILL.md) loading, run_skill, and model-driven dispatch
    "Skill",
    "SkillError",
    "SkillManager",
    "SkillNotFoundError",
    "SkillSearch",
    "SkillSelector",
    "SystemOnePolicy",
    # Structured output (schema-validated chat)
    "StructuredOutputError",
    "StructuredResponse",
    # Deterministic skill pipelines (sub-agent style)
    "FailurePolicy",
    "InputBuilder",
    "PipelineContext",
    "PipelineResult",
    "PipelineStep",
    "SkillPipeline",
    "StepOutput",
    "StepResult",
    "StepRunResult",
    "StepRunner",
    # Tool permission + execution policy
    "Decision",
    "DecisionAction",
    "EnvSpec",
    "ExecutionPolicy",
    "PermissionCallback",
    "SAFE_ENV_VARS",
    "ToolCallContext",
    "ToolCategory",
    # Ready-made bindings for well-known providers
    "presets",
    # Standalone capability calls (also importable from cliver_core.capabilities)
    "embed",
    "generate_image",
    "generate_video",
    "rerank",
    "text_to_speech",
    "transcribe_audio",
]
