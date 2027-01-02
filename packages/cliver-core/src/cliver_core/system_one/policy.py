"""Core-owned System One decision policy for MCP servers, tools, and skills."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

from cliver_core.skill import Skill
from cliver_core.system_one.ranker import RankCandidate, SystemOneRanker, one_line
from cliver_core.tool import CLIverTool

if TYPE_CHECKING:
    from cliver_core.bindings import ModelBinding

__all__ = ["SystemOneDecision", "SystemOnePolicy", "SystemOneRouter"]

logger = logging.getLogger(__name__)

DecisionOutcome = Literal["selected", "skipped", "fallback"]


@dataclass(frozen=True)
class SystemOnePolicy:
    """Configuration for the core System One decision pipeline."""

    min_mcp_servers: int = 3
    min_tools: int = 10
    min_skills: int = 5
    top_k_mcp_servers: int = 3
    top_k_tools: int = 10
    top_k_skills: int = 5
    chunk_size: int = 20
    shortlist: int = 12
    close_read: bool | None = None
    fit_threshold: float = 0.3
    summary_chars: int = 120
    detail_chars: int = 600
    timeout: float | None = None

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("min_mcp_servers", self.min_mcp_servers, 0),
            ("min_tools", self.min_tools, 0),
            ("min_skills", self.min_skills, 0),
            ("top_k_mcp_servers", self.top_k_mcp_servers, 1),
            ("top_k_tools", self.top_k_tools, 1),
            ("top_k_skills", self.top_k_skills, 1),
            ("chunk_size", self.chunk_size, 1),
            ("shortlist", self.shortlist, 1),
            ("summary_chars", self.summary_chars, 1),
            ("detail_chars", self.detail_chars, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum} (got {value!r})")
        if not 0.0 <= self.fit_threshold <= 1.0:
            raise ValueError(f"fit_threshold must be in [0, 1] (got {self.fit_threshold})")
        if self.timeout is not None and self.timeout <= 0:
            raise ValueError(f"timeout must be positive (got {self.timeout})")
        if self.close_read is not False:
            caps = max(self.top_k_mcp_servers, self.top_k_tools, self.top_k_skills)
            if self.shortlist < caps:
                raise ValueError(
                    f"shortlist must cover top_k_mcp_servers/top_k_tools/top_k_skills "
                    f"(got shortlist={self.shortlist}, top_k={caps})"
                )
            if self.shortlist > 15:
                raise ValueError(
                    "shortlist must be at most 15 — the close read sends one Choice plus one "
                    "Noul per candidate, and decision-model APIs cap a request at 16 questions"
                )

    def resolved_close_read(self, binding: "ModelBinding") -> bool:
        if self.close_read is None:
            return binding.protocol != "local"
        return self.close_read


@dataclass
class SystemOneDecision:
    """Result of one decision stage; ``selected`` is always a subset of input."""

    selected: list[Any]
    outcome: DecisionOutcome
    candidate_count: int
    reason: str | None = None


class SystemOneRouter:
    """Run fail-open System One choices for one agent run."""

    def __init__(self, *, binding: "ModelBinding", policy: SystemOnePolicy) -> None:
        from cliver_core.bindings import ModelBinding

        if not isinstance(binding, ModelBinding):
            raise TypeError("SystemOneRouter requires a ModelBinding")
        if binding.purpose not in (None, "system_one"):
            raise ValueError(
                f"SystemOneRouter needs a system_one binding, got purpose '{binding.purpose}' — "
                "build it with ModelBinding.system_one(...) or a system-one preset."
            )
        self.binding = binding
        self.policy = policy
        self._ranker = SystemOneRanker(
            binding=binding,
            close_read=policy.resolved_close_read(binding),
            fit_threshold=policy.fit_threshold,
            chunk_size=policy.chunk_size,
            shortlist=policy.shortlist,
            timeout=policy.timeout,
        )

    async def select_mcp_servers(
        self,
        servers: Mapping[str, Sequence[CLIverTool]],
        query: str,
    ) -> SystemOneDecision:
        names = list(servers)
        candidates: list[RankCandidate] = []
        for name in names:
            tools = list(servers[name])
            summary_bits = [
                f"{tool.name}: {one_line(tool.description or tool.name, self.policy.summary_chars)}" for tool in tools
            ]
            detail_bits = [
                f"{tool.name}: "
                f"{one_line(tool.long_description or tool.description or tool.name, self.policy.detail_chars)}"
                for tool in tools
            ]
            candidates.append(
                RankCandidate(
                    name=name,
                    summary=one_line(f"{name} — " + "; ".join(summary_bits), self.policy.summary_chars),
                    detail=one_line(f"{name} — " + "; ".join(detail_bits), self.policy.detail_chars),
                )
            )
        return await self._select(
            "servers",
            names,
            candidates,
            query,
            threshold=self.policy.min_mcp_servers,
            top_k=self.policy.top_k_mcp_servers,
        )

    async def select_tools(self, tools: Sequence[CLIverTool], query: str) -> SystemOneDecision:
        candidates = [
            RankCandidate(
                name=tool.name,
                summary=one_line(tool.description or "", self.policy.summary_chars),
                detail=one_line(tool.long_description or tool.description or "", self.policy.detail_chars),
            )
            for tool in tools
        ]
        return await self._select(
            "tools",
            list(tools),
            candidates,
            query,
            threshold=self.policy.min_tools,
            top_k=self.policy.top_k_tools,
        )

    async def select_skills(self, skills: Sequence[Skill], query: str) -> SystemOneDecision:
        candidates = [
            RankCandidate(
                name=skill.name,
                summary=one_line(skill.description or "", self.policy.summary_chars),
                detail=one_line(
                    f"{skill.description or ''}\n\n{skill.body}" if skill.body else (skill.description or ""),
                    self.policy.detail_chars,
                ),
            )
            for skill in skills
        ]
        return await self._select(
            "skills",
            list(skills),
            candidates,
            query,
            threshold=self.policy.min_skills,
            top_k=self.policy.top_k_skills,
        )

    async def _select(
        self,
        kind: str,
        items: list[Any],
        candidates: list[RankCandidate],
        query: str,
        *,
        threshold: int,
        top_k: int,
    ) -> SystemOneDecision:
        count = len(items)
        if count <= threshold:
            return SystemOneDecision(items, "skipped", count, f"candidate count {count} <= {threshold}")
        if not (query or "").strip():
            return SystemOneDecision(items, "skipped", count, "empty query")
        if len({candidate.name for candidate in candidates}) != count:
            logger.warning("System One %s selection skipped: duplicate candidate names", kind)
            return SystemOneDecision(items, "fallback", count, "duplicate candidate names")
        try:
            indices = await self._ranker.rank(kind, candidates, query, top_k=top_k)
        except Exception as exc:
            logger.warning("System One %s selection failed; keeping all %d candidates: %s", kind, count, exc)
            return SystemOneDecision(items, "fallback", count, str(exc))
        return SystemOneDecision([items[index] for index in indices], "selected", count)
