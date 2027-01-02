"""Shared wide-pass + close-read System One ranking engine.

Used by both :class:`~cliver_core.system_one.selector.SystemOneSelector` and
the core auto decision policy.  Candidate labels/summaries/details are built
by the caller; this module owns only the two-stage decision mechanics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

from cliver_core.errors import ProviderError
from cliver_core.system_one.types import Choice, ChoiceAnswer, Noul, NoulAnswer, Question, SystemOneResult

if TYPE_CHECKING:
    from cliver_core.bindings import ModelBinding

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RankCandidate:
    """One candidate as presented to the decision model."""

    name: str
    summary: str
    detail: str


def one_line(text: str, limit: int) -> str:
    """Collapse whitespace and truncate — criteria values are one-line text."""
    return " ".join((text or "").split())[:limit]


@dataclass
class _Ranked:
    index: int
    candidate: RankCandidate
    wide: float = 0.0
    fit: float | None = None
    choice_score: float = 0.0


class SystemOneRanker:
    """Rank labelled candidates with the existing two-stage System One flow."""

    def __init__(
        self,
        *,
        binding: "ModelBinding",
        close_read: bool,
        fit_threshold: float = 0.3,
        chunk_size: int = 20,
        shortlist: int = 12,
        timeout: float | None = None,
    ) -> None:
        self.binding = binding
        self.close_read = close_read
        self.fit_threshold = fit_threshold
        self.chunk_size = chunk_size
        self.shortlist = shortlist
        self.timeout = timeout

    async def rank(
        self,
        kind: str,
        candidates: Sequence[RankCandidate],
        query: str,
        *,
        top_k: int,
    ) -> list[int]:
        """Return selected original indices in original order."""
        entries = [_Ranked(index=index, candidate=candidate) for index, candidate in enumerate(candidates)]
        if not entries:
            return []
        await self._wide_pass(kind, entries, query)
        ordered = sorted(entries, key=lambda entry: (-entry.wide, entry.index))[: self.shortlist]
        if self.close_read:
            ordered = await self._close_read(kind, ordered, query)
            kept = [entry for entry in ordered if entry.fit is not None and entry.fit >= self.fit_threshold]
            ordered = kept or ordered
        return sorted(entry.index for entry in ordered[:top_k])

    async def _wide_pass(self, kind: str, entries: Sequence[_Ranked], query: str) -> None:
        singular = kind[:-1]
        for chunk_index, start in enumerate(range(0, len(entries), self.chunk_size)):
            chunk = list(entries[start : start + self.chunk_size])
            question_name = f"{kind}_{chunk_index}"
            question = Choice(
                instructions=(
                    f"User request:\n{query}\n\n"
                    f"Which {singular} is most likely needed to fulfill this request? "
                    "Choose the closest option even if none is a perfect match."
                ),
                criteria={entry.candidate.name: entry.candidate.summary for entry in chunk},
            )
            result = await self._predict(query, {question_name: question})
            answer = result.answers.get(question_name)
            if not isinstance(answer, ChoiceAnswer):
                raise ProviderError(f"System One returned no choice answer for '{question_name}'")
            for entry in chunk:
                entry.wide = float(answer.probabilities.get(entry.candidate.name, 0.0))

    async def _close_read(self, kind: str, shortlist: Sequence[_Ranked], query: str) -> list[_Ranked]:
        singular = kind[:-1]
        choice_name = f"{kind}_close"
        questions: dict[str, Question] = {
            choice_name: Choice(
                instructions=(
                    f"User request:\n{query}\n\n"
                    f"Which {singular} is most likely needed to fulfill this request? "
                    "Compare the detailed descriptions and choose the best match."
                ),
                criteria={entry.candidate.name: entry.candidate.detail for entry in shortlist},
            )
        }
        for position, entry in enumerate(shortlist):
            questions[f"{kind}_fit_{position}"] = Noul(
                instructions=(
                    f"User request:\n{query}\n\n"
                    f"Would using the {singular} '{entry.candidate.name}' help fulfill this request?\n\n"
                    f"{entry.candidate.detail}"
                )
            )

        result = await self._predict(query, questions)
        choice_answer = result.answers.get(choice_name)
        if not isinstance(choice_answer, ChoiceAnswer):
            raise ProviderError(f"System One returned no choice answer for '{choice_name}'")
        for position, entry in enumerate(shortlist):
            fit_answer = result.answers.get(f"{kind}_fit_{position}")
            if not isinstance(fit_answer, NoulAnswer):
                raise ProviderError(f"System One returned no noul answer for '{kind}_fit_{position}'")
            entry.fit = float(fit_answer.noul)
            entry.choice_score = float(choice_answer.probabilities.get(entry.candidate.name, 0.0))

        return sorted(shortlist, key=lambda entry: (-entry.choice_score, entry.index))

    async def _predict(self, query: str, questions: dict[str, Question]) -> SystemOneResult:
        options = dict(self.binding.call_defaults())
        if self.timeout is not None:
            options["timeout"] = self.timeout
        async with self.binding.lease_provider() as provider:
            return await provider.system_one(
                state=query,
                questions=questions,
                model=self.binding.model,
                **options,
            )
