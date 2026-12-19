"""Opt-in WebSearch tool backed by a configured search API provider."""

import logging
from typing import Optional

from cliver_core.tool import CLIverTool, tool
from cliver_core.web import WebProvider, WebProviderError, WebSearchResult, search_provider_from_env

logger = logging.getLogger(__name__)

DEFAULT_COUNT = 10
MAX_COUNT = 50
MAX_CONTENT_CHARS = 2000
MAX_OUTPUT_CHARS = 30000

_DESCRIPTION = (
    "Search the web and return ranked results (title, URL, summary/snippet) from a "
    "configured search API provider instead of scraping a search engine. Supports query "
    "operators such as site:, -site:, quoted phrases, lang:, after:, and before: where the "
    "provider supports them.\n\n"
    "Use WebFetch to read a specific result URL; use need_content=true to ask the provider "
    "for page content when available (larger output)."
)

_DOC = """Search the web with a configured search API provider and return ranked results.

Args:
    query: The search query. Supports operators such as site:, -site:,
        quoted phrases, lang:, after:, and before: where supported.
    count: Number of results to return (default 10, max 50; capped by provider).
    need_content: Include page content/excerpts when the provider returns them.
"""


def _parse_count(count: object) -> tuple[int | None, str | None]:
    if count is None:
        return DEFAULT_COUNT, None
    if isinstance(count, bool):
        return None, f"count must be an integer between 1 and {MAX_COUNT} (got {count!r})"
    try:
        value = int(count)
    except (TypeError, ValueError):
        return None, f"count must be an integer between 1 and {MAX_COUNT} (got {count!r})"
    if value < 1 or value > MAX_COUNT:
        return None, f"count must be an integer between 1 and {MAX_COUNT} (got {count!r})"
    return value, None


def _format_results(query: str, results: list[WebSearchResult], need_content: bool) -> str:
    if not results:
        return f"No web results found for: {query}"
    lines = [f'Web search results for "{query}" ({len(results)}):']
    for index, item in enumerate(results, 1):
        title = item.title or "(untitled)"
        lines.append(f"{index}. {title}")
        if item.url:
            lines.append(f"   URL: {item.url}")
        meta = [part for part in (item.site_name, item.date) if part]
        if meta:
            lines.append(f"   Source: {' | '.join(meta)}")
        summary = item.summary or item.snippet
        if summary:
            lines.append(f"   {summary}")
        if need_content and item.content:
            content = item.content
            if len(content) > MAX_CONTENT_CHARS:
                content = content[:MAX_CONTENT_CHARS] + "... (content truncated)"
            lines.append("   Content:")
            lines.extend(f"      {line}" for line in content.splitlines())
    text = "\n".join(lines)
    if len(text) > MAX_OUTPUT_CHARS:
        text = text[:MAX_OUTPUT_CHARS] + "\n... (output truncated)"
    return text


def _run_search(
    provider: WebProvider | None,
    query: str,
    count: object,
    need_content: bool,
) -> list[dict]:
    if not isinstance(query, str) or not query.strip():
        return [{"error": "query must be a non-empty string"}]
    query = query.strip()
    requested_count, error = _parse_count(count)
    if error is not None:
        return [{"error": error}]

    if provider is None:
        try:
            provider = search_provider_from_env()
        except ValueError as exc:
            return [{"error": f"WebSearch configuration error: {exc}"}]
    if provider is None:
        return [
            {
                "error": (
                    "WebSearch is not configured: set CLIVER_SEARCH_PROVIDER to deepseek, tavily, "
                    "brave, serper, or bocha (with its API key), or configure web.search in config.json."
                )
            }
        ]

    limit = min(requested_count or DEFAULT_COUNT, provider.max_count)
    try:
        results = provider.search(query, count=limit, need_content=bool(need_content))
    except WebProviderError as exc:
        return [{"error": f"WebSearch failed: {exc}"}]
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("WebSearch failed: %s", exc)
        return [{"error": f"WebSearch failed: {exc}"}]
    return [{"text": _format_results(query, results, bool(need_content))}]


def _build_tool(provider: WebProvider | None) -> CLIverTool:
    def web_search(query: str, count: Optional[int] = None, need_content: bool = False) -> list[dict]:
        return _run_search(provider, query, count, need_content)

    web_search.__doc__ = _DOC
    return tool(name="WebSearch", description=_DESCRIPTION, safety="safe")(web_search)


def make_web_search_tool(provider: WebProvider | None = None) -> CLIverTool:
    """Return the single ``WebSearch`` tool definition.

    ``provider`` binds the tool to one configured provider; ``None`` resolves
    ``CLIVER_SEARCH_*`` from the environment at call time.
    """
    return _build_tool(provider)


__all__ = ["make_web_search_tool"]
