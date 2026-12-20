"""Opt-in WebSearch tool backed by configured search API providers."""

import logging
from collections.abc import Mapping, Sequence
from typing import Optional

from cliver_core.tool import CLIverTool, tool
from cliver_core.web import (
    SearchOptions,
    SearchRegistry,
    SearchResponse,
    WebProvider,
    WebProviderError,
    search_provider_from_env,
)

logger = logging.getLogger(__name__)

DEFAULT_COUNT = 10
MAX_COUNT = 50
MAX_CONTENT_CHARS = 2000
MAX_OUTPUT_CHARS = 30000

_DESCRIPTION = (
    "Search the web and return ranked results (title, URL, summary/snippet) from a "
    "configured search API provider instead of scraping a search engine. Supports query "
    "operators such as site:, -site:, quoted phrases, lang:, after:, and before: where the "
    "provider supports them, plus normalized options (freshness, domain filters, language, "
    "region, safe_search, need_content) and an optional provider name when several are "
    "configured.\n\n"
    "Normalized options: count (1-50), freshness (day, week, month, year, YYYY-MM-DD, or "
    "YYYY-MM-DD..YYYY-MM-DD), include_domains/exclude_domains (domain strings; tencent "
    "accepts one include domain or up to five excluded domains), language, region, "
    "safe_search, and need_content. Unsupported options return a clear error.\n\n"
    "Provider-specific options are passed as a JSON object in provider_options. For "
    "provider tencent: mode (0=public web, 1=authoritative vertical, 2=mixed), industry "
    '(Tencent vertical-domain value, e.g. news, acad, finance), switch ("open_summary"), and deeplinks (boolean; '
    "returns attachment sub-links). For provider bocha: summary (boolean).\n\n"
    "Use WebFetch to read a specific result URL; use need_content=true to ask the provider "
    "for page content when available (larger output)."
)

_DOC = """Search the web with a configured search API provider and return ranked results.

Args:
    query: The search query. Supports operators such as site:, -site:,
        quoted phrases, lang:, after:, and before: where supported.
    count: Number of results to return (default 10, max 50; capped by provider).
    need_content: Include page content/excerpts when the provider returns them.
    provider: Optional configured provider name (for example tencent, bocha,
        deepseek, tavily, brave, or serper). Defaults to the configured default.
    freshness: day, week, month, year, YYYY-MM-DD, or YYYY-MM-DD..YYYY-MM-DD
        where the provider supports it.
    include_domains: Restrict results to these domains where supported.
    exclude_domains: Exclude results from these domains where supported.
    language: Language filter where supported.
    region: Region filter where supported.
    safe_search: Safe-search preference where supported.
    provider_options: Provider-specific JSON object. Tencent: mode, industry,
        switch, deeplinks. Bocha: summary.
"""


def _parse_count(count: object, default: int = DEFAULT_COUNT) -> tuple[int | None, str | None]:
    if count is None:
        return default, None
    if isinstance(count, bool):
        return None, f"count must be an integer between 1 and {MAX_COUNT} (got {count!r})"
    try:
        value = int(count)
    except (TypeError, ValueError):
        return None, f"count must be an integer between 1 and {MAX_COUNT} (got {count!r})"
    if value < 1 or value > MAX_COUNT:
        return None, f"count must be an integer between 1 and {MAX_COUNT} (got {count!r})"
    return value, None


def _parse_domains(value: object, name: str) -> tuple[tuple[str, ...] | None, str | None]:
    if value is None:
        return (), None
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
        return None, f"{name} must be a list of domain strings"
    domains = tuple(item.strip() for item in value if item.strip())
    return domains, None


def _parse_text_option(value: object, name: str) -> tuple[str | None, str | None]:
    if value is None:
        return None, None
    if not isinstance(value, str):
        return None, f"{name} must be a string"
    return value.strip() or None, None


def _parse_provider_options(value: object) -> tuple[dict | None, str | None]:
    if value is None:
        return {}, None
    if not isinstance(value, dict):
        return None, "provider_options must be an object"
    return dict(value), None


def _format_results(query: str, response: SearchResponse, need_content: bool) -> str:
    if not response.results:
        return f"No web results found for: {query}"
    lines = [
        f'Web search results for "{query}" ({len(response.results)}):',
        f"Provider: {response.provider}",
    ]
    for index, item in enumerate(response.results, 1):
        title = item.title or "(untitled)"
        lines.append(f"{index}. {title}")
        if item.url:
            lines.append(f"   URL: {item.url}")
        meta = [part for part in (item.source or item.site_name, item.published_at or item.date) if part]
        if meta:
            lines.append(f"   Source: {' | '.join(meta)}")
        summary = item.summary or item.snippet
        if summary:
            lines.append(f"   {summary}")
        deeplinks = item.metadata.get("deeplinks") if isinstance(item.metadata, dict) else None
        if isinstance(deeplinks, list):
            for link in deeplinks:
                if isinstance(link, dict) and link.get("url"):
                    lines.append(f"   Link: {link.get('title') or 'link'} — {link['url']}")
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
    registry: SearchRegistry | None,
    provider: WebProvider | None,
    query: str,
    count: object,
    need_content: bool,
    *,
    provider_name: object = None,
    freshness: object = None,
    include_domains: object = None,
    exclude_domains: object = None,
    language: object = None,
    region: object = None,
    safe_search: object = None,
    provider_options: object = None,
    default_count: int = DEFAULT_COUNT,
) -> list[dict]:
    if not isinstance(query, str) or not query.strip():
        return [{"error": "query must be a non-empty string"}]
    query = query.strip()
    requested_count, error = _parse_count(count, default_count)
    if error is not None:
        return [{"error": error}]
    selected, error = _parse_text_option(provider_name, "provider")
    if error is not None:
        return [{"error": error}]
    include, error = _parse_domains(include_domains, "include_domains")
    if error is not None:
        return [{"error": error}]
    exclude, error = _parse_domains(exclude_domains, "exclude_domains")
    if error is not None:
        return [{"error": error}]
    freshness_value, error = _parse_text_option(freshness, "freshness")
    if error is not None:
        return [{"error": error}]
    language_value, error = _parse_text_option(language, "language")
    if error is not None:
        return [{"error": error}]
    region_value, error = _parse_text_option(region, "region")
    if error is not None:
        return [{"error": error}]
    if safe_search is not None and not isinstance(safe_search, bool):
        return [{"error": "safe_search must be a boolean"}]
    extra, error = _parse_provider_options(provider_options)
    if error is not None:
        return [{"error": error}]

    options = SearchOptions(
        count=requested_count or DEFAULT_COUNT,
        need_content=bool(need_content),
        freshness=freshness_value,
        include_domains=include or (),
        exclude_domains=exclude or (),
        language=language_value,
        region=region_value,
        safe_search=safe_search,
        provider_options=extra or {},
    )

    if registry is None and provider is None:
        try:
            active = search_provider_from_env()
        except ValueError as exc:
            return [{"error": f"WebSearch configuration error: {exc}"}]
        if active is None:
            return [
                {
                    "error": (
                        "WebSearch is not configured: set CLIVER_SEARCH_PROVIDER to deepseek, tavily, "
                        "brave, serper, bocha, or tencent (with its API key), or configure web.search in config.json."
                    )
                }
            ]
        if selected and selected.strip().lower() != active.name:
            return [{"error": f"unknown search provider {selected!r}; configured: {active.name}"}]
        provider = active

    try:
        if registry is not None:
            response = registry.search(query, options, provider=selected)
        else:
            assert provider is not None
            response = provider.search_response(query, options)
    except WebProviderError as exc:
        return [{"error": f"WebSearch failed: {exc}"}]
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("WebSearch failed: %s", exc)
        return [{"error": f"WebSearch failed: {exc}"}]
    return [{"text": _format_results(query, response, bool(need_content))}]


def _build_tool(
    registry: SearchRegistry | None,
    provider: WebProvider | None,
    default_count: int,
    description: str,
) -> CLIverTool:
    _fixed_provider = provider

    def web_search(
        query: str,
        count: Optional[int] = None,
        need_content: bool = False,
        provider: Optional[str] = None,
        freshness: Optional[str] = None,
        include_domains: Optional[list[str]] = None,
        exclude_domains: Optional[list[str]] = None,
        language: Optional[str] = None,
        region: Optional[str] = None,
        safe_search: Optional[bool] = None,
        provider_options: Optional[dict] = None,
    ) -> list[dict]:
        return _run_search(
            registry,
            _fixed_provider,
            query,
            count,
            need_content,
            provider_name=provider,
            freshness=freshness,
            include_domains=include_domains,
            exclude_domains=exclude_domains,
            language=language,
            region=region,
            safe_search=safe_search,
            provider_options=provider_options,
            default_count=default_count,
        )

    web_search.__doc__ = _DOC
    return tool(name="WebSearch", description=description, safety="safe")(web_search)


def make_web_search_tool(
    provider: WebProvider | None = None,
    *,
    providers: Mapping[str, WebProvider] | None = None,
    default_provider: str | None = None,
    fallback_providers: Sequence[str] = (),
    default_count: int = DEFAULT_COUNT,
) -> CLIverTool:
    """Return the single ``WebSearch`` tool definition.

    ``provider`` binds the tool to one configured provider; ``None`` resolves
    ``CLIVER_SEARCH_*`` from the environment at call time.  Pass ``providers``
    (a name-to-provider mapping) to let the tool select a provider and fall
    back to others on retryable failures.
    """
    if providers is not None and provider is not None:
        raise ValueError("pass either provider= or providers=, not both")
    if providers is not None:
        registry = SearchRegistry(providers, default=default_provider, fallback=fallback_providers)
    elif provider is not None:
        if default_provider not in (None, provider.name):
            raise ValueError(f"default_provider {default_provider!r} does not match provider {provider.name!r}")
        if fallback_providers:
            raise ValueError("fallback_providers requires providers=")
        registry = SearchRegistry({provider.name: provider}, default=provider.name)
    else:
        if default_provider is not None or fallback_providers:
            raise ValueError("default_provider/fallback_providers require providers=")
        registry = None
    if not isinstance(default_count, int) or isinstance(default_count, bool) or not 1 <= default_count <= MAX_COUNT:
        raise ValueError(f"default_count must be an integer between 1 and {MAX_COUNT}")
    description = _DESCRIPTION
    if registry is not None:
        configured = ", ".join(f"{name}{' (default)' if name == registry.default else ''}" for name in registry.names())
        description += f"\n\nConfigured providers: {configured}."
    elif provider is not None:
        description += f"\n\nConfigured provider: {provider.name}."
    return _build_tool(registry, provider, default_count, description)


__all__ = ["make_web_search_tool"]
