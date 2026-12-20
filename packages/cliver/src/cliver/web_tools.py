"""Build CLIver's web tools from the ``web`` config section and env overrides.

Environment variables win over config-file entries, matching the CLI's other
settings:

- ``CLIVER_SEARCH_PROVIDER`` / ``CLIVER_SEARCH_API_KEY`` /
  ``CLIVER_SEARCH_BASE_URL`` / ``CLIVER_SEARCH_TIMEOUT``
- ``CLIVER_FETCH_PROVIDER`` / ``CLIVER_FETCH_API_KEY`` /
  ``CLIVER_FETCH_BASE_URL`` / ``CLIVER_FETCH_TIMEOUT``

When ``CLIVER_FETCH_PROVIDER`` is not set, ``CLIVER_SEARCH_PROVIDER`` is used
for page fetching too when that provider supports fetch (``deepseek`` or
``tavily``); fetch-specific variables override search-side values.

A provider's conventional key variable (``DEEPSEEK_API_KEY``, ...) is used
when no explicit key is set.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

from cliver_core.tool import CLIverTool
from cliver_core.tools.web_fetch import make_web_fetch_tool
from cliver_core.tools.web_search import make_web_search_tool
from cliver_core.web import (
    WEB_FETCH_PROVIDERS,
    WEB_SEARCH_PROVIDERS,
    WebProvider,
    create_web_provider,
    parse_web_timeout,
)

from cliver.config import CLIConfig, WebProviderConfig

__all__ = ["build_web_tools"]


def _resolve_provider(
    section: WebProviderConfig | None,
    capability: str,
    env: Mapping[str, str],
) -> WebProvider | None:
    prefix = "CLIVER_FETCH" if capability == "fetch" else "CLIVER_SEARCH"
    env_provider = env.get(f"{prefix}_PROVIDER", "").strip()
    env_key = env.get(f"{prefix}_API_KEY", "").strip()
    env_secret_id = env.get(f"{prefix}_SECRET_ID", "").strip()
    env_secret_key = env.get(f"{prefix}_SECRET_KEY", "").strip()
    env_session_token = env.get(f"{prefix}_SESSION_TOKEN", "").strip()
    env_base_url = env.get(f"{prefix}_BASE_URL", "").strip()
    env_timeout_raw = env.get(f"{prefix}_TIMEOUT", "").strip()

    if env_provider:
        # Environment selection replaces the config-file provider; reuse the
        # file's key/base_url/timeout only when it selects the same provider.
        same = section is not None and section.provider.lower() == env_provider.lower()
        api_key = env_key or (section.api_key if same and section is not None else None)
        secret_id = env_secret_id or (section.secret_id if same and section is not None else None)
        secret_key = env_secret_key or (section.secret_key if same and section is not None else None)
        session_token = env_session_token or (section.session_token if same and section is not None else None)
        base_url = env_base_url or (section.base_url if same and section is not None else "")
        timeout = (
            parse_web_timeout(env_timeout_raw, f"{prefix}_TIMEOUT")
            if env_timeout_raw
            else (section.timeout if same and section is not None else 30.0)
        )
        return create_web_provider(
            env_provider,
            api_key=api_key,
            secret_id=secret_id,
            secret_key=secret_key,
            session_token=session_token,
            base_url=base_url,
            timeout=timeout,
            env=env,
            capability=capability,
        )

    if capability == "fetch":
        # No explicit fetch provider: fall back to CLIVER_SEARCH_PROVIDER when
        # that provider supports fetch; fetch-specific vars still override the
        # search-side values.
        search_env_provider = env.get("CLIVER_SEARCH_PROVIDER", "").strip()
        if search_env_provider:
            normalized = search_env_provider.lower()
            if normalized in WEB_SEARCH_PROVIDERS and normalized not in WEB_FETCH_PROVIDERS:
                pass  # search-only provider cannot fetch; keep looking at config
            else:
                search_timeout_raw = env.get("CLIVER_SEARCH_TIMEOUT", "").strip()
                timeout_raw = env_timeout_raw or search_timeout_raw
                timeout_name = "CLIVER_FETCH_TIMEOUT" if env_timeout_raw else "CLIVER_SEARCH_TIMEOUT"
                timeout = parse_web_timeout(timeout_raw, timeout_name) if timeout_raw else 30.0
                return create_web_provider(
                    search_env_provider,
                    api_key=env_key or env.get("CLIVER_SEARCH_API_KEY", "").strip() or None,
                    secret_id=env_secret_id or env.get("CLIVER_SEARCH_SECRET_ID", "").strip() or None,
                    secret_key=env_secret_key or env.get("CLIVER_SEARCH_SECRET_KEY", "").strip() or None,
                    session_token=env_session_token or env.get("CLIVER_SEARCH_SESSION_TOKEN", "").strip() or None,
                    base_url=env_base_url or env.get("CLIVER_SEARCH_BASE_URL", "").strip(),
                    timeout=timeout,
                    env=env,
                    capability="fetch",
                )

    if section is None:
        return None

    api_key = env_key or section.api_key
    secret_id = env_secret_id or section.secret_id or None
    secret_key = env_secret_key or section.secret_key or None
    session_token = env_session_token or section.session_token or None
    base_url = env_base_url or section.base_url
    timeout = parse_web_timeout(env_timeout_raw, f"{prefix}_TIMEOUT") if env_timeout_raw else section.timeout
    return create_web_provider(
        section.provider,
        api_key=api_key,
        secret_id=secret_id,
        secret_key=secret_key,
        session_token=session_token,
        base_url=base_url,
        timeout=timeout,
        env=env,
        capability=capability,
    )


def _search_tool(config: CLIConfig, values: Mapping[str, str]) -> CLIverTool | None:
    entries: dict[str, WebProviderConfig] = {
        name: section for name, section in config.web_providers.items() if section.enabled
    }
    if config.web_search is not None and config.web_search.enabled:
        entries[config.web_search.provider] = config.web_search
    env_provider = values.get("CLIVER_SEARCH_PROVIDER", "").strip().lower()

    if env_provider:
        default = env_provider
    elif config.web_default_provider:
        default = config.web_default_provider
    elif config.web_search is not None and config.web_search.enabled:
        default = config.web_search.provider
    elif entries:
        default = next(iter(entries))
    else:
        return None

    providers: dict[str, WebProvider] = {}
    for name, section in entries.items():
        if name == default:
            # _resolve_provider applies CLIVER_SEARCH_API_KEY/BASE_URL/TIMEOUT
            # and the env-selected provider to the default entry.
            resolved = _resolve_provider(section, "search", values)
        else:
            resolved = create_web_provider(
                section.provider,
                api_key=section.api_key or None,
                secret_id=section.secret_id or None,
                secret_key=section.secret_key or None,
                session_token=section.session_token or None,
                base_url=section.base_url,
                timeout=section.timeout,
                env=values,
                capability="search",
            )
        if resolved is not None:
            providers[name] = resolved

    if default not in providers and env_provider:
        resolved = _resolve_provider(None, "search", values)
        if resolved is not None:
            providers[default] = resolved
    if default not in providers:
        return None
    fallback = [name for name in config.web_fallback_providers if name in providers]
    entry = entries.get(default)
    count = entry.count if entry is not None else None
    return make_web_search_tool(
        providers=providers,
        default_provider=default,
        fallback_providers=fallback,
        default_count=count or 10,
    )


def build_web_tools(config: CLIConfig, env: Mapping[str, str] | None = None) -> list[CLIverTool]:
    """Return configured ``WebSearch`` / ``WebFetch`` tools (empty when unset)."""
    values = os.environ if env is None else env
    tools: list[CLIverTool] = []
    search_tool = _search_tool(config, values)
    if search_tool is not None:
        tools.append(search_tool)
    fetch_provider = _resolve_provider(config.web_fetch, "fetch", values)
    if fetch_provider is not None:
        tools.append(make_web_fetch_tool(fetch_provider))
    return tools
