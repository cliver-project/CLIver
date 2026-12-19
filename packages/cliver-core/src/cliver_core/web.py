"""Web search and page-fetch providers backed by search APIs.

Built-in providers speak their vendor's JSON API instead of scraping a search
engine HTML page (which is frequently blocked by captchas or connection
resets):

- ``deepseek`` — DeepSeek Search & Fetch APIs (``/v1/tools/search`` and
  ``/v1/tools/fetch``), same bearer auth as the DeepSeek model API.
- ``tavily`` — Tavily Search, plus Tavily Extract for page fetching.
- ``brave`` — Brave Search API (web search only).
- ``serper`` — Serper.dev Google search API (web search only).
- ``bocha`` — Bocha (博查) web search API (web search only).

The module is configuration-free: the CLI (or any host app) passes an
explicit provider, while :func:`search_provider_from_env` and
:func:`fetch_provider_from_env` resolve the ``CLIVER_SEARCH_*`` /
``CLIVER_FETCH_*`` environment variables for direct tool use.
"""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from cliver_core.util import decode_output, get_app_user_agent

#: Conventional API-key environment variables per provider.
WEB_PROVIDER_API_KEY_ENV: dict[str, tuple[str, ...]] = {
    "deepseek": ("DEEPSEEK_API_KEY",),
    "tavily": ("TAVILY_API_KEY",),
    "brave": ("BRAVE_API_KEY",),
    "serper": ("SERPER_API_KEY",),
    "bocha": ("BOCHA_API_KEY",),
}

#: Providers that implement web search / page fetch.
WEB_SEARCH_PROVIDERS: tuple[str, ...] = ("deepseek", "tavily", "brave", "serper", "bocha")
WEB_FETCH_PROVIDERS: tuple[str, ...] = ("deepseek", "tavily")


class WebProviderError(RuntimeError):
    """A search/fetch provider request failed or returned an unusable response."""


@dataclass(frozen=True)
class WebSearchResult:
    """One normalized search result."""

    title: str
    url: str
    snippet: str = ""
    summary: str = ""
    content: str = ""
    site_name: str | None = None
    date: str | None = None
    score: float | None = None


@dataclass(frozen=True)
class WebFetchResult:
    """One fetched page, as Markdown/text."""

    url: str
    title: str
    content: str


def parse_web_timeout(value: Any, name: str = "timeout", default: float = 30.0) -> float:
    """Parse a positive timeout in seconds, raising a clear ``ValueError``."""
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive number (got {value!r})")
    try:
        timeout = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a positive number (got {value!r})") from None
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"{name} must be a positive number (got {value!r})")
    return timeout


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _optional_text(value: Any) -> str | None:
    text = _text(value)
    return text or None


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


class WebProvider(ABC):
    """Base class for search/fetch API providers."""

    name: str = ""
    default_base_url: str = ""
    max_count: int = 50
    supports_fetch: bool = False

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "",
        timeout: float = 30.0,
        user_agent: str | None = None,
    ) -> None:
        if not api_key or not str(api_key).strip():
            names = " or ".join(WEB_PROVIDER_API_KEY_ENV.get(self.name, ()))
            suffix = f" (set {names})" if names else ""
            raise ValueError(f"web provider '{self.name}' needs an API key{suffix}")
        self._api_key = str(api_key).strip()
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        self.timeout = parse_web_timeout(timeout, "timeout")
        self.user_agent = user_agent or get_app_user_agent()

    def __repr__(self) -> str:  # never expose the API key
        return f"{type(self).__name__}(base_url={self.base_url!r}, timeout={self.timeout!r})"

    def _endpoint(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    def _http_error_detail(self, exc: urllib.error.HTTPError) -> str:
        try:
            raw = exc.read()
        except Exception:
            raw = b""
        finally:
            try:
                exc.close()
            except Exception:
                pass
        text = decode_output(raw).strip()
        if text:
            try:
                payload = json.loads(text)
            except ValueError:
                payload = None
            if isinstance(payload, Mapping):
                error = payload.get("error")
                message = None
                if isinstance(error, Mapping):
                    message = error.get("message")
                elif isinstance(error, str):
                    message = error
                if message is None:
                    message = payload.get("message") or payload.get("msg")
                if isinstance(message, str) and message.strip():
                    return f"- {message.strip()[:400]}"
            return f"- {text[:400]}"
        reason = getattr(exc, "reason", "")
        return f"- {reason}" if reason else ""

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> Any:
        body = None
        request_headers = {"Accept": "application/json", "User-Agent": self.user_agent}
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            request_headers["Content-Type"] = "application/json"
        if headers:
            request_headers.update(headers)
        request = urllib.request.Request(url, data=body, headers=request_headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = self._http_error_detail(exc)
            message = f"{self.name}: HTTP {exc.code}"
            if detail:
                message += f" {detail}"
            raise WebProviderError(message) from None
        except urllib.error.URLError as exc:
            raise WebProviderError(f"{self.name}: could not reach {url}: {exc.reason}") from None
        except (TimeoutError, OSError) as exc:
            raise WebProviderError(f"{self.name}: request failed: {exc}") from None
        try:
            return json.loads(decode_output(raw))
        except ValueError as exc:
            raise WebProviderError(f"{self.name}: invalid JSON response: {exc}") from None

    @abstractmethod
    def search(
        self,
        query: str,
        *,
        count: int = 10,
        need_content: bool = False,
        ori_question: str | None = None,
        localization: str | None = None,
    ) -> list[WebSearchResult]:
        """Return ranked web results for *query*."""

    def fetch(self, url: str) -> WebFetchResult:
        raise WebProviderError(
            f"{self.name}: page fetching is not supported; use a fetch provider ({', '.join(WEB_FETCH_PROVIDERS)})"
        )


class DeepSeekWebProvider(WebProvider):
    """DeepSeek Search & Fetch APIs (``/v1/tools/search``, ``/v1/tools/fetch``)."""

    name = "deepseek"
    default_base_url = "https://api.deepseek.com"
    max_count = 50
    supports_fetch = True

    def _api_endpoint(self, path: str) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        return f"{base}{path}"

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    def search(
        self,
        query: str,
        *,
        count: int = 10,
        need_content: bool = False,
        ori_question: str | None = None,
        localization: str | None = None,
    ) -> list[WebSearchResult]:
        payload: dict[str, Any] = {
            "query": query,
            "count": max(1, min(int(count), self.max_count)),
            "need_content": bool(need_content),
        }
        if ori_question:
            payload["ori_question"] = ori_question
        if localization:
            payload["localization"] = localization
        data = self._request_json(
            "POST",
            self._api_endpoint("/v1/tools/search"),
            headers=self._auth_headers(),
            payload=payload,
        )
        if not isinstance(data, Mapping) or not isinstance(data.get("results"), list):
            raise WebProviderError("deepseek: unexpected search response shape")
        results: list[WebSearchResult] = []
        for item in data["results"]:
            if not isinstance(item, Mapping):
                continue
            results.append(
                WebSearchResult(
                    title=_text(item.get("title")),
                    url=_text(item.get("url")),
                    snippet=_text(item.get("snippet")),
                    summary=_text(item.get("summary")),
                    content=_text(item.get("content")),
                    site_name=_optional_text(item.get("site_name")),
                    date=_optional_text(item.get("date")),
                    score=_number(item.get("rerank_score")),
                )
            )
        return results

    def fetch(self, url: str) -> WebFetchResult:
        data = self._request_json(
            "POST",
            self._api_endpoint("/v1/tools/fetch"),
            headers=self._auth_headers(),
            payload={"url": url},
        )
        if not isinstance(data, Mapping):
            raise WebProviderError("deepseek: unexpected fetch response shape")
        content = _text(data.get("content"))
        if not content:
            raise WebProviderError("deepseek: fetch returned no content")
        return WebFetchResult(url=url, title=_text(data.get("title")), content=content)


class TavilyWebProvider(WebProvider):
    """Tavily Search and Extract APIs."""

    name = "tavily"
    default_base_url = "https://api.tavily.com"
    max_count = 20
    supports_fetch = True

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    def search(
        self,
        query: str,
        *,
        count: int = 10,
        need_content: bool = False,
        ori_question: str | None = None,
        localization: str | None = None,
    ) -> list[WebSearchResult]:
        payload: dict[str, Any] = {
            "query": query,
            "max_results": max(1, min(int(count), self.max_count)),
            "include_answer": False,
            "include_raw_content": bool(need_content),
            "search_depth": "basic",
        }
        data = self._request_json(
            "POST",
            self._endpoint("/search"),
            headers=self._auth_headers(),
            payload=payload,
        )
        if not isinstance(data, Mapping) or not isinstance(data.get("results"), list):
            raise WebProviderError("tavily: unexpected search response shape")
        results: list[WebSearchResult] = []
        for item in data["results"]:
            if not isinstance(item, Mapping):
                continue
            content = _text(item.get("content"))
            raw_content = _text(item.get("raw_content"))
            results.append(
                WebSearchResult(
                    title=_text(item.get("title")),
                    url=_text(item.get("url")),
                    snippet=content,
                    summary=content,
                    content=raw_content,
                    site_name=_optional_text(item.get("site_name")),
                    date=_optional_text(item.get("published_date")),
                    score=_number(item.get("score")),
                )
            )
        return results

    def fetch(self, url: str) -> WebFetchResult:
        data = self._request_json(
            "POST",
            self._endpoint("/extract"),
            headers=self._auth_headers(),
            payload={"urls": [url], "format": "markdown"},
        )
        if not isinstance(data, Mapping):
            raise WebProviderError("tavily: unexpected extract response shape")
        results = data.get("results")
        if isinstance(results, list):
            for item in results:
                if not isinstance(item, Mapping):
                    continue
                content = _text(item.get("raw_content")) or _text(item.get("content"))
                if content:
                    return WebFetchResult(url=url, title=_text(item.get("title")), content=content)
        failed = data.get("failed_results")
        if isinstance(failed, list) and failed:
            first = failed[0]
            detail = first.get("error") if isinstance(first, Mapping) else first
            raise WebProviderError(f"tavily: extract failed: {_text(detail) or 'no content'}")
        raise WebProviderError("tavily: extract returned no content")


class BraveWebProvider(WebProvider):
    """Brave Search API (web search only)."""

    name = "brave"
    default_base_url = "https://api.search.brave.com"
    max_count = 20
    supports_fetch = False

    def search(
        self,
        query: str,
        *,
        count: int = 10,
        need_content: bool = False,
        ori_question: str | None = None,
        localization: str | None = None,
    ) -> list[WebSearchResult]:
        count = max(1, min(int(count), self.max_count))
        query_string = urllib.parse.urlencode({"q": query, "count": count})
        data = self._request_json(
            "GET",
            f"{self._endpoint('/res/v1/web/search')}?{query_string}",
            headers={"X-Subscription-Token": self._api_key},
        )
        if not isinstance(data, Mapping):
            raise WebProviderError("brave: unexpected search response shape")
        web = data.get("web")
        items = web.get("results") if isinstance(web, Mapping) else None
        if not isinstance(items, list):
            return []
        results: list[WebSearchResult] = []
        for item in items:
            if not isinstance(item, Mapping):
                continue
            url = _text(item.get("url"))
            description = _text(item.get("description"))
            results.append(
                WebSearchResult(
                    title=_text(item.get("title")),
                    url=url,
                    snippet=description,
                    summary=description,
                    site_name=urllib.parse.urlsplit(url).netloc or None,
                    date=_optional_text(item.get("age") or item.get("page_age")),
                )
            )
        return results


class SerperWebProvider(WebProvider):
    """Serper.dev Google search API (web search only)."""

    name = "serper"
    default_base_url = "https://google.serper.dev"
    max_count = 100
    supports_fetch = False

    def search(
        self,
        query: str,
        *,
        count: int = 10,
        need_content: bool = False,
        ori_question: str | None = None,
        localization: str | None = None,
    ) -> list[WebSearchResult]:
        payload: dict[str, Any] = {
            "q": query,
            "num": max(1, min(int(count), self.max_count)),
        }
        if localization:
            payload["gl"] = localization
        data = self._request_json(
            "POST",
            self._endpoint("/search"),
            headers={"X-API-KEY": self._api_key},
            payload=payload,
        )
        if not isinstance(data, Mapping):
            raise WebProviderError("serper: unexpected search response shape")
        items = data.get("organic")
        if not isinstance(items, list):
            return []
        results: list[WebSearchResult] = []
        for item in items:
            if not isinstance(item, Mapping):
                continue
            url = _text(item.get("link") or item.get("url"))
            snippet = _text(item.get("snippet"))
            results.append(
                WebSearchResult(
                    title=_text(item.get("title")),
                    url=url,
                    snippet=snippet,
                    summary=snippet,
                    site_name=urllib.parse.urlsplit(url).netloc or None,
                    date=_optional_text(item.get("date")),
                )
            )
        return results


class BochaWebProvider(WebProvider):
    """Bocha (博查) web search API (web search only)."""

    name = "bocha"
    default_base_url = "https://api.bochaai.com"
    max_count = 50
    supports_fetch = False

    def search(
        self,
        query: str,
        *,
        count: int = 10,
        need_content: bool = False,
        ori_question: str | None = None,
        localization: str | None = None,
    ) -> list[WebSearchResult]:
        payload: dict[str, Any] = {
            "query": query,
            "summary": True,
            "count": max(1, min(int(count), self.max_count)),
        }
        data = self._request_json(
            "POST",
            self._endpoint("/v1/web-search"),
            headers={"Authorization": f"Bearer {self._api_key}"},
            payload=payload,
        )
        if not isinstance(data, Mapping):
            raise WebProviderError("bocha: unexpected search response shape")
        code = data.get("code")
        if code is not None and code not in (200, "200"):
            message = _text(data.get("msg") or data.get("message")) or "request failed"
            raise WebProviderError(f"bocha: {message}")
        body = data.get("data")
        pages = body.get("webPages") if isinstance(body, Mapping) else None
        items = pages.get("value") if isinstance(pages, Mapping) else None
        if not isinstance(items, list):
            return []
        results: list[WebSearchResult] = []
        for item in items:
            if not isinstance(item, Mapping):
                continue
            snippet = _text(item.get("snippet"))
            summary = _text(item.get("summary")) or snippet
            results.append(
                WebSearchResult(
                    title=_text(item.get("name") or item.get("title")),
                    url=_text(item.get("url")),
                    snippet=snippet,
                    summary=summary,
                    site_name=_optional_text(item.get("siteName") or item.get("site_name")),
                    date=_optional_text(item.get("datePublished") or item.get("date")),
                )
            )
        return results


_PROVIDERS: dict[str, type[WebProvider]] = {
    "deepseek": DeepSeekWebProvider,
    "tavily": TavilyWebProvider,
    "brave": BraveWebProvider,
    "serper": SerperWebProvider,
    "bocha": BochaWebProvider,
}


def validate_web_provider(provider: str, *, capability: str = "search") -> str:
    """Normalize and validate a provider name for *capability* (search/fetch)."""
    name = (provider or "").strip().lower()
    supported = WEB_FETCH_PROVIDERS if capability == "fetch" else WEB_SEARCH_PROVIDERS
    if name not in _PROVIDERS:
        raise ValueError(f"unknown web provider {provider!r}; supported: {list(supported)}")
    if name not in supported:
        raise ValueError(f"web provider '{name}' does not support {capability}; supported: {list(supported)}")
    return name


def create_web_provider(
    provider: str,
    *,
    api_key: str | None = None,
    base_url: str = "",
    timeout: Any = 30.0,
    user_agent: str | None = None,
    env: Mapping[str, str] | None = None,
    capability: str = "search",
) -> WebProvider:
    """Build a provider by name, resolving its API key from *env* when omitted."""
    name = validate_web_provider(provider, capability=capability)
    values = os.environ if env is None else env
    resolved_key = (api_key or "").strip()
    if not resolved_key:
        for variable in WEB_PROVIDER_API_KEY_ENV.get(name, ()):
            candidate = values.get(variable, "")
            if candidate:
                resolved_key = candidate
                break
    if not resolved_key:
        names = " or ".join(WEB_PROVIDER_API_KEY_ENV.get(name, ())) or "an API key"
        raise ValueError(f"web provider '{name}' needs an API key: set {names}")
    return _PROVIDERS[name](
        resolved_key,
        base_url=base_url,
        timeout=parse_web_timeout(timeout, "timeout"),
        user_agent=user_agent,
    )


def _env_prefix(capability: str) -> str:
    return "CLIVER_FETCH" if capability == "fetch" else "CLIVER_SEARCH"


def _provider_from_env(capability: str, env: Mapping[str, str] | None) -> WebProvider | None:
    values = os.environ if env is None else env
    prefix = _env_prefix(capability)
    provider = values.get(f"{prefix}_PROVIDER", "").strip()
    timeout_name = f"{prefix}_TIMEOUT"
    api_key: str | None
    base_url: str
    timeout_raw: str

    if not provider and capability == "fetch":
        # Fetch falls back to the search provider when no fetch provider is set,
        # as long as that provider supports page fetching (deepseek, tavily).
        search_provider = values.get("CLIVER_SEARCH_PROVIDER", "").strip()
        if not search_provider:
            return None
        normalized = search_provider.lower()
        if normalized in WEB_SEARCH_PROVIDERS and normalized not in WEB_FETCH_PROVIDERS:
            return None
        provider = search_provider
        api_key = (
            values.get("CLIVER_FETCH_API_KEY", "").strip() or values.get("CLIVER_SEARCH_API_KEY", "").strip() or None
        )
        base_url = values.get("CLIVER_FETCH_BASE_URL", "").strip() or values.get("CLIVER_SEARCH_BASE_URL", "").strip()
        fetch_timeout = values.get("CLIVER_FETCH_TIMEOUT", "").strip()
        if fetch_timeout:
            timeout_raw, timeout_name = fetch_timeout, "CLIVER_FETCH_TIMEOUT"
        else:
            timeout_raw = values.get("CLIVER_SEARCH_TIMEOUT", "").strip()
            timeout_name = "CLIVER_SEARCH_TIMEOUT"
    else:
        if not provider:
            return None
        api_key = values.get(f"{prefix}_API_KEY", "").strip() or None
        base_url = values.get(f"{prefix}_BASE_URL", "").strip()
        timeout_raw = values.get(f"{prefix}_TIMEOUT", "").strip()

    timeout = parse_web_timeout(timeout_raw, timeout_name) if timeout_raw else 30.0
    return create_web_provider(
        provider,
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        env=values,
        capability=capability,
    )


def search_provider_from_env(env: Mapping[str, str] | None = None) -> WebProvider | None:
    """Resolve ``CLIVER_SEARCH_PROVIDER`` + key/base-url/timeout, or ``None``."""
    return _provider_from_env("search", env)


def fetch_provider_from_env(env: Mapping[str, str] | None = None) -> WebProvider | None:
    """Resolve ``CLIVER_FETCH_PROVIDER``, falling back to ``CLIVER_SEARCH_PROVIDER``."""
    return _provider_from_env("fetch", env)


__all__ = [
    "BochaWebProvider",
    "BraveWebProvider",
    "DeepSeekWebProvider",
    "SerperWebProvider",
    "TavilyWebProvider",
    "WEB_FETCH_PROVIDERS",
    "WEB_PROVIDER_API_KEY_ENV",
    "WEB_SEARCH_PROVIDERS",
    "WebFetchResult",
    "WebProvider",
    "WebProviderError",
    "WebSearchResult",
    "create_web_provider",
    "fetch_provider_from_env",
    "parse_web_timeout",
    "search_provider_from_env",
    "validate_web_provider",
]
