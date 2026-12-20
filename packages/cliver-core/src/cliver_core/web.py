"""Web search and page-fetch providers backed by search APIs.

Built-in providers speak their vendor's JSON API instead of scraping a search
engine HTML page (which is frequently blocked by captchas or connection
resets):

- ``deepseek`` — DeepSeek Search & Fetch APIs (``/v1/tools/search`` and
  ``/v1/tools/fetch``), same bearer auth as the DeepSeek model API.
- ``tavily`` — Tavily Search, plus Tavily Extract for page fetching.
- ``brave`` — Brave Search API (web search only).
- ``serper`` — Serper.dev Google search API (web search only).
- ``bocha`` — Bocha (博查) Web Search API (web search only).
- ``tencent`` — Tencent Yuanbao Search / WSA SearchPro via a service API key
  (web search only).

The module is configuration-free: the CLI (or any host app) passes explicit
providers, while :func:`search_provider_from_env` and
:func:`fetch_provider_from_env` resolve the ``CLIVER_SEARCH_*`` /
``CLIVER_FETCH_*`` environment variables for direct tool use.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from cliver_core.util import decode_output, get_app_user_agent

logger = logging.getLogger(__name__)

#: Conventional API-key environment variables per provider.
WEB_PROVIDER_API_KEY_ENV: dict[str, tuple[str, ...]] = {
    "deepseek": ("DEEPSEEK_API_KEY",),
    "tavily": ("TAVILY_API_KEY",),
    "brave": ("BRAVE_API_KEY",),
    "serper": ("SERPER_API_KEY",),
    "bocha": ("BOCHA_API_KEY",),
    "tencent": ("TENCENT_SEARCH_API_KEY", "TENCENTCLOUD_WSA_APIKEY"),
}

#: Providers that implement web search / page fetch.
#: Conventional Tencent Cloud SecretId / SecretKey environment variables.
WEB_PROVIDER_SECRET_ID_ENV: dict[str, tuple[str, ...]] = {
    "tencent": ("TENCENTCLOUD_SECRET_ID", "TENCENT_SECRET_ID"),
}
WEB_PROVIDER_SECRET_KEY_ENV: dict[str, tuple[str, ...]] = {
    "tencent": ("TENCENTCLOUD_SECRET_KEY", "TENCENT_SECRET_KEY"),
}
WEB_PROVIDER_SESSION_TOKEN_ENV: dict[str, tuple[str, ...]] = {
    "tencent": ("TENCENTCLOUD_SESSION_TOKEN", "TENCENTCLOUD_TOKEN"),
}

WEB_SEARCH_PROVIDERS: tuple[str, ...] = ("deepseek", "tavily", "brave", "serper", "bocha", "tencent")
WEB_FETCH_PROVIDERS: tuple[str, ...] = ("deepseek", "tavily")


class WebProviderError(RuntimeError):
    """A search/fetch provider request failed or returned an unusable response."""

    def __init__(self, message: str, *, retryable: bool = False, status_code: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


@dataclass(frozen=True)
class WebSearchResult:
    """One normalized search result.

    ``snippet``/``summary``/``content`` carry the provider's short summary,
    model-facing summary, and page body when available.  ``date`` and
    ``site_name`` are the legacy spellings of ``published_at`` and ``source``;
    both are populated for compatibility.  Provider-specific fields that do
    not have a normalized home are kept in ``metadata``.
    """

    title: str
    url: str
    snippet: str = ""
    summary: str = ""
    content: str = ""
    site_name: str | None = None
    date: str | None = None
    score: float | None = None
    published_at: str | None = None
    source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


#: Normalized alias for new code.
SearchResult = WebSearchResult


@dataclass(frozen=True)
class SearchOptions:
    """Provider-neutral search request options.

    ``freshness`` uses a small canonical vocabulary: ``day``, ``week``,
    ``month``, ``year``, an ISO date ``YYYY-MM-DD``, or an inclusive range
    ``YYYY-MM-DD..YYYY-MM-DD``.  Providers translate it to their native wire
    value and reject the option when they cannot.  ``provider_options`` is the
    controlled extension point for provider-specific knobs; each provider
    validates the keys it accepts.
    """

    count: int = 10
    need_content: bool = False
    freshness: str | None = None
    include_domains: tuple[str, ...] = ()
    exclude_domains: tuple[str, ...] = ()
    language: str | None = None
    region: str | None = None
    safe_search: bool | None = None
    ori_question: str | None = None
    localization: str | None = None
    provider_options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("include_domains", "exclude_domains"):
            value = getattr(self, name) or ()
            if isinstance(value, str):
                value = (value,)
            object.__setattr__(
                self,
                name,
                tuple(item.strip() for item in (str(entry).strip() for entry in value) if item),
            )


@dataclass(frozen=True)
class SearchResponse:
    """A normalized search response: provider, results, and response metadata."""

    query: str
    provider: str
    results: list[WebSearchResult]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WebFetchResult:
    """One fetched page, as Markdown/text."""

    url: str
    title: str
    content: str


#: Normalized alias for new code.
FetchResponse = WebFetchResult


_RELATIVE_FRESHNESS = {"day": 1, "week": 7, "month": 30, "year": 365}
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATE_RANGE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.\.(\d{4}-\d{2}-\d{2})$")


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


def _validate_date(value: str, provider: str) -> str:
    try:
        date.fromisoformat(value)
    except ValueError:
        raise WebProviderError(f"{provider}: freshness date {value!r} is not a valid YYYY-MM-DD date") from None
    return value


def _parse_freshness(value: str, provider: str) -> tuple[str, ...]:
    """Parse the canonical freshness syntax into a portable tuple."""
    text = _text(value)
    if text in _RELATIVE_FRESHNESS:
        return ("relative", text)
    match = _DATE_RANGE_RE.match(text)
    if match:
        start = _validate_date(match.group(1), provider)
        end = _validate_date(match.group(2), provider)
        if start > end:
            raise WebProviderError(f"{provider}: freshness range start {start} is after end {end}")
        return ("range", start, end)
    if _DATE_RE.match(text):
        return ("date", _validate_date(text, provider))
    raise WebProviderError(
        f"{provider}: unsupported freshness {value!r}; use day, week, month, year, "
        "YYYY-MM-DD, or YYYY-MM-DD..YYYY-MM-DD"
    )


def _clamp_count(value: Any, max_count: int, provider: str) -> int:
    if isinstance(value, bool):
        raise WebProviderError(f"{provider}: count must be an integer between 1 and {max_count} (got {value!r})")
    try:
        count = int(value)
    except (TypeError, ValueError):
        raise WebProviderError(
            f"{provider}: count must be an integer between 1 and {max_count} (got {value!r})"
        ) from None
    if count < 1:
        raise WebProviderError(f"{provider}: count must be between 1 and {max_count} (got {value!r})")
    return min(count, max_count)


def _active_option_names(options: SearchOptions) -> list[str]:
    active: list[str] = []
    if options.freshness:
        active.append("freshness")
    if options.include_domains:
        active.append("include_domains")
    if options.exclude_domains:
        active.append("exclude_domains")
    if options.language:
        active.append("language")
    if options.region:
        active.append("region")
    if options.safe_search is not None:
        active.append("safe_search")
    if options.ori_question:
        active.append("ori_question")
    if options.localization:
        active.append("localization")
    if options.provider_options:
        active.append("provider_options")
    return active


def _hmac_sha256(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


def _tc3_headers(
    *,
    secret_id: str,
    secret_key: str,
    host: str,
    payload: bytes,
    action: str = "SearchPro",
    version: str = "2025-05-08",
    service: str = "wsa",
    timestamp: int | None = None,
    session_token: str | None = None,
) -> dict[str, str]:
    """Build Tencent Cloud TC3-HMAC-SHA256 request headers for a JSON POST."""
    now = int(time.time()) if timestamp is None else int(timestamp)
    date = time.strftime("%Y-%m-%d", time.gmtime(now))
    content_type = "application/json; charset=utf-8"
    canonical_headers = f"content-type:{content_type}\nhost:{host}\n"
    signed_headers = "content-type;host"
    payload_hash = hashlib.sha256(payload).hexdigest()
    canonical_request = f"POST\n/\n\n{canonical_headers}\n{signed_headers}\n{payload_hash}"
    credential_scope = f"{date}/{service}/tc3_request"
    string_to_sign = (
        f"TC3-HMAC-SHA256\n{now}\n{credential_scope}\n{hashlib.sha256(canonical_request.encode('utf-8')).hexdigest()}"
    )
    secret_date = _hmac_sha256(("TC3" + secret_key).encode("utf-8"), date)
    secret_service = _hmac_sha256(secret_date, service)
    secret_signing = _hmac_sha256(secret_service, "tc3_request")
    signature = hmac.new(secret_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    headers = {
        "Authorization": (
            f"TC3-HMAC-SHA256 Credential={secret_id}/{credential_scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        ),
        "Content-Type": content_type,
        "Host": host,
        "X-TC-Action": action,
        "X-TC-Version": version,
        "X-TC-Timestamp": str(now),
    }
    if session_token:
        headers["X-TC-Token"] = session_token
    return headers


class WebProvider:
    """Base class for search/fetch API providers.

    Providers are synchronous and use the standard library HTTP client, matching
    the sync ``WebSearch``/``WebFetch`` tools.  ``search_response`` is the
    normalized entry point; the older ``search(...) -> list[WebSearchResult]``
    remains as a compatibility wrapper and as the implementation hook for
    third-party providers that predate ``SearchOptions``.
    """

    name: str = ""
    default_base_url: str = ""
    max_count: int = 50
    supports_fetch: bool = False
    #: Normalized options this provider understands.  ``count`` is always
    #: supported; the rest are checked before a request is sent.
    supported_options: frozenset[str] = frozenset({"count", "need_content", "ori_question", "localization"})

    def __init__(
        self,
        api_key: str = "",
        *,
        base_url: str = "",
        timeout: float = 30.0,
        user_agent: str | None = None,
        max_retries: int = 2,
        backoff: float = 0.5,
    ) -> None:
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError(f"max_retries must be a non-negative integer (got {max_retries!r})")
        if isinstance(backoff, bool) or not isinstance(backoff, (int, float)) or backoff < 0:
            raise ValueError(f"backoff must be a non-negative number (got {backoff!r})")
        self._api_key = str(api_key or "").strip()
        if not self._has_credentials():
            raise ValueError(self._missing_credentials_message())
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        self.timeout = parse_web_timeout(timeout, "timeout")
        self.user_agent = user_agent or get_app_user_agent()
        self.max_retries = max_retries
        self.backoff = float(backoff)

    def _has_credentials(self) -> bool:
        return bool(self._api_key)

    def _missing_credentials_message(self) -> str:
        names = " or ".join(WEB_PROVIDER_API_KEY_ENV.get(self.name, ()))
        suffix = f" (set {names})" if names else ""
        return f"web provider '{self.name}' needs an API key{suffix}"

    def __repr__(self) -> str:  # never expose the API key
        return f"{type(self).__name__}(base_url={self.base_url!r}, timeout={self.timeout!r})"

    def _endpoint(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    def _check_options(self, options: SearchOptions) -> None:
        unsupported = [name for name in _active_option_names(options) if name not in self.supported_options]
        if unsupported:
            raise WebProviderError(
                f"{self.name}: unsupported search option(s): {', '.join(unsupported)}",
                retryable=False,
            )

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
                    message = error.get("message") or error.get("Message")
                elif isinstance(error, str):
                    message = error
                if message is None:
                    response = payload.get("Response")
                    nested = response.get("Error") if isinstance(response, Mapping) else None
                    if isinstance(nested, Mapping):
                        message = nested.get("Message")
                    elif isinstance(nested, str):
                        message = nested
                if message is None:
                    message = payload.get("message") or payload.get("msg") or payload.get("Message")
                if isinstance(message, str) and message.strip():
                    return f"- {message.strip()[:400]}"
            return f"- {text[:400]}"
        reason = getattr(exc, "reason", "")
        return f"- {reason}" if reason else ""

    @staticmethod
    def _retryable_status(status: int) -> bool:
        return status in (408, 409, 425, 429) or 500 <= status < 600

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        payload: Mapping[str, Any] | None = None,
        raw_body: bytes | None = None,
    ) -> Any:
        body = raw_body
        request_headers = {"Accept": "application/json", "User-Agent": self.user_agent}
        if body is None and payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if body is not None:
            request_headers["Content-Type"] = "application/json"
        if headers:
            request_headers.update(headers)

        attempts = self.max_retries + 1
        raw = b""
        for attempt in range(attempts):
            request = urllib.request.Request(url, data=body, headers=request_headers, method=method)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = response.read()
                break
            except urllib.error.HTTPError as exc:
                status = exc.code
                detail = self._http_error_detail(exc)
                if self._api_key:
                    detail = detail.replace(self._api_key, "[redacted]")
                message = f"{self.name}: HTTP {status}"
                if detail:
                    message += f" {detail}"
                retryable = self._retryable_status(status)
                error = WebProviderError(message, retryable=retryable, status_code=status)
                if not retryable or attempt + 1 >= attempts:
                    raise error from None
                logger.warning(
                    "%s request failed (HTTP %s); retrying in %.2fs (%d/%d)",
                    self.name,
                    status,
                    min(self.backoff * (2**attempt), 8.0),
                    attempt + 1,
                    self.max_retries,
                )
            except urllib.error.URLError as exc:
                error = WebProviderError(f"{self.name}: could not reach {url}: {exc.reason}", retryable=True)
                if attempt + 1 >= attempts:
                    raise error from None
                logger.warning(
                    "%s request failed (%s); retrying in %.2fs (%d/%d)",
                    self.name,
                    exc.reason,
                    min(self.backoff * (2**attempt), 8.0),
                    attempt + 1,
                    self.max_retries,
                )
            except (TimeoutError, OSError) as exc:
                error = WebProviderError(f"{self.name}: request failed: {exc}", retryable=True)
                if attempt + 1 >= attempts:
                    raise error from None
                logger.warning(
                    "%s request failed (%s); retrying in %.2fs (%d/%d)",
                    self.name,
                    exc,
                    min(self.backoff * (2**attempt), 8.0),
                    attempt + 1,
                    self.max_retries,
                )
            delay = min(self.backoff * (2**attempt), 8.0)
            if delay > 0:
                time.sleep(delay)
        try:
            return json.loads(decode_output(raw))
        except ValueError as exc:
            raise WebProviderError(f"{self.name}: invalid JSON response: {exc}") from None

    def search(
        self,
        query: str,
        *,
        count: int = 10,
        need_content: bool = False,
        ori_question: str | None = None,
        localization: str | None = None,
        options: SearchOptions | None = None,
    ) -> list[WebSearchResult]:
        """Return ranked web results for *query* (compatibility wrapper)."""
        opts = (
            options
            if options is not None
            else SearchOptions(
                count=count,
                need_content=need_content,
                ori_question=ori_question,
                localization=localization,
            )
        )
        return self.search_response(query, opts).results

    def search_response(self, query: str, options: SearchOptions | None = None) -> SearchResponse:
        """Return a normalized response.

        Third-party providers that implemented only the old ``search(...)``
        keep working through this adapter; new providers override this method.
        """
        opts = options or SearchOptions()
        if type(self).search is WebProvider.search:
            raise NotImplementedError(f"{type(self).__name__} must implement search_response() or search()")
        self._check_options(opts)
        results = self.search(
            query,
            count=max(1, min(int(opts.count), self.max_count)),
            need_content=opts.need_content,
            ori_question=opts.ori_question,
            localization=opts.localization,
        )
        return SearchResponse(query=query, provider=self.name, results=results)

    def fetch(self, url: str) -> WebFetchResult:
        raise WebProviderError(
            f"{self.name}: page fetching is not supported; use a fetch provider ({', '.join(WEB_FETCH_PROVIDERS)})"
        )


#: Normalized alias for new code.
SearchProvider = WebProvider


class DeepSeekWebProvider(WebProvider):
    """DeepSeek Search & Fetch APIs (``/v1/tools/search``, ``/v1/tools/fetch``)."""

    name = "deepseek"
    default_base_url = "https://api.deepseek.com"
    max_count = 50
    supports_fetch = True
    supported_options = frozenset(
        {
            "count",
            "need_content",
            "freshness",
            "include_domains",
            "exclude_domains",
            "language",
            "ori_question",
            "localization",
        }
    )

    def _api_endpoint(self, path: str) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        return f"{base}{path}"

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    def _query_with_options(self, query: str, options: SearchOptions) -> str:
        """Translate normalized filters into DeepSeek's documented query syntax."""
        parts = [query]
        if options.include_domains:
            parts.append(" OR ".join(f"site:{domain}" for domain in options.include_domains))
        for domain in options.exclude_domains:
            parts.append(f"-site:{domain}")
        if options.language:
            parts.append(f"lang:{options.language}")
        if options.freshness:
            parsed = _parse_freshness(options.freshness, self.name)
            if parsed[0] == "relative":
                cutoff = date.today() - timedelta(days=_RELATIVE_FRESHNESS[parsed[1]])
                parts.append(f"after:{cutoff.isoformat()}")
            elif parsed[0] == "date":
                parts.append(f"after:{parsed[1]}")
            else:
                parts.extend((f"after:{parsed[1]}", f"before:{parsed[2]}"))
        return " ".join(parts)

    def search_response(self, query: str, options: SearchOptions | None = None) -> SearchResponse:
        opts = options or SearchOptions()
        self._check_options(opts)
        count = _clamp_count(opts.count, self.max_count, self.name)
        payload: dict[str, Any] = {
            "query": self._query_with_options(query, opts),
            "count": count,
            "need_content": bool(opts.need_content),
        }
        if opts.ori_question:
            payload["ori_question"] = opts.ori_question
        if opts.localization:
            payload["localization"] = opts.localization
        data = self._request_json(
            "POST",
            self._api_endpoint("/v1/tools/search"),
            headers=self._auth_headers(),
            payload=payload,
        )
        if not isinstance(data, Mapping) or not isinstance(data.get("results"), list):
            raise WebProviderError("deepseek: unexpected search response shape")
        results: list[WebSearchResult] = []
        normalized_keys = {"title", "url", "snippet", "summary", "content", "site_name", "date", "rerank_score"}
        for item in data["results"]:
            if not isinstance(item, Mapping):
                continue
            published = _optional_text(item.get("date"))
            site_name = _optional_text(item.get("site_name"))
            metadata = {key: value for key, value in item.items() if key not in normalized_keys}
            metadata["raw"] = dict(item)
            results.append(
                WebSearchResult(
                    title=_text(item.get("title")),
                    url=_text(item.get("url")),
                    snippet=_text(item.get("snippet")),
                    summary=_text(item.get("summary")),
                    content=_text(item.get("content")),
                    site_name=site_name,
                    date=published,
                    score=_number(item.get("rerank_score")),
                    published_at=published,
                    source=site_name,
                    metadata=metadata,
                )
            )
        return SearchResponse(
            query=query,
            provider=self.name,
            results=results[:count],
            metadata={key: value for key, value in data.items() if key != "results"},
        )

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
    supported_options = frozenset({"count", "need_content", "include_domains", "exclude_domains"})

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    def search_response(self, query: str, options: SearchOptions | None = None) -> SearchResponse:
        opts = options or SearchOptions()
        self._check_options(opts)
        count = _clamp_count(opts.count, self.max_count, self.name)
        payload: dict[str, Any] = {
            "query": query,
            "max_results": count,
            "include_answer": False,
            "include_raw_content": bool(opts.need_content),
            "search_depth": "basic",
        }
        if opts.include_domains:
            payload["include_domains"] = list(opts.include_domains)
        if opts.exclude_domains:
            payload["exclude_domains"] = list(opts.exclude_domains)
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
            published = _optional_text(item.get("published_date"))
            site_name = _optional_text(item.get("site_name"))
            results.append(
                WebSearchResult(
                    title=_text(item.get("title")),
                    url=_text(item.get("url")),
                    snippet=content,
                    summary=content,
                    content=_text(item.get("raw_content")),
                    site_name=site_name,
                    date=published,
                    score=_number(item.get("score")),
                    published_at=published,
                    source=site_name,
                    metadata={"raw": dict(item)},
                )
            )
        return SearchResponse(
            query=query,
            provider=self.name,
            results=results,
            metadata={key: value for key, value in data.items() if key != "results"},
        )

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
    supported_options = frozenset({"count"})

    def search_response(self, query: str, options: SearchOptions | None = None) -> SearchResponse:
        opts = options or SearchOptions()
        self._check_options(opts)
        count = _clamp_count(opts.count, self.max_count, self.name)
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
            return SearchResponse(query=query, provider=self.name, results=[])
        results: list[WebSearchResult] = []
        for item in items:
            if not isinstance(item, Mapping):
                continue
            url = _text(item.get("url"))
            description = _text(item.get("description"))
            published = _optional_text(item.get("age") or item.get("page_age"))
            site_name = urllib.parse.urlsplit(url).netloc or None
            results.append(
                WebSearchResult(
                    title=_text(item.get("title")),
                    url=url,
                    snippet=description,
                    summary=description,
                    site_name=site_name,
                    date=published,
                    published_at=published,
                    source=site_name,
                    metadata={"raw": dict(item)},
                )
            )
        return SearchResponse(query=query, provider=self.name, results=results[:count])


class SerperWebProvider(WebProvider):
    """Serper.dev Google search API (web search only)."""

    name = "serper"
    default_base_url = "https://google.serper.dev"
    max_count = 100
    supports_fetch = False
    supported_options = frozenset({"count", "localization"})

    def search_response(self, query: str, options: SearchOptions | None = None) -> SearchResponse:
        opts = options or SearchOptions()
        self._check_options(opts)
        count = _clamp_count(opts.count, self.max_count, self.name)
        payload: dict[str, Any] = {"q": query, "num": count}
        if opts.localization:
            payload["gl"] = opts.localization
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
            return SearchResponse(query=query, provider=self.name, results=[])
        results: list[WebSearchResult] = []
        for item in items:
            if not isinstance(item, Mapping):
                continue
            url = _text(item.get("link") or item.get("url"))
            snippet = _text(item.get("snippet"))
            published = _optional_text(item.get("date"))
            site_name = urllib.parse.urlsplit(url).netloc or None
            results.append(
                WebSearchResult(
                    title=_text(item.get("title")),
                    url=url,
                    snippet=snippet,
                    summary=snippet,
                    site_name=site_name,
                    date=published,
                    published_at=published,
                    source=site_name,
                    metadata={"raw": dict(item)},
                )
            )
        return SearchResponse(
            query=query,
            provider=self.name,
            results=results[:count],
            metadata={key: value for key, value in data.items() if key != "organic"},
        )


class BochaWebProvider(WebProvider):
    """Bocha (博查) Web Search API (web search only)."""

    name = "bocha"
    default_base_url = "https://api.bocha.cn"
    max_count = 50
    supports_fetch = False
    supported_options = frozenset(
        {
            "count",
            "need_content",
            "freshness",
            "include_domains",
            "exclude_domains",
            "provider_options",
        }
    )

    _FRESHNESS = {
        "day": "oneDay",
        "week": "oneWeek",
        "month": "oneMonth",
        "year": "oneYear",
    }

    def _bocha_freshness(self, value: str) -> str:
        parsed = _parse_freshness(value, self.name)
        if parsed[0] == "relative":
            return self._FRESHNESS[parsed[1]]
        if parsed[0] == "date":
            return parsed[1]
        return f"{parsed[1]}..{parsed[2]}"

    def search_response(self, query: str, options: SearchOptions | None = None) -> SearchResponse:
        opts = options or SearchOptions()
        self._check_options(opts)
        unknown = sorted(set(opts.provider_options) - {"summary"})
        if unknown:
            raise WebProviderError(f"bocha: unsupported provider option(s): {', '.join(unknown)}")
        summary = opts.provider_options.get("summary", True)
        if not isinstance(summary, bool):
            raise WebProviderError("bocha: provider option 'summary' must be a boolean")
        count = _clamp_count(opts.count, self.max_count, self.name)
        payload: dict[str, Any] = {"query": query, "count": count, "summary": summary}
        if opts.freshness:
            payload["freshness"] = self._bocha_freshness(opts.freshness)
        if opts.include_domains:
            if len(opts.include_domains) > 100:
                raise WebProviderError("bocha: include_domains supports at most 100 domains")
            payload["include"] = "|".join(opts.include_domains)
        if opts.exclude_domains:
            if len(opts.exclude_domains) > 100:
                raise WebProviderError("bocha: exclude_domains supports at most 100 domains")
            payload["exclude"] = "|".join(opts.exclude_domains)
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
        if not isinstance(body, Mapping):
            raise WebProviderError("bocha: unexpected search response shape")
        pages = body.get("webPages")
        if pages is None:
            items: list[Any] = []
        elif not isinstance(pages, Mapping):
            raise WebProviderError("bocha: unexpected webPages shape")
        else:
            value = pages.get("value")
            if value is None:
                items = []
            elif not isinstance(value, list):
                raise WebProviderError("bocha: unexpected webPages.value shape")
            else:
                items = value
        results: list[WebSearchResult] = []
        normalized_keys = {
            "name",
            "title",
            "url",
            "snippet",
            "summary",
            "siteName",
            "site_name",
            "datePublished",
            "date",
        }
        for item in items:
            if not isinstance(item, Mapping):
                continue
            snippet = _text(item.get("snippet"))
            summary_text = _text(item.get("summary")) or snippet
            site_name = _optional_text(item.get("siteName") or item.get("site_name"))
            published = _optional_text(item.get("datePublished") or item.get("date"))
            metadata = {key: value for key, value in item.items() if key not in normalized_keys}
            metadata["raw"] = dict(item)
            results.append(
                WebSearchResult(
                    title=_text(item.get("name") or item.get("title")),
                    url=_text(item.get("url")),
                    snippet=snippet,
                    summary=summary_text,
                    content="",
                    site_name=site_name,
                    date=published,
                    published_at=published,
                    source=site_name,
                    metadata=metadata,
                )
            )
        metadata: dict[str, Any] = {"log_id": data.get("log_id")}
        if isinstance(body.get("queryContext"), Mapping):
            metadata["query_context"] = body["queryContext"]
        if isinstance(pages, Mapping):
            for source_key, target_key in (
                ("webSearchUrl", "web_search_url"),
                ("totalEstimatedMatches", "total_estimated_matches"),
                ("someResultsRemoved", "some_results_removed"),
            ):
                if source_key in pages:
                    metadata[target_key] = pages[source_key]
        for key in ("images", "videos"):
            if key in body:
                metadata[key] = body[key]
        return SearchResponse(query=query, provider=self.name, results=results[:count], metadata=metadata)


class TencentWebProvider(WebProvider):
    """Tencent Yuanbao Search (WSA SearchPro).

    Supports both official authentication modes:

    - service API key: ``POST https://api.wsa.cloud.tencent.com/SearchPro`` with
      ``Authorization: Bearer <TENCENT_SEARCH_API_KEY>``;
    - Tencent Cloud TC3-HMAC-SHA256: ``POST https://wsa.tencentcloudapi.com/``
      with ``X-TC-Action: SearchPro`` and ``X-TC-Version: 2025-05-08``, using
      ``TENCENTCLOUD_SECRET_ID`` / ``TENCENTCLOUD_SECRET_KEY`` (and optional
      ``TENCENTCLOUD_SESSION_TOKEN``).

    The service API key takes precedence when both credential sets are set.
    The SearchPro request fields are PascalCase; ``Pages`` is a list of JSON
    strings that must be parsed again.  Product editions differ in which
    parameters they support; unsupported parameters are sent only when
    explicitly requested and server errors are surfaced rather than silently
    ignored.
    """

    name = "tencent"
    default_base_url = "https://api.wsa.cloud.tencent.com"
    max_count = 50
    supports_fetch = False
    supported_options = frozenset(
        {
            "count",
            "need_content",
            "freshness",
            "include_domains",
            "exclude_domains",
            "provider_options",
        }
    )
    _CNT_LEVELS = (10, 20, 30, 40, 50)
    _MODES = (0, 1, 2)
    _API_KEY_BASE_URL = "https://api.wsa.cloud.tencent.com"
    _TC3_BASE_URL = "https://wsa.tencentcloudapi.com"

    def __init__(
        self,
        api_key: str = "",
        *,
        secret_id: str = "",
        secret_key: str = "",
        session_token: str | None = None,
        base_url: str = "",
        timeout: float = 30.0,
        user_agent: str | None = None,
        max_retries: int = 2,
        backoff: float = 0.5,
    ) -> None:
        service_key = str(api_key or "").strip()
        self._secret_id = str(secret_id or "").strip()
        self._secret_key = str(secret_key or "").strip()
        self._session_token = str(session_token).strip() if session_token else None
        if service_key:
            self._auth_mode = "api_key"
        elif self._secret_id and self._secret_key:
            self._auth_mode = "tc3"
        else:
            self._auth_mode = "missing"
        self.default_base_url = self._API_KEY_BASE_URL if self._auth_mode == "api_key" else self._TC3_BASE_URL
        super().__init__(
            service_key,
            base_url=base_url,
            timeout=timeout,
            user_agent=user_agent,
            max_retries=max_retries,
            backoff=backoff,
        )

    def _has_credentials(self) -> bool:
        return bool(self._api_key) or bool(self._secret_id and self._secret_key)

    def _missing_credentials_message(self) -> str:
        return (
            "web provider 'tencent' needs credentials: set TENCENT_SEARCH_API_KEY "
            "(service API key) or TENCENTCLOUD_SECRET_ID and TENCENTCLOUD_SECRET_KEY "
            "(TC3 signing)"
        )

    def _search_request(self, payload: Mapping[str, Any]) -> tuple[str, dict[str, str], bytes | None]:
        if self._auth_mode == "api_key":
            return (
                self._endpoint("/SearchPro"),
                {"Authorization": f"Bearer {self._api_key}"},
                None,
            )
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        host = urllib.parse.urlsplit(self.base_url).netloc
        headers = _tc3_headers(
            secret_id=self._secret_id,
            secret_key=self._secret_key,
            host=host,
            payload=body,
            session_token=self._session_token,
        )
        return self._endpoint("/"), headers, body

    def _snap_count(self, count: int) -> int:
        for level in self._CNT_LEVELS:
            if level >= count:
                return level
        return self._CNT_LEVELS[-1]

    def _freshness_value(self, value: str) -> str:
        parsed = _parse_freshness(value, self.name)
        if parsed[0] == "relative":
            return {"day": "d1", "week": "d7", "month": "m1", "year": "y1"}[parsed[1]]
        if parsed[0] == "date":
            return parsed[1]
        return f"{parsed[1]},{parsed[2]}"

    def _provider_options(self, options: Mapping[str, Any]) -> dict[str, Any]:
        unknown = sorted(set(options) - {"mode", "industry", "switch", "deeplinks"})
        if unknown:
            raise WebProviderError(f"tencent: unsupported provider option(s): {', '.join(unknown)}")
        mapped: dict[str, Any] = {}
        if "mode" in options:
            mode = options["mode"]
            if isinstance(mode, bool) or mode not in self._MODES:
                raise WebProviderError(f"tencent: provider option 'mode' must be one of {list(self._MODES)}")
            mapped["Mode"] = mode
        if "industry" in options:
            industry = options["industry"]
            if not isinstance(industry, str) or not industry.strip():
                raise WebProviderError("tencent: provider option 'industry' must be a non-empty string")
            mapped["Industry"] = industry.strip()
        if "switch" in options:
            switch = options["switch"]
            if switch != "open_summary":
                raise WebProviderError("tencent: provider option 'switch' currently supports only 'open_summary'")
            mapped["Switch"] = switch
        if "deeplinks" in options:
            deeplinks = options["deeplinks"]
            if not isinstance(deeplinks, bool):
                raise WebProviderError("tencent: provider option 'deeplinks' must be a boolean")
            mapped["Deeplinks"] = deeplinks
        return mapped

    def search_response(self, query: str, options: SearchOptions | None = None) -> SearchResponse:
        opts = options or SearchOptions()
        self._check_options(opts)
        count = _clamp_count(opts.count, self.max_count, self.name)
        payload: dict[str, Any] = {"Query": query, "Cnt": self._snap_count(count)}
        if opts.include_domains and opts.exclude_domains:
            raise WebProviderError(
                "tencent: include_domains and exclude_domains cannot be combined (Site takes one filter form)"
            )
        if opts.include_domains:
            if len(opts.include_domains) > 1:
                raise WebProviderError("tencent: include_domains supports at most one domain per search")
            payload["Site"] = opts.include_domains[0]
        elif opts.exclude_domains:
            if len(opts.exclude_domains) > 5:
                raise WebProviderError("tencent: exclude_domains supports at most five domains per search")
            payload["Site"] = "exclude:" + "|".join(opts.exclude_domains)
        if opts.freshness:
            payload["Freshness"] = self._freshness_value(opts.freshness)
        if opts.need_content:
            payload["NeedContent"] = True
        payload.update(self._provider_options(opts.provider_options))

        url, headers, body = self._search_request(payload)
        data = self._request_json(
            "POST",
            url,
            headers=headers,
            payload=payload,
            raw_body=body,
        )
        if not isinstance(data, Mapping):
            raise WebProviderError("tencent: unexpected search response shape")
        body = data.get("Response") if isinstance(data.get("Response"), Mapping) else data
        if not isinstance(body, Mapping):
            raise WebProviderError("tencent: unexpected search response shape")
        error = body.get("Error")
        if isinstance(error, (Mapping, str)):
            code = error.get("Code") if isinstance(error, Mapping) else ""
            message = error.get("Message") if isinstance(error, Mapping) else str(error)
            code_text = _text(code)
            retryable = any(token in code_text for token in ("Limit", "Timeout", "InternalError", "FailedOperation"))
            raise WebProviderError(
                f"tencent: {code_text or 'request failed'}: {_text(message) or 'search failed'}",
                retryable=retryable,
            )
        pages = body.get("Pages")
        if not isinstance(pages, list):
            raise WebProviderError("tencent: unexpected search response shape")
        results: list[WebSearchResult] = []
        normalized_keys = {"title", "date", "url", "passage", "content", "site", "score"}
        for raw_page in pages:
            doc: Any = raw_page
            if isinstance(raw_page, str):
                try:
                    doc = json.loads(raw_page)
                except ValueError:
                    logger.warning("tencent: skipping a Pages entry that is not valid JSON")
                    continue
            if not isinstance(doc, Mapping):
                continue
            url = _text(doc.get("url"))
            passage = _text(doc.get("passage"))
            content = _text(doc.get("content"))
            published = _optional_text(doc.get("date"))
            site_name = _optional_text(doc.get("site"))
            metadata = {key: value for key, value in doc.items() if key not in normalized_keys}
            metadata["raw"] = dict(doc)
            results.append(
                WebSearchResult(
                    title=_text(doc.get("title")),
                    url=url,
                    snippet=passage,
                    summary=passage or content,
                    content=content,
                    site_name=site_name,
                    date=published,
                    score=_number(doc.get("score")),
                    published_at=published,
                    source=site_name,
                    metadata=metadata,
                )
            )
        response_metadata = {
            "query": body.get("Query"),
            "version": body.get("Version"),
            "msg": body.get("Msg"),
            "request_id": body.get("RequestId"),
        }
        return SearchResponse(
            query=query,
            provider=self.name,
            results=results[:count],
            metadata={key: value for key, value in response_metadata.items() if value is not None},
        )


_PROVIDERS: dict[str, type[WebProvider]] = {
    "deepseek": DeepSeekWebProvider,
    "tavily": TavilyWebProvider,
    "brave": BraveWebProvider,
    "serper": SerperWebProvider,
    "bocha": BochaWebProvider,
    "tencent": TencentWebProvider,
}


class SearchRegistry:
    """A named set of configured search providers with optional fallback.

    Explicit provider selection uses only that provider; the default path tries
    ``default`` then ``fallback`` in order, and only on a retryable provider
    error.  Fallback is empty by default.
    """

    def __init__(
        self,
        providers: Mapping[str, WebProvider],
        *,
        default: str | None = None,
        fallback: Sequence[str] = (),
    ) -> None:
        if not providers:
            raise ValueError("a search registry needs at least one provider")
        self.providers: dict[str, WebProvider] = {}
        for name, provider in providers.items():
            key = str(name).strip().lower()
            if not key:
                raise ValueError("search provider names must be non-empty")
            if key in self.providers:
                raise ValueError(f"duplicate search provider {key!r}")
            self.providers[key] = provider
        chosen = (default or next(iter(self.providers))).strip().lower()
        if chosen not in self.providers:
            raise ValueError(
                f"default search provider {default!r} is not configured; configured: {', '.join(self.providers)}"
            )
        self.default = chosen
        seen = {chosen}
        order: list[str] = []
        for name in fallback:
            key = str(name).strip().lower()
            if not key or key in seen:
                continue
            if key not in self.providers:
                raise ValueError(
                    f"fallback search provider {name!r} is not configured; configured: {', '.join(self.providers)}"
                )
            seen.add(key)
            order.append(key)
        self.fallback = tuple(order)

    def names(self) -> list[str]:
        return list(self.providers)

    def provider(self, name: str | None = None) -> WebProvider:
        key = (name if name is not None else self.default).strip().lower()
        if key not in self.providers:
            raise WebProviderError(f"unknown search provider {name!r}; configured: {', '.join(self.providers)}")
        return self.providers[key]

    def search(
        self,
        query: str,
        options: SearchOptions | None = None,
        *,
        provider: str | None = None,
    ) -> SearchResponse:
        opts = options or SearchOptions()
        if provider:
            return self.provider(provider).search_response(query, opts)
        order = [self.default, *self.fallback]
        tried: list[str] = []
        errors: list[WebProviderError] = []
        for index, name in enumerate(order):
            tried.append(name)
            try:
                response = self.providers[name].search_response(query, opts)
                if len(tried) > 1:
                    metadata = {**response.metadata, "fallback_from": tried[:-1]}
                    response = SearchResponse(
                        query=response.query,
                        provider=response.provider,
                        results=response.results,
                        metadata=metadata,
                    )
                return response
            except WebProviderError as exc:
                errors.append(exc)
                if not exc.retryable or index + 1 >= len(order):
                    if len(tried) > 1:
                        detail = "; ".join(
                            f"{attempted}: {error}" for attempted, error in zip(tried, errors, strict=True)
                        )
                        raise WebProviderError(
                            f"all search providers failed: {detail}",
                            retryable=exc.retryable,
                            status_code=exc.status_code,
                        ) from exc
                    raise
        raise errors[-1]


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
    secret_id: str | None = None,
    secret_key: str | None = None,
    session_token: str | None = None,
    base_url: str = "",
    timeout: Any = 30.0,
    user_agent: str | None = None,
    max_retries: int = 2,
    backoff: float = 0.5,
    env: Mapping[str, str] | None = None,
    capability: str = "search",
) -> WebProvider:
    """Build a provider by name, resolving credentials from *env* when omitted.

    For ``tencent``, a service API key (``api_key`` /
    ``TENCENT_SEARCH_API_KEY`` / ``TENCENTCLOUD_WSA_APIKEY``) is preferred;
    otherwise ``secret_id`` + ``secret_key`` (or the conventional
    ``TENCENTCLOUD_SECRET_ID`` / ``TENCENTCLOUD_SECRET_KEY`` variables) select
    TC3-HMAC-SHA256 authentication.
    """
    name = validate_web_provider(provider, capability=capability)
    values = os.environ if env is None else env
    resolved_key = (api_key or "").strip()
    if not resolved_key:
        for variable in WEB_PROVIDER_API_KEY_ENV.get(name, ()):
            candidate = values.get(variable, "")
            if candidate:
                resolved_key = candidate
                break
    resolved_secret_id = (secret_id or "").strip()
    resolved_secret_key = (secret_key or "").strip()
    resolved_session = (session_token or "").strip() or None
    if name == "tencent" and not resolved_key:
        if not resolved_secret_id:
            for variable in WEB_PROVIDER_SECRET_ID_ENV.get(name, ()):
                candidate = values.get(variable, "")
                if candidate:
                    resolved_secret_id = candidate
                    break
        if not resolved_secret_key:
            for variable in WEB_PROVIDER_SECRET_KEY_ENV.get(name, ()):
                candidate = values.get(variable, "")
                if candidate:
                    resolved_secret_key = candidate
                    break
        if resolved_session is None:
            for variable in WEB_PROVIDER_SESSION_TOKEN_ENV.get(name, ()):
                candidate = values.get(variable, "")
                if candidate:
                    resolved_session = candidate
                    break
    if name == "tencent":
        if not resolved_key and not (resolved_secret_id and resolved_secret_key):
            if resolved_secret_id or resolved_secret_key:
                missing = "TENCENTCLOUD_SECRET_KEY" if resolved_secret_id else "TENCENTCLOUD_SECRET_ID"
                raise ValueError(
                    f"web provider 'tencent' needs both SecretId and SecretKey for TC3 signing: missing {missing}"
                )
            raise ValueError(
                "web provider 'tencent' needs credentials: set TENCENT_SEARCH_API_KEY "
                "(service API key) or TENCENTCLOUD_SECRET_ID and TENCENTCLOUD_SECRET_KEY "
                "(TC3 signing)"
            )
        return TencentWebProvider(
            resolved_key,
            secret_id=resolved_secret_id,
            secret_key=resolved_secret_key,
            session_token=resolved_session,
            base_url=base_url,
            timeout=parse_web_timeout(timeout, "timeout"),
            user_agent=user_agent,
            max_retries=max_retries,
            backoff=backoff,
        )
    if not resolved_key:
        names = " or ".join(WEB_PROVIDER_API_KEY_ENV.get(name, ())) or "an API key"
        raise ValueError(f"web provider '{name}' needs an API key: set {names}")
    return _PROVIDERS[name](
        resolved_key,
        base_url=base_url,
        timeout=parse_web_timeout(timeout, "timeout"),
        user_agent=user_agent,
        max_retries=max_retries,
        backoff=backoff,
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
    secret_id: str | None = None
    secret_key: str | None = None
    session_token: str | None = None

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
        secret_id = (
            values.get("CLIVER_FETCH_SECRET_ID", "").strip()
            or values.get("CLIVER_SEARCH_SECRET_ID", "").strip()
            or None
        )
        secret_key = (
            values.get("CLIVER_FETCH_SECRET_KEY", "").strip()
            or values.get("CLIVER_SEARCH_SECRET_KEY", "").strip()
            or None
        )
        session_token = (
            values.get("CLIVER_FETCH_SESSION_TOKEN", "").strip()
            or values.get("CLIVER_SEARCH_SESSION_TOKEN", "").strip()
            or None
        )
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
        secret_id = values.get(f"{prefix}_SECRET_ID", "").strip() or None
        secret_key = values.get(f"{prefix}_SECRET_KEY", "").strip() or None
        session_token = values.get(f"{prefix}_SESSION_TOKEN", "").strip() or None
        base_url = values.get(f"{prefix}_BASE_URL", "").strip()
        timeout_raw = values.get(f"{prefix}_TIMEOUT", "").strip()

    timeout = parse_web_timeout(timeout_raw, timeout_name) if timeout_raw else 30.0
    return create_web_provider(
        provider,
        api_key=api_key,
        secret_id=secret_id,
        secret_key=secret_key,
        session_token=session_token,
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
    "FetchResponse",
    "SearchOptions",
    "SearchProvider",
    "SearchRegistry",
    "SearchResponse",
    "SearchResult",
    "SerperWebProvider",
    "TavilyWebProvider",
    "TencentWebProvider",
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
