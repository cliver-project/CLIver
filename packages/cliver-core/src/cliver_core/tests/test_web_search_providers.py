"""Tencent, Bocha, DeepSeek option mapping, retries, and search selection."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request

import pytest

import cliver_core.tools.web_search as web_search_module
import cliver_core.web as web
from cliver_core.web import (
    SearchOptions,
    SearchRegistry,
    SearchResponse,
    WebProvider,
    WebProviderError,
    WebSearchResult,
    create_web_provider,
)


class _Response:
    def __init__(self, payload) -> None:
        self._body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args) -> bool:
        return False


class _Recorder:
    def __init__(self, *responses) -> None:
        self.responses = list(responses)
        self.requests: list[tuple[urllib.request.Request, float | None]] = []

    def __call__(self, request, timeout=None):
        self.requests.append((request, timeout))
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return _Response(response)


def _http_error(code: int, body: bytes = b'{"error": {"message": "rate limited"}}') -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.test", code, "Error", {}, io.BytesIO(body))


def _body(request: urllib.request.Request):
    return json.loads(request.data.decode("utf-8")) if request.data else None


def _header(request: urllib.request.Request, name: str) -> str | None:
    headers = {key.lower(): value for key, value in request.header_items()}
    return headers.get(name.lower())


# ── Tencent Yuanbao Search (WSA SearchPro) ─────────────────────


def test_tencent_search_pro_request_and_response_mapping(monkeypatch) -> None:
    page = {
        "title": "人工智能发展现状",
        "url": "https://example.test/ai",
        "date": "2025/02/26 09:37:00",
        "passage": "标准摘要",
        "content": "动态摘要",
        "site": "示例网",
        "score": 0.84889734,
        "authority_level": 4,
        "pics": [{"caption": "配图", "origin_url": "https://example.test/ai.jpg"}],
        "favicon": "https://example.test/favicon.ico",
        "deeplinks": [{"title": "子链", "url": "https://example.test/ai#part"}],
    }
    recorder = _Recorder(
        {
            "Response": {
                "Query": "人工智能",
                "Version": "flagship",
                "Msg": "",
                "RequestId": "req-123",
                "Pages": [json.dumps(page, ensure_ascii=False), "not-json"],
            }
        }
    )
    monkeypatch.setattr(web.urllib.request, "urlopen", recorder)
    provider = create_web_provider("tencent", api_key="tencent-key", max_retries=0)

    response = provider.search_response(
        "人工智能",
        SearchOptions(
            count=5,
            need_content=True,
            freshness="week",
            include_domains=["zhihu.com"],
            provider_options={
                "mode": 2,
                "industry": "news",
                "switch": "open_summary",
                "deeplinks": True,
            },
        ),
    )

    request, timeout = recorder.requests[0]
    assert request.full_url == "https://api.wsa.cloud.tencent.com/SearchPro"
    assert request.get_method() == "POST"
    assert _header(request, "Authorization") == "Bearer tencent-key"
    assert timeout == 30.0
    assert _body(request) == {
        "Query": "人工智能",
        "Cnt": 10,
        "Site": "zhihu.com",
        "Freshness": "d7",
        "NeedContent": True,
        "Mode": 2,
        "Industry": "news",
        "Switch": "open_summary",
        "Deeplinks": True,
    }

    assert response.provider == "tencent"
    assert response.query == "人工智能"
    assert len(response.results) == 1
    item = response.results[0]
    assert item.title == "人工智能发展现状"
    assert item.url == "https://example.test/ai"
    assert item.snippet == "标准摘要"
    assert item.summary == "标准摘要"
    assert item.content == "动态摘要"
    assert item.site_name == "示例网"
    assert item.source == "示例网"
    assert item.date == "2025/02/26 09:37:00"
    assert item.published_at == "2025/02/26 09:37:00"
    assert item.score == 0.84889734
    assert item.metadata["authority_level"] == 4
    assert item.metadata["pics"] == page["pics"]
    assert item.metadata["favicon"] == page["favicon"]
    assert item.metadata["deeplinks"] == page["deeplinks"]
    assert item.metadata["raw"]["url"] == page["url"]
    assert response.metadata["version"] == "flagship"
    assert response.metadata["request_id"] == "req-123"
    assert response.metadata["query"] == "人工智能"


def test_tencent_site_exclude_freshness_range_and_option_errors(monkeypatch) -> None:
    recorder = _Recorder({"Response": {"Pages": []}})
    monkeypatch.setattr(web.urllib.request, "urlopen", recorder)
    provider = create_web_provider("tencent", api_key="k", max_retries=0)

    response = provider.search_response(
        "q",
        SearchOptions(
            count=20,
            exclude_domains=["a.com", "b.com"],
            freshness="2025-01-01..2025-01-31",
        ),
    )
    assert _body(recorder.requests[0][0]) == {
        "Query": "q",
        "Cnt": 20,
        "Site": "exclude:a.com|b.com",
        "Freshness": "2025-01-01,2025-01-31",
    }
    assert response.results == []

    with pytest.raises(WebProviderError, match="cannot be combined"):
        provider.search_response("q", SearchOptions(include_domains=["a.com"], exclude_domains=["b.com"]))
    with pytest.raises(WebProviderError, match="at most one"):
        provider.search_response("q", SearchOptions(include_domains=["a.com", "b.com"]))
    with pytest.raises(WebProviderError, match="at most five"):
        provider.search_response("q", SearchOptions(exclude_domains=["a", "b", "c", "d", "e", "f"]))
    with pytest.raises(WebProviderError, match="unsupported search option"):
        provider.search_response("q", SearchOptions(language="zh"))
    with pytest.raises(WebProviderError, match="provider option 'mode'"):
        provider.search_response("q", SearchOptions(provider_options={"mode": 9}))
    with pytest.raises(WebProviderError, match="unsupported provider option"):
        provider.search_response("q", SearchOptions(provider_options={"unknown": 1}))


def test_tencent_service_errors_empty_results_and_env_keys(monkeypatch) -> None:
    recorder = _Recorder(
        {"Response": {"Error": {"Code": "UnauthorizedOperation", "Message": "no access"}}},
        {"Response": {"Error": {"Code": "RequestLimitExceeded", "Message": "slow down"}}},
        {"Response": {"Pages": None}},
    )
    monkeypatch.setattr(web.urllib.request, "urlopen", recorder)
    provider = create_web_provider("tencent", api_key="k", max_retries=0)

    with pytest.raises(WebProviderError, match="UnauthorizedOperation.*no access") as excinfo:
        provider.search_response("q")
    assert excinfo.value.retryable is False

    with pytest.raises(WebProviderError, match="RequestLimitExceeded") as excinfo:
        provider.search_response("q")
    assert excinfo.value.retryable is True

    with pytest.raises(WebProviderError, match="unexpected search response shape"):
        provider.search_response("q")

    from_env = create_web_provider("tencent", env={"TENCENTCLOUD_WSA_APIKEY": "fallback-key"})
    assert isinstance(from_env, web.TencentWebProvider)
    with pytest.raises(ValueError, match="TENCENT_SEARCH_API_KEY"):
        create_web_provider("tencent", env={})


# ── Bocha Web Search ───────────────────────────────────────────


def test_bocha_web_search_request_and_response_mapping(monkeypatch) -> None:
    item = {
        "name": "博查结果",
        "url": "https://bocha.test/item",
        "displayUrl": "https://bocha.test/item",
        "snippet": "短摘要",
        "summary": "长摘要",
        "siteName": "博查",
        "datePublished": "2024-07-22T00:00:00+08:00",
        "profileName": "extra",
    }
    recorder = _Recorder(
        {
            "code": 200,
            "log_id": "log-1",
            "msg": None,
            "data": {
                "_type": "SearchResponse",
                "queryContext": {"originalQuery": "bq"},
                "webPages": {
                    "webSearchUrl": "https://bochaai.com/search?q=bq",
                    "totalEstimatedMatches": 123,
                    "someResultsRemoved": False,
                    "value": [item],
                },
                "images": {"value": []},
                "videos": None,
            },
        }
    )
    monkeypatch.setattr(web.urllib.request, "urlopen", recorder)
    provider = create_web_provider("bocha", api_key="bocha-key", max_retries=0)

    response = provider.search_response(
        "bq",
        SearchOptions(
            count=2,
            freshness="month",
            include_domains=["a.com", "b.com"],
            exclude_domains=["c.com"],
            provider_options={"summary": False},
        ),
    )

    request, _ = recorder.requests[0]
    assert request.full_url == "https://api.bocha.cn/v1/web-search"
    assert _header(request, "Authorization") == "Bearer bocha-key"
    assert _body(request) == {
        "query": "bq",
        "count": 2,
        "summary": False,
        "freshness": "oneMonth",
        "include": "a.com|b.com",
        "exclude": "c.com",
    }

    assert response.provider == "bocha"
    assert len(response.results) == 1
    result = response.results[0]
    assert result.title == "博查结果"
    assert result.url == "https://bocha.test/item"
    assert result.snippet == "短摘要"
    assert result.summary == "长摘要"
    assert result.site_name == "博查"
    assert result.source == "博查"
    assert result.date == "2024-07-22T00:00:00+08:00"
    assert result.published_at == "2024-07-22T00:00:00+08:00"
    assert result.metadata["displayUrl"] == "https://bocha.test/item"
    assert result.metadata["profileName"] == "extra"
    assert result.metadata["raw"]["name"] == "博查结果"
    assert response.metadata["log_id"] == "log-1"
    assert response.metadata["query_context"] == {"originalQuery": "bq"}
    assert response.metadata["web_search_url"] == "https://bochaai.com/search?q=bq"
    assert response.metadata["total_estimated_matches"] == 123
    assert response.metadata["some_results_removed"] is False
    assert response.metadata["images"] == {"value": []}


def test_bocha_errors_freshness_and_empty_results(monkeypatch) -> None:
    recorder = _Recorder(
        {"code": 400, "msg": "bad query", "log_id": "l"},
        {"code": 200, "log_id": "l2", "data": {"webPages": None}},
        {"code": 200, "log_id": "l3", "data": {"webPages": {"value": "not-a-list"}}},
    )
    monkeypatch.setattr(web.urllib.request, "urlopen", recorder)
    provider = create_web_provider("bocha", api_key="k", max_retries=0)

    with pytest.raises(WebProviderError, match="bad query"):
        provider.search_response("q")
    empty = provider.search_response("q")
    assert empty.results == []
    assert empty.metadata["log_id"] == "l2"
    with pytest.raises(WebProviderError, match="webPages.value"):
        provider.search_response("q")

    with pytest.raises(WebProviderError, match="unsupported freshness"):
        provider.search_response("q", SearchOptions(freshness="last-week"))
    with pytest.raises(WebProviderError, match="unsupported search option"):
        provider.search_response("q", SearchOptions(language="zh"))
    with pytest.raises(WebProviderError, match="must be a boolean"):
        provider.search_response("q", SearchOptions(provider_options={"summary": "yes"}))


# ── DeepSeek option translation ────────────────────────────────


def test_deepseek_normalized_options_map_to_query_operators(monkeypatch) -> None:
    recorder = _Recorder({"results": []})
    monkeypatch.setattr(web.urllib.request, "urlopen", recorder)
    provider = create_web_provider("deepseek", api_key="k", max_retries=0)

    provider.search_response(
        "query",
        SearchOptions(
            count=3,
            need_content=True,
            include_domains=["a.com", "b.com"],
            exclude_domains=["bad.com"],
            language="zh",
            freshness="2025-01-01..2025-01-31",
            ori_question="original",
            localization="1.2.3.4",
        ),
    )

    request, _ = recorder.requests[0]
    assert _body(request) == {
        "query": "query site:a.com OR site:b.com -site:bad.com lang:zh after:2025-01-01 before:2025-01-31",
        "count": 3,
        "need_content": True,
        "ori_question": "original",
        "localization": "1.2.3.4",
    }
    with pytest.raises(WebProviderError, match="unsupported search option"):
        provider.search_response("q", SearchOptions(region="cn"))


# ── Retry and error handling ───────────────────────────────────


def test_retryable_http_errors_use_bounded_exponential_backoff(monkeypatch) -> None:
    recorder = _Recorder(_http_error(429), _http_error(500), {"results": []})
    monkeypatch.setattr(web.urllib.request, "urlopen", recorder)
    delays: list[float] = []
    monkeypatch.setattr(web.time, "sleep", delays.append)
    provider = create_web_provider("deepseek", api_key="k", max_retries=2, backoff=0.25)

    provider.search("q")

    assert len(recorder.requests) == 3
    assert delays == [0.25, 0.5]


def test_auth_errors_are_not_retried_and_do_not_leak_the_key(monkeypatch) -> None:
    secret = "super-secret-dummy-key"
    recorder = _Recorder(_http_error(401, b'{"error": {"message": "invalid api key"}}'))
    monkeypatch.setattr(web.urllib.request, "urlopen", recorder)
    delays: list[float] = []
    monkeypatch.setattr(web.time, "sleep", delays.append)
    provider = create_web_provider("deepseek", api_key=secret, max_retries=2, backoff=0.1)

    with pytest.raises(WebProviderError) as excinfo:
        provider.search("q")

    assert len(recorder.requests) == 1
    assert delays == []
    assert excinfo.value.status_code == 401
    assert excinfo.value.retryable is False
    assert secret not in str(excinfo.value)
    assert "invalid api key" in str(excinfo.value)


def test_exhausted_retryable_errors_keep_the_last_status(monkeypatch) -> None:
    recorder = _Recorder(_http_error(503), _http_error(503))
    monkeypatch.setattr(web.urllib.request, "urlopen", recorder)
    monkeypatch.setattr(web.time, "sleep", lambda _delay: None)
    provider = create_web_provider("deepseek", api_key="k", max_retries=1, backoff=0)

    with pytest.raises(WebProviderError) as excinfo:
        provider.search("q")

    assert len(recorder.requests) == 2
    assert excinfo.value.status_code == 503
    assert excinfo.value.retryable is True


def test_timeout_retries_then_succeeds(monkeypatch) -> None:
    recorder = _Recorder(urllib.error.URLError(TimeoutError("timed out")), {"results": []})
    monkeypatch.setattr(web.urllib.request, "urlopen", recorder)
    monkeypatch.setattr(web.time, "sleep", lambda _delay: None)
    provider = create_web_provider("deepseek", api_key="k", max_retries=1, backoff=0)

    results = provider.search("q")

    assert results == []
    assert len(recorder.requests) == 2


# ── Registry and WebSearch tool selection ──────────────────────


class _StubProvider(WebProvider):
    max_count = 50

    def __init__(
        self, name: str, *, error: WebProviderError | None = None, results: list[WebSearchResult] | None = None
    ):
        self.name = name
        super().__init__("dummy")
        self.error = error
        self.results = results or [WebSearchResult(title=name, url=f"https://{name}.test/item", snippet="s")]
        self.calls: list[tuple[str, SearchOptions]] = []

    def search_response(self, query: str, options: SearchOptions | None = None) -> SearchResponse:
        opts = options or SearchOptions()
        self.calls.append((query, opts))
        if self.error is not None:
            raise self.error
        return SearchResponse(query=query, provider=self.name, results=self.results)


def test_search_registry_default_fallback_and_explicit_selection() -> None:
    primary = _StubProvider("primary", error=WebProviderError("429", retryable=True))
    backup = _StubProvider("backup")
    registry = SearchRegistry({"primary": primary, "backup": backup}, default="primary", fallback=["backup"])

    response = registry.search("q")
    assert response.provider == "backup"
    assert response.metadata["fallback_from"] == ["primary"]
    assert len(primary.calls) == 1
    assert len(backup.calls) == 1

    with pytest.raises(WebProviderError, match="429"):
        registry.search("q", provider="primary")
    assert len(backup.calls) == 1  # explicit selection does not fall back

    explicit = registry.search("q", provider="backup")
    assert explicit.provider == "backup"
    with pytest.raises(WebProviderError, match="unknown search provider"):
        registry.search("q", provider="missing")

    no_fallback = SearchRegistry({"primary": primary}, default="primary")
    with pytest.raises(WebProviderError, match="429"):
        no_fallback.search("q")


def test_registry_skips_fallback_on_non_retryable_error() -> None:
    primary = _StubProvider("primary", error=WebProviderError("401 unauthorized"))
    backup = _StubProvider("backup")
    registry = SearchRegistry({"primary": primary, "backup": backup}, default="primary", fallback=["backup"])

    with pytest.raises(WebProviderError, match="401"):
        registry.search("q")
    assert backup.calls == []


def test_make_web_search_tool_selects_provider_fallback_and_options() -> None:
    primary = _StubProvider("primary", error=WebProviderError("429", retryable=True))
    backup = _StubProvider("backup")
    tool = web_search_module.make_web_search_tool(
        providers={"primary": primary, "backup": backup},
        default_provider="primary",
        fallback_providers=["backup"],
    )

    result = tool.execute(query="hello")
    assert "Provider: backup" in result[0]["text"]
    assert backup.calls[-1][1] == SearchOptions(count=10)
    assert len(primary.calls) == 1
    assert len(backup.calls) == 1

    explicit = tool.execute(query="hello", provider="primary")
    assert "error" in explicit[0] and "429" in explicit[0]["error"]
    assert len(backup.calls) == 1

    missing = tool.execute(query="hello", provider="nope")
    assert "unknown search provider" in missing[0]["error"]
    assert "primary" in missing[0]["error"]

    options_result = tool.execute(
        query="weather",
        count=3,
        provider="backup",
        freshness="week",
        include_domains=["a.com"],
        exclude_domains=["b.com"],
        language="en",
        region="us",
        safe_search=True,
        provider_options={"industry": "news", "mode": 2},
    )
    assert "Provider: backup" in options_result[0]["text"]
    options = backup.calls[-1][1]
    assert options.count == 3
    assert options.freshness == "week"
    assert options.include_domains == ("a.com",)
    assert options.exclude_domains == ("b.com",)
    assert options.language == "en"
    assert options.region == "us"
    assert options.safe_search is True
    assert options.provider_options == {"industry": "news", "mode": 2}

    assert tool.parameters["properties"]["provider_options"]["type"] == "object"
    assert "industry" in tool.description
    assert "Configured providers: primary (default), backup." in tool.description

    invalid = tool.execute(query="hello", provider_options="industry=news")
    assert "provider_options must be an object" in invalid[0]["error"]


def test_unsupported_provider_option_returns_an_error_not_empty_results(monkeypatch) -> None:
    def fail(*args, **kwargs):  # pragma: no cover - must not be called
        raise AssertionError("HTTP request should not be sent for an unsupported option")

    monkeypatch.setattr(web.urllib.request, "urlopen", fail)
    provider = create_web_provider("brave", api_key="k", max_retries=0)
    tool = web_search_module.make_web_search_tool(provider)

    result = tool.execute(query="q", freshness="week")

    assert "error" in result[0]
    assert "unsupported search option" in result[0]["error"]
    assert "freshness" in result[0]["error"]


@pytest.mark.parametrize(
    ("provider", "needle"),
    [
        ("tencent", "TENCENT_SEARCH_API_KEY"),
        ("bocha", "BOCHA_API_KEY"),
        ("deepseek", "DEEPSEEK_API_KEY"),
    ],
)
def test_missing_keys_name_the_env_variable(provider, needle) -> None:
    with pytest.raises(ValueError, match=needle):
        create_web_provider(provider, env={})


def test_web_search_tool_renders_provider_deeplinks() -> None:
    provider = _StubProvider(
        "tencent",
        results=[
            WebSearchResult(
                title="Result",
                url="https://example.test/doc",
                summary="Summary",
                metadata={"deeplinks": [{"title": "Part 2", "url": "https://example.test/doc/2"}]},
            )
        ],
    )
    tool = web_search_module.make_web_search_tool(provider)

    text = tool.execute(query="q")[0]["text"]

    assert "Link: Part 2 — https://example.test/doc/2" in text


# ── Tencent TC3-HMAC-SHA256 (SecretId + SecretKey) ─────────────


def test_tencent_tc3_signing_and_request(monkeypatch) -> None:
    monkeypatch.setattr(web.time, "time", lambda: 1551113065)
    recorder = _Recorder({"Response": {"Pages": [json.dumps({"title": "T", "url": "https://t.test", "passage": "S"})]}})
    monkeypatch.setattr(web.urllib.request, "urlopen", recorder)
    provider = create_web_provider(
        "tencent",
        secret_id="AKIDtest",
        secret_key="secretkey",
        session_token="session-token",
        max_retries=0,
    )

    response = provider.search_response("q")

    request, _ = recorder.requests[0]
    assert request.full_url == "https://wsa.tencentcloudapi.com/"
    assert request.get_method() == "POST"
    assert _header(request, "Authorization") == (
        "TC3-HMAC-SHA256 Credential=AKIDtest/2019-02-25/wsa/tc3_request, "
        "SignedHeaders=content-type;host, Signature=a04654c0cf6e7fd2eb59ade64724784ca60439ffbc0f2abe0f52bcfc86bf9851"
    )
    assert _header(request, "Content-Type") == "application/json; charset=utf-8"
    assert _header(request, "Host") == "wsa.tencentcloudapi.com"
    assert _header(request, "X-TC-Action") == "SearchPro"
    assert _header(request, "X-TC-Version") == "2025-05-08"
    assert _header(request, "X-TC-Timestamp") == "1551113065"
    assert _header(request, "X-TC-Token") == "session-token"
    assert _body(request) == {"Query": "q", "Cnt": 10}
    assert response.results[0].title == "T"


def test_create_web_provider_tencent_resolves_secret_credentials_from_env() -> None:
    provider = create_web_provider(
        "tencent",
        env={"TENCENTCLOUD_SECRET_ID": "env-id", "TENCENTCLOUD_SECRET_KEY": "env-key"},
    )
    assert isinstance(provider, web.TencentWebProvider)
    assert provider.base_url == "https://wsa.tencentcloudapi.com"
    assert provider._auth_mode == "tc3"

    service = create_web_provider(
        "tencent",
        env={
            "TENCENT_SEARCH_API_KEY": "service-key",
            "TENCENTCLOUD_SECRET_ID": "env-id",
            "TENCENTCLOUD_SECRET_KEY": "env-key",
        },
    )
    assert service.base_url == "https://api.wsa.cloud.tencent.com"
    assert service._auth_mode == "api_key"

    with pytest.raises(ValueError, match="missing TENCENTCLOUD_SECRET_KEY"):
        create_web_provider("tencent", env={"TENCENTCLOUD_SECRET_ID": "only-id"})


def test_search_provider_from_env_accepts_generic_cliver_secret_pair() -> None:
    provider = web.search_provider_from_env(
        {
            "CLIVER_SEARCH_PROVIDER": "tencent",
            "CLIVER_SEARCH_SECRET_ID": "cliver-id",
            "CLIVER_SEARCH_SECRET_KEY": "cliver-key",
        }
    )
    assert isinstance(provider, web.TencentWebProvider)
    assert provider._auth_mode == "tc3"
    assert provider.base_url == "https://wsa.tencentcloudapi.com"
