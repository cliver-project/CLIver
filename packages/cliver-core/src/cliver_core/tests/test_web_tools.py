"""Web search/fetch API providers and the WebSearch / WebFetch tools."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request

import pytest

import cliver_core.tools.web_fetch as web_fetch_module
import cliver_core.tools.web_search as web_search_module
import cliver_core.web as web
from cliver_core.web import (
    WebFetchResult,
    WebProvider,
    WebProviderError,
    WebSearchResult,
    create_web_provider,
    fetch_provider_from_env,
    search_provider_from_env,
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


def _body(request: urllib.request.Request):
    return json.loads(request.data.decode("utf-8")) if request.data else None


def _header(request: urllib.request.Request, name: str) -> str | None:
    headers = {key.lower(): value for key, value in request.header_items()}
    return headers.get(name.lower())


# ── Provider factory and environment resolution ────────────────


def test_create_web_provider_resolves_conventional_env_keys():
    provider = create_web_provider("deepseek", env={"DEEPSEEK_API_KEY": "dummy-key"})

    assert isinstance(provider, web.DeepSeekWebProvider)
    assert provider.base_url == "https://api.deepseek.com"
    assert "dummy-key" not in repr(provider)


def test_create_web_provider_reports_missing_key_and_capability_errors():
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        create_web_provider("deepseek", env={})
    with pytest.raises(ValueError, match="unknown web provider"):
        create_web_provider("nope", api_key="dummy")
    with pytest.raises(ValueError, match="does not support fetch"):
        create_web_provider("brave", api_key="dummy", capability="fetch")
    with pytest.raises(ValueError, match="timeout"):
        create_web_provider("deepseek", api_key="dummy", timeout=0)


def test_env_provider_resolution():
    assert search_provider_from_env({}) is None
    assert fetch_provider_from_env({}) is None

    search = search_provider_from_env(
        {
            "CLIVER_SEARCH_PROVIDER": "deepseek",
            "DEEPSEEK_API_KEY": "dummy-key",
            "CLIVER_SEARCH_TIMEOUT": "12.5",
        }
    )
    assert isinstance(search, web.DeepSeekWebProvider)
    assert search.timeout == 12.5

    fetch = fetch_provider_from_env(
        {
            "CLIVER_FETCH_PROVIDER": "tavily",
            "CLIVER_FETCH_API_KEY": "dummy-key",
        }
    )
    assert isinstance(fetch, web.TavilyWebProvider)

    with pytest.raises(ValueError, match="does not support fetch"):
        fetch_provider_from_env({"CLIVER_FETCH_PROVIDER": "serper", "SERPER_API_KEY": "dummy"})
    with pytest.raises(ValueError, match="CLIVER_SEARCH_TIMEOUT"):
        search_provider_from_env(
            {
                "CLIVER_SEARCH_PROVIDER": "deepseek",
                "DEEPSEEK_API_KEY": "dummy",
                "CLIVER_SEARCH_TIMEOUT": "bad",
            }
        )


# ── DeepSeek Search & Fetch ────────────────────────────────────


def test_deepseek_search_request_and_response(monkeypatch):
    recorder = _Recorder(
        {
            "results": [
                {
                    "rerank_score": 2.4,
                    "title": "示例文档",
                    "url": "https://example.test/doc",
                    "snippet": "短摘要",
                    "summary": "长摘要内容",
                    "content": "页面正文",
                    "site_name": "Example",
                    "date": "2026-06-01T00:00:00+00:00",
                    "authority": 3,
                }
            ]
        }
    )
    monkeypatch.setattr(web.urllib.request, "urlopen", recorder)
    provider = create_web_provider("deepseek", api_key="dummy-key", base_url="https://api.deepseek.com/v1")

    results = provider.search("上渡 变电站", count=5, need_content=True, localization="1.2.3.4")

    request, timeout = recorder.requests[0]
    assert request.full_url == "https://api.deepseek.com/v1/tools/search"
    assert request.get_method() == "POST"
    assert _header(request, "Authorization") == "Bearer dummy-key"
    assert _body(request) == {
        "query": "上渡 变电站",
        "count": 5,
        "need_content": True,
        "localization": "1.2.3.4",
    }
    assert timeout == 30.0
    item = {
        "rerank_score": 2.4,
        "title": "示例文档",
        "url": "https://example.test/doc",
        "snippet": "短摘要",
        "summary": "长摘要内容",
        "content": "页面正文",
        "site_name": "Example",
        "date": "2026-06-01T00:00:00+00:00",
        "authority": 3,
    }
    assert results == [
        WebSearchResult(
            title="示例文档",
            url="https://example.test/doc",
            snippet="短摘要",
            summary="长摘要内容",
            content="页面正文",
            site_name="Example",
            date="2026-06-01T00:00:00+00:00",
            score=2.4,
            published_at="2026-06-01T00:00:00+00:00",
            source="Example",
            metadata={"authority": 3, "raw": item},
        )
    ]


def test_deepseek_fetch_request_and_response(monkeypatch):
    recorder = _Recorder({"title": "Example article", "content": "# Example article\n\n正文"})
    monkeypatch.setattr(web.urllib.request, "urlopen", recorder)
    provider = create_web_provider("deepseek", api_key="dummy-key")

    page = provider.fetch("https://example.test/article")

    request, _ = recorder.requests[0]
    assert request.full_url == "https://api.deepseek.com/v1/tools/fetch"
    assert _body(request) == {"url": "https://example.test/article"}
    assert page == WebFetchResult(
        url="https://example.test/article",
        title="Example article",
        content="# Example article\n\n正文",
    )


def test_tavily_search_and_extract(monkeypatch):
    recorder = _Recorder(
        {
            "results": [
                {
                    "title": "Result",
                    "url": "https://example.test/r",
                    "content": "Tavily snippet",
                    "raw_content": "raw body",
                    "score": 0.9,
                }
            ]
        },
        {"results": [{"url": "https://example.test/r", "raw_content": "# Page\n\nmarkdown"}]},
    )
    monkeypatch.setattr(web.urllib.request, "urlopen", recorder)
    provider = create_web_provider("tavily", api_key="dummy-key")

    results = provider.search("query", count=3, need_content=True)
    page = provider.fetch("https://example.test/r")

    request, _ = recorder.requests[0]
    assert request.full_url == "https://api.tavily.com/search"
    assert _header(request, "Authorization") == "Bearer dummy-key"
    assert _body(request)["max_results"] == 3
    assert _body(request)["include_raw_content"] is True
    assert results[0].title == "Result"
    assert results[0].snippet == "Tavily snippet"
    assert results[0].content == "raw body"

    fetch_request, _ = recorder.requests[1]
    assert fetch_request.full_url == "https://api.tavily.com/extract"
    assert page.content == "# Page\n\nmarkdown"


def test_brave_serper_and_bocha_search_parsing(monkeypatch):
    recorder = _Recorder(
        {
            "web": {
                "results": [
                    {
                        "title": "Brave result",
                        "url": "https://brave.test/item",
                        "description": "brave snippet",
                    }
                ]
            }
        },
        {
            "organic": [
                {
                    "title": "Serper result",
                    "link": "https://serper.test/item",
                    "snippet": "serper snippet",
                }
            ]
        },
        {
            "code": 200,
            "data": {
                "webPages": {
                    "value": [
                        {
                            "name": "Bocha result",
                            "url": "https://bocha.test/item",
                            "snippet": "bocha snippet",
                            "summary": "bocha summary",
                            "siteName": "Bocha",
                        }
                    ]
                }
            },
        },
    )
    monkeypatch.setattr(web.urllib.request, "urlopen", recorder)

    brave = create_web_provider("brave", api_key="dummy-key").search("hello world", count=2)
    serper = create_web_provider("serper", api_key="dummy-key").search("hello world", count=2)
    bocha = create_web_provider("bocha", api_key="dummy-key").search("hello world", count=2)

    brave_request, _ = recorder.requests[0]
    assert "/res/v1/web/search?" in brave_request.full_url
    assert "q=hello+world" in brave_request.full_url
    assert _header(brave_request, "X-Subscription-Token") == "dummy-key"
    assert brave[0].title == "Brave result"
    assert brave[0].summary == "brave snippet"

    serper_request, _ = recorder.requests[1]
    assert serper_request.full_url == "https://google.serper.dev/search"
    assert _header(serper_request, "X-API-KEY") == "dummy-key"
    assert _body(serper_request) == {"q": "hello world", "num": 2}
    assert serper[0].url == "https://serper.test/item"

    bocha_request, _ = recorder.requests[2]
    assert bocha_request.full_url == "https://api.bocha.cn/v1/web-search"
    assert _header(bocha_request, "Authorization") == "Bearer dummy-key"
    assert bocha[0].title == "Bocha result"
    assert bocha[0].summary == "bocha summary"
    assert bocha[0].site_name == "Bocha"


def test_fetch_env_falls_back_to_search_provider():
    provider = fetch_provider_from_env({"CLIVER_SEARCH_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "dummy-key"})
    assert isinstance(provider, web.DeepSeekWebProvider)

    overridden = fetch_provider_from_env(
        {
            "CLIVER_SEARCH_PROVIDER": "deepseek",
            "CLIVER_SEARCH_API_KEY": "dummy-key",
            "CLIVER_SEARCH_BASE_URL": "https://search-proxy.test",
            "CLIVER_SEARCH_TIMEOUT": "9",
            "CLIVER_FETCH_TIMEOUT": "4",
        }
    )
    assert isinstance(overridden, web.DeepSeekWebProvider)
    assert overridden.base_url == "https://search-proxy.test"
    assert overridden.timeout == 4.0

    from_search = fetch_provider_from_env(
        {
            "CLIVER_SEARCH_PROVIDER": "deepseek",
            "CLIVER_SEARCH_API_KEY": "dummy-key",
            "CLIVER_SEARCH_BASE_URL": "https://search-proxy.test",
            "CLIVER_SEARCH_TIMEOUT": "7",
        }
    )
    assert from_search is not None
    assert from_search.base_url == "https://search-proxy.test"
    assert from_search.timeout == 7.0

    explicit = fetch_provider_from_env(
        {
            "CLIVER_SEARCH_PROVIDER": "deepseek",
            "DEEPSEEK_API_KEY": "dummy-key",
            "CLIVER_FETCH_PROVIDER": "tavily",
            "TAVILY_API_KEY": "dummy-key",
        }
    )
    assert isinstance(explicit, web.TavilyWebProvider)

    assert fetch_provider_from_env({"CLIVER_SEARCH_PROVIDER": "brave", "BRAVE_API_KEY": "dummy"}) is None


def test_provider_errors_do_not_expose_the_api_key(monkeypatch):
    secret = "super-secret-dummy-key"
    error_body = io.BytesIO(b'{"error": {"message": "invalid api key"}}')

    def fake_urlopen(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, error_body)

    monkeypatch.setattr(web.urllib.request, "urlopen", fake_urlopen)
    provider = create_web_provider("deepseek", api_key=secret)

    with pytest.raises(WebProviderError) as excinfo:
        provider.search("query")

    message = str(excinfo.value)
    assert "401" in message
    assert "invalid api key" in message
    assert secret not in message


def test_provider_network_error_and_invalid_json(monkeypatch):
    def reset_urlopen(request, timeout=None):
        raise urllib.error.URLError("Connection reset by peer")

    monkeypatch.setattr(web.urllib.request, "urlopen", reset_urlopen)
    provider = create_web_provider("deepseek", api_key="dummy", max_retries=0)
    with pytest.raises(WebProviderError, match="could not reach"):
        provider.search("query")

    class _BadResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"not json"

    monkeypatch.setattr(web.urllib.request, "urlopen", lambda request, timeout=None: _BadResponse())
    with pytest.raises(WebProviderError, match="invalid JSON"):
        provider.search("query")


# ── WebSearch tool ─────────────────────────────────────────────


class _StubProvider(WebProvider):
    name = "stub"
    max_count = 5
    supports_fetch = True

    def __init__(self, *, results=None, page=None, search_error=None, fetch_error=None) -> None:
        super().__init__("dummy")
        self.results = list(results or [])
        self.page = page
        self.search_error = search_error
        self.fetch_error = fetch_error
        self.search_calls: list[dict] = []
        self.fetch_calls: list[str] = []

    def search(self, query, *, count=10, need_content=False, ori_question=None, localization=None):
        self.search_calls.append({"query": query, "count": count, "need_content": need_content})
        if self.search_error is not None:
            raise self.search_error
        return self.results

    def fetch(self, url):
        self.fetch_calls.append(url)
        if self.fetch_error is not None:
            raise self.fetch_error
        return self.page


def test_web_search_tool_formats_results_and_validates_arguments():
    provider = _StubProvider(
        results=[
            WebSearchResult(
                title="结果一",
                url="https://example.test/1",
                snippet="短摘要",
                summary="长摘要",
                content="正文内容",
                site_name="Example",
                date="2026-01-01",
            ),
            WebSearchResult(title="结果二", url="https://example.test/2", snippet="只有短摘要"),
        ]
    )
    tool = web_search_module.make_web_search_tool(provider)

    result = tool.execute(query="  测试查询  ", count="2", need_content=True)

    assert "error" not in result[0]
    text = result[0]["text"]
    assert 'Web search results for "测试查询" (2):' in text
    assert "1. 结果一" in text
    assert "URL: https://example.test/1" in text
    assert "Source: Example | 2026-01-01" in text
    assert "长摘要" in text
    assert "正文内容" in text
    assert "2. 结果二" in text
    assert "只有短摘要" in text
    assert provider.search_calls == [{"query": "测试查询", "count": 2, "need_content": True}]

    assert "error" in tool.execute(query="", count=1)[0]
    assert "count must be" in tool.execute(query="ok", count="0")[0]["error"]
    assert "count must be" in tool.execute(query="ok", count="abc")[0]["error"]
    assert "count must be" in tool.execute(query="ok", count=51)[0]["error"]


def test_web_search_tool_caps_count_to_provider_and_reports_errors():
    empty = _StubProvider(results=[])
    empty_tool = web_search_module.make_web_search_tool(empty)
    no_results = empty_tool.execute(query="nothing")
    assert "No web results found for: nothing" in no_results[0]["text"]

    limited = _StubProvider(results=[])
    limited_tool = web_search_module.make_web_search_tool(limited)
    limited_tool.execute(query="q", count=50)
    assert limited.search_calls[-1]["count"] == 5

    failed_provider = _StubProvider(search_error=WebProviderError("deepseek: HTTP 429 - rate limited"))
    failed_tool = web_search_module.make_web_search_tool(failed_provider)
    failed = failed_tool.execute(query="q")
    assert "error" in failed[0]
    assert "HTTP 429" in failed[0]["error"]


def test_make_web_search_tool_with_env_provider_and_unconfigured(monkeypatch):
    provider = _StubProvider(results=[WebSearchResult(title="T", url="https://u.test", snippet="S")])
    monkeypatch.setattr(web_search_module, "search_provider_from_env", lambda: provider)

    result = web_search_module.make_web_search_tool().execute(query="hello")
    assert "T" in result[0]["text"]
    assert "https://u.test" in result[0]["text"]

    monkeypatch.setattr(web_search_module, "search_provider_from_env", lambda: None)
    missing = web_search_module.make_web_search_tool().execute(query="hello")
    assert "WebSearch is not configured" in missing[0]["error"]

    built = web_search_module.make_web_search_tool()
    assert built.name == "WebSearch"
    assert built.safety == "safe"

    def broken():
        raise ValueError("bad provider")

    monkeypatch.setattr(web_search_module, "search_provider_from_env", broken)
    config_error = web_search_module.make_web_search_tool().execute(query="hello")
    assert "configuration error" in config_error[0]["error"]


# ── WebFetch fallback ──────────────────────────────────────────


def test_web_fetch_uses_direct_fetch_when_it_succeeds(monkeypatch):
    provider = _StubProvider(page=WebFetchResult(url="https://example.test", title="T", content="body"))
    monkeypatch.setattr(web_fetch_module, "_fetch_direct", lambda url: ("text", "direct content"))
    tool = web_fetch_module.make_web_fetch_tool(provider)

    result = tool.execute(url="https://example.test/page")

    assert "direct content" in result[0]["text"]
    assert provider.fetch_calls == []


def test_web_fetch_falls_back_to_fetch_api_on_connection_reset(monkeypatch):
    provider = _StubProvider(
        page=WebFetchResult(url="https://example.test/page", title="标题", content="# 标题\n\n获取的正文")
    )

    def reset(url):
        raise urllib.error.URLError(OSError("Connection reset by peer"))

    monkeypatch.setattr(web_fetch_module, "_fetch_direct", reset)
    tool = web_fetch_module.make_web_fetch_tool(provider)

    result = tool.execute(url="https://example.test/page")

    assert "error" not in result[0]
    text = result[0]["text"]
    assert "URL: https://example.test/page" in text
    assert "# 标题" in text
    assert "获取的正文" in text
    assert provider.fetch_calls == ["https://example.test/page"]


def test_web_fetch_fallback_saves_to_file_and_reports_double_failure(monkeypatch, tmp_path):
    provider = _StubProvider(
        page=WebFetchResult(url="https://example.test/page", title="Page", content="# Page\n\ncontent")
    )
    monkeypatch.setattr(web_fetch_module, "_fetch_direct", lambda url: (_ for _ in ()).throw(OSError("timed out")))
    tool = web_fetch_module.make_web_fetch_tool(provider)

    target = tmp_path / "page.md"
    saved = tool.execute(url="https://example.test/page", save_to_file=str(target))
    assert "Saved to:" in saved[0]["text"]
    assert target.read_text(encoding="utf-8").startswith("# Page")

    failing = _StubProvider(fetch_error=WebProviderError("deepseek: HTTP 404 - page unavailable"))
    failing_tool = web_fetch_module.make_web_fetch_tool(failing)
    result = failing_tool.execute(url="https://example.test/page")
    error = result[0]["error"]
    assert "Error fetching URL: timed out" in error
    assert "fetch API fallback failed" in error
    assert "HTTP 404" in error


def test_web_fetch_without_fallback_preserves_direct_error_and_invalid_url(monkeypatch):
    def reset(url):
        raise urllib.error.URLError(OSError("Connection reset by peer"))

    monkeypatch.setattr(web_fetch_module, "_fetch_direct", reset)
    monkeypatch.setattr(web_fetch_module, "fetch_provider_from_env", lambda: None)

    result = web_fetch_module.web_fetch.execute(url="https://example.test/page")
    assert "Could not reach URL: https://example.test/page" in result[0]["error"]
    assert "Connection reset by peer" in result[0]["error"]

    invalid = web_fetch_module.web_fetch.execute(url="ftp://example.test/file")
    assert "must start with http:// or https://" in invalid[0]["error"]


def test_web_fetch_reports_env_fallback_configuration_error(monkeypatch):
    monkeypatch.setattr(web_fetch_module, "_fetch_direct", lambda url: (_ for _ in ()).throw(OSError("boom")))

    def broken():
        raise ValueError("web provider 'brave' does not support fetch")

    monkeypatch.setattr(web_fetch_module, "fetch_provider_from_env", broken)

    result = web_fetch_module.web_fetch.execute(url="https://example.test/page")
    assert "Error fetching URL: boom" in result[0]["error"]
    assert "fallback configuration error" in result[0]["error"]
