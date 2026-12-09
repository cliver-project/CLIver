"""DashScope native text rerank — the nested input/parameters wire."""

from __future__ import annotations

import json

import httpx
import pytest

from cliver_core import presets
from cliver_core.provider import RerankItem
from cliver_core.provider.providers.dashscope import DashScopeProvider

_BASE = "https://dashscope.aliyuncs.com/api/v1"
_RERANK_PATH = "/services/rerank/text-rerank/text-rerank"
_QUERY = "法国的首都是哪里？"
_DOCUMENTS = ["巴黎是法国的首都。", "柏林是德国的首都。"]


def _provider(handler) -> DashScopeProvider:
    provider = DashScopeProvider(api_key="k", base_url=_BASE)
    provider._shared_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return provider


@pytest.mark.asyncio
async def test_native_rerank_body_and_response() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "output": {
                    "results": [
                        {"document": {"text": _DOCUMENTS[0]}, "index": 0, "relevance_score": 0.9448294355464201},
                        {"document": {"text": _DOCUMENTS[1]}, "index": 1, "relevance_score": 0.114594070705912},
                    ]
                },
                "usage": {"total_tokens": 36},
            },
        )

    provider = _provider(handler)
    try:
        items = await provider.rerank(query=_QUERY, documents=_DOCUMENTS, model="gte-rerank-v2", top_k=2)
    finally:
        await provider.close()

    assert seen["url"] == _BASE + _RERANK_PATH
    assert seen["body"] == {
        "model": "gte-rerank-v2",
        "input": {"query": _QUERY, "documents": _DOCUMENTS},
        "parameters": {"return_documents": True, "top_n": 2},
    }
    assert items == [
        RerankItem(index=0, relevance_score=0.9448294355464201, document=_DOCUMENTS[0]),
        RerankItem(index=1, relevance_score=0.114594070705912, document=_DOCUMENTS[1]),
    ]


@pytest.mark.asyncio
async def test_native_rerank_omits_top_n_and_fills_missing_documents() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert "top_n" not in body["parameters"]
        return httpx.Response(200, json={"output": {"results": [{"index": 1, "relevance_score": 0.5}]}})

    provider = _provider(handler)
    try:
        items = await provider.rerank(query=_QUERY, documents=_DOCUMENTS, model="gte-rerank-v2")
    finally:
        await provider.close()

    assert items == [RerankItem(index=1, relevance_score=0.5, document=_DOCUMENTS[1])]


@pytest.mark.asyncio
async def test_dashscope_rerank_preset_points_at_the_native_wire() -> None:
    binding = presets.dashscope_rerank(api_key="k")

    assert binding.model == "gte-rerank-v2"
    assert binding.provider_name == "dashscope"
    assert binding.protocol == "openai"
    assert binding.call_defaults()["path"] == _RERANK_PATH

    provider = binding.get_provider()
    try:
        assert isinstance(provider, DashScopeProvider)
        assert provider.base_url == _BASE
    finally:
        await binding.aclose()
