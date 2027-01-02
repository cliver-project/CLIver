"""Official ``openai`` package transport for the Responses protocol.

Pure I/O pipe: the provider-prepared Responses body is passed through the
SDK's ``responses.create`` / ``responses.stream`` and the SDK's parsed
payloads are returned as plain dicts.  The stream ends with a reserved
terminal event carrying the SDK-aggregated final response:

    {"__cliver_final_response__": <final response wire dict>}
"""

from __future__ import annotations

import inspect
import json
from typing import Any, AsyncIterator

import httpx2
from openai import AsyncOpenAI, Timeout


def _wire_dict(obj: Any) -> dict[str, Any]:
    """Best-effort dict dump without Pydantic union serialization warnings."""
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        try:
            return dump(warnings=False)
        except Exception:  # pragma: no cover - non-Pydantic objects
            pass
    return obj if isinstance(obj, dict) else {}


_CALL_PASSTHROUGH = frozenset({"extra_headers", "extra_query", "extra_body"})
_REQUEST_PARAMS = frozenset(inspect.signature(AsyncOpenAI(api_key="x").responses.create).parameters) - _CALL_PASSTHROUGH


def _split_body(body: dict) -> tuple[dict, dict | None]:
    """Split a Responses wire body into (typed kwargs, extra_body|None)."""
    kwargs = {k: v for k, v in body.items() if k in _REQUEST_PARAMS}
    extra = {k: v for k, v in body.items() if k not in _REQUEST_PARAMS}
    return kwargs, (extra or None)


def _call_kwargs(body: dict) -> dict[str, Any]:
    kwargs, extra = _split_body(body)
    if extra is not None:
        kwargs["extra_body"] = extra
    return kwargs


class OpenAIResponsesSDK:
    """BrandSDK over the official ``openai`` SDK's Responses resource."""

    supported_protocols = ["responses"]
    label = "openai-responses-sdk"

    def __init__(self, client: AsyncOpenAI):
        self._client = client

    @classmethod
    def create(
        cls,
        *,
        api_key: str,
        base_url: str,
        protocol: str = "responses",
        user_agent: str | None = None,
        use_bearer_auth: bool = False,
        timeout: float | None = None,
        max_retries: int | None = None,
        max_connections: int | None = None,
        max_keepalive_connections: int | None = None,
        keepalive_expiry: float | None = None,
    ) -> "OpenAIResponsesSDK":
        headers = {"User-Agent": user_agent} if user_agent else {}
        client_options: dict[str, object] = {}
        if timeout is not None:
            client_options["timeout"] = Timeout(timeout)
        if max_retries is not None:
            client_options["max_retries"] = max_retries
        pool = {
            key: value
            for key, value in {
                "max_connections": max_connections,
                "max_keepalive_connections": max_keepalive_connections,
                "keepalive_expiry": keepalive_expiry,
            }.items()
            if value is not None
        }
        if pool:
            client_options["http_client"] = httpx2.AsyncClient(limits=httpx2.Limits(**pool), follow_redirects=True)
        return cls(AsyncOpenAI(api_key=api_key, base_url=base_url, default_headers=headers, **client_options))

    async def chat(self, body: dict) -> dict:
        response = await self._client.responses.create(**_call_kwargs(body))
        return _wire_dict(response)

    async def stream(self, body: dict) -> AsyncIterator[dict]:
        body = dict(body)
        body.pop("stream", None)
        async with self._client.responses.stream(**_call_kwargs(body)) as sdk_stream:
            async for event in sdk_stream:
                yield _wire_dict(event)
            final = await sdk_stream.get_final_response()
        yield {"__cliver_final_response__": _wire_dict(final)}

    async def post(
        self,
        path: str,
        body: dict,
        *,
        files: dict | None = None,
        binary: bool = False,
        headers: dict | None = None,
    ) -> Any:
        options: dict[str, Any] = {}
        if files is not None:
            options["headers"] = {"Content-Type": "multipart/form-data"}
        if headers:
            options["headers"] = {**options.get("headers", {}), **headers}
        raw = await self._client.post(path, cast_to=bytes, body=body or None, files=files, options=options)
        if binary:
            return raw
        return json.loads(raw) if raw else {}

    async def close(self) -> None:
        await self._client.close()
