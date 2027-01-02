"""OpenAI Responses API provider (stateless; function tools + explicit hosted tools).

The Responses protocol is its own wire shape: requests carry ``input`` items
and optional top-level ``instructions``, output is a list of typed output
items, and streaming uses semantic SSE events.  This provider maps CLIver's
canonical messages/tools onto that shape without adopting server-side
conversation state (``store: false``, full history every request).  Provider-
hosted tools are opt-in raw Responses descriptors configured on the binding or
provider; they are sent alongside CLIver function tools but remain outside
CLIver's tool registry and permission/execution policy.
"""

from __future__ import annotations

import copy
import logging
import time
from collections.abc import Mapping, Sequence
from typing import Any, AsyncIterator
from uuid import uuid4

from cliver_core.client_options import ClientOptions, resolve_client_options
from cliver_core.errors import ProviderError
from cliver_core.events import EventHandler, InferenceEvent, InferenceEventType, dispatch_event
from cliver_core.messages import CLIverMessage, CLIverMessageChunk, ToolCallChunk, UsageInfo
from cliver_core.provider import CLIverRequest, CLIverResponse, Provider
from cliver_core.provider.transport import BrandSDK
from cliver_core.provider.transports import resolve_brand_sdk
from cliver_core.tool import CLIverTool

logger = logging.getLogger(__name__)


def normalize_hosted_tools(
    hosted_tools: Sequence[Mapping[str, Any]] | None,
) -> tuple[dict[str, Any], ...]:
    """Validate raw Responses hosted-tool descriptors and return a tuple of copies.

    ``type`` must be a non-empty string; ``function`` is rejected because
    CLIver function tools must stay ``CLIverTool`` definitions so permissions
    and execution policy apply.  Other provider-specific descriptors pass
    through unchanged.
    """
    if hosted_tools is None:
        return ()
    if isinstance(hosted_tools, (str, bytes)) or not isinstance(hosted_tools, Sequence):
        raise ValueError("hosted_tools must be a list/tuple of tool descriptor objects")
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(hosted_tools):
        if not isinstance(item, Mapping):
            raise ValueError(f"hosted_tools[{index}] must be an object")
        tool = copy.deepcopy(dict(item))
        tool_type = tool.get("type")
        if not isinstance(tool_type, str) or not tool_type.strip():
            raise ValueError(f"hosted_tools[{index}] needs a non-empty 'type'")
        if tool_type == "function":
            raise ValueError(
                f"hosted_tools[{index}] type 'function' is not allowed; "
                "define client function tools with CLIverTool instead."
            )
        normalized.append(tool)
    return tuple(normalized)


def _plain_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            text = block.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "\n".join(parts)


def _responses_message_text(item: dict[str, Any]) -> str:
    content = item.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") in ("output_text", "input_text", "text"):
            text = block.get("text")
            if text:
                parts.append(str(text))
        elif block.get("type") == "refusal":
            refusal = block.get("refusal")
            if refusal:
                parts.append(str(refusal))
    return "\n".join(parts)


class OpenAIResponsesProvider(Provider):
    """Stateless provider for the OpenAI Responses API protocol."""

    protocol = "responses"
    brand = "openai"
    default_base_url = "https://api.openai.com/v1"
    supports_client_options = True
    supports_hosted_tools = True
    _standard_media_fallback = False

    def __init__(
        self,
        api_key: str,
        base_url: str,
        user_agent: str | None = None,
        *,
        logger: "logging.Logger | None" = None,
        on_event: EventHandler | None = None,
        transport: BrandSDK | None = None,
        client: ClientOptions | None = None,
        client_timeout: float | None = None,
        client_max_retries: int | None = None,
        wire_shape: str | None = None,
        hosted_tools: Sequence[Mapping[str, Any]] | None = None,
    ):
        options = resolve_client_options(
            client,
            user_agent=user_agent,
            timeout=client_timeout,
            max_retries=client_max_retries,
        )
        super().__init__(api_key, base_url, logger=logger, wire_shape=wire_shape, client=options)
        self.user_agent = options.user_agent
        self.on_event = on_event
        self.hosted_tools = normalize_hosted_tools(hosted_tools)
        self.transport: BrandSDK = transport or resolve_brand_sdk(
            self.protocol,
            api_key=api_key,
            base_url=base_url,
            brand=self.provider_name(),
            user_agent=options.user_agent,
            timeout=options.timeout,
            max_retries=options.max_retries,
            max_connections=options.max_connections,
            max_keepalive_connections=options.max_keepalive_connections,
            keepalive_expiry=options.keepalive_expiry,
        )

    async def close(self) -> None:
        await self.transport.close()
        await super().close()

    # ── Conversion ──────────────────────────────────────────

    def tool_to_native(self, tool: CLIverTool) -> dict:
        """Responses function tools are flat (no nested ``function`` object)."""
        return {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        }

    def filter_options(self, options: dict[str, Any]) -> dict[str, Any]:
        """Keep stateless, function-only Responses options; translate legacy names."""
        filtered = dict(options)
        for key in ("previous_response_id", "conversation"):
            if filtered.pop(key, None) is not None:
                raise ValueError(
                    f"Responses provider is stateless: '{key}' is not supported; send full history instead."
                )
        if filtered.pop("background", None):
            raise ValueError("Responses provider does not support background responses.")
        if filtered.pop("store", False):
            raise ValueError("Responses provider is stateless: store=True is not supported.")
        if "tools" in filtered:
            raise ValueError(
                "Responses hosted tools must be configured with hosted_tools=[...] on the binding or provider, "
                "not passed as a per-call option; use CLIverTool for client function tools."
            )
        legacy_value = filtered.pop("max_completion_tokens", None)
        if legacy_value is None:
            legacy_value = filtered.pop("max_tokens", None)
        else:
            filtered.pop("max_tokens", None)
        if legacy_value is not None:
            filtered.setdefault("max_output_tokens", legacy_value)
        if "response_format" in filtered:
            response_format = filtered.pop("response_format")
            text = dict(filtered.get("text") or {})
            if "format" not in text and response_format is not None:
                text["format"] = self._text_format_from_response_format(response_format)
            if text:
                filtered["text"] = text
        return filtered

    @staticmethod
    def _text_format_from_response_format(response_format: Any) -> Any:
        if not isinstance(response_format, dict):
            return copy.deepcopy(response_format)
        if response_format.get("type") != "json_schema":
            return copy.deepcopy(response_format)
        nested = response_format.get("json_schema")
        if not isinstance(nested, dict):
            return copy.deepcopy(response_format)
        result: dict[str, Any] = {
            "type": "json_schema",
            "name": nested.get("name") or "structured_response",
            "schema": nested.get("schema") or {},
            "strict": nested.get("strict", True),
        }
        if nested.get("description") is not None:
            result["description"] = nested["description"]
        return result

    def _message_items(self, message: CLIverMessage) -> list[dict[str, Any]]:
        if (
            message.native_protocol == "responses"
            and isinstance(message.native, dict)
            and message.role == "assistant"
            and isinstance(message.native.get("output"), list)
        ):
            return copy.deepcopy(message.native["output"])
        raw = message.to_native("responses")
        if isinstance(raw, dict) and isinstance(raw.get("items"), list):
            return copy.deepcopy(raw["items"])
        return [copy.deepcopy(raw)]

    def _messages_to_input(self, messages: list[CLIverMessage]) -> tuple[str | None, list[dict[str, Any]]]:
        instructions: list[str] = []
        items: list[dict[str, Any]] = []
        for message in messages:
            if message.role == "system":
                text = _plain_text(message.content)
                if text:
                    instructions.append(text)
                continue
            items.extend(self._message_items(message))
        return ("\n\n".join(instructions) if instructions else None), items

    def _build_body(
        self,
        messages: list[CLIverMessage],
        native_tools: list[dict] | None,
        model: str,
        options: dict[str, Any],
    ) -> dict[str, Any]:
        instructions, items = self._messages_to_input(messages)
        body: dict[str, Any] = {
            **options,
            "model": model,
            "input": items,
            "store": False,
        }
        if instructions is not None and "instructions" not in body:
            body["instructions"] = instructions
        tools_payload = list(native_tools or [])
        tools_payload.extend(copy.deepcopy(self.hosted_tools))
        if tools_payload:
            body["tools"] = tools_payload
        return body

    def _assistant_native(self, data: dict[str, Any]) -> dict[str, Any]:
        return {
            "role": "assistant",
            "output": copy.deepcopy(data.get("output") or []),
            "response_id": data.get("id"),
            "status": data.get("status"),
        }

    def _response_from_native(self, data: dict[str, Any]) -> CLIverResponse:
        return CLIverResponse(
            message=CLIverMessage.from_native(self._assistant_native(data), "responses"),
            usage=self._usage_from_raw(data.get("usage")),
        )

    @staticmethod
    def _usage_from_raw(raw_usage: dict[str, Any] | None) -> UsageInfo | None:
        if not raw_usage:
            return None
        input_tokens = raw_usage.get("input_tokens")
        output_tokens = raw_usage.get("output_tokens")
        return UsageInfo(
            input_tokens=(input_tokens if input_tokens is not None else raw_usage.get("prompt_tokens")) or 0,
            output_tokens=(output_tokens if output_tokens is not None else raw_usage.get("completion_tokens")) or 0,
        )

    # ── API Calls ───────────────────────────────────────────

    async def chat(self, request: CLIverRequest) -> CLIverResponse:
        options = self.filter_options(request.options)
        tools = request.tools or []
        messages = request.messages

        request_id = str(uuid4())
        start = time.monotonic()
        await self._emit(
            InferenceEvent(
                event=InferenceEventType.STARTED,
                model=request.model,
                provider=self.protocol,
                request_id=request_id,
                run_id=request.run_id,
                data={"message_count": len(messages), "tool_count": len(tools)},
            )
        )

        native_tools = [self.tool_to_native(t) for t in tools] if tools else None
        body = self._build_body(messages, native_tools, request.model, options)
        try:
            data = await self._transport_chat(body)
        except ProviderError as exc:
            await self._emit(
                InferenceEvent(
                    event=InferenceEventType.ERROR,
                    model=request.model,
                    provider=self.protocol,
                    request_id=request_id,
                    run_id=request.run_id,
                    data={"error": str(exc), "retryable": exc.retryable},
                )
            )
            raise

        usage = self._usage_from_raw(data.get("usage"))
        await self._emit(
            InferenceEvent(
                event=InferenceEventType.COMPLETED,
                model=request.model,
                provider=self.protocol,
                request_id=request_id,
                run_id=request.run_id,
                data={
                    "total_latency_ms": (time.monotonic() - start) * 1000,
                    "usage": usage.model_dump() if usage else None,
                },
            )
        )

        response = self._response_from_native(data)
        response.request_info = {
            "model": request.model,
            "provider": self.provider_name(),
            "options": options,
            "system_prompt": next((m.content for m in messages if m.role == "system"), None),
            "messages": [
                m.model_dump(exclude={"native", "native_protocol", "trace"}, exclude_none=True) for m in messages
            ],
            "tools": [t.model_dump(exclude={"execute", "execute_async"}) for t in tools],
            "hosted_tools": copy.deepcopy(list(self.hosted_tools)),
        }
        return self.on_response(response)

    async def stream(self, request: CLIverRequest) -> AsyncIterator[CLIverMessageChunk]:
        options = self.filter_options(request.options)
        tools = request.tools or []
        messages = request.messages

        request_id = str(uuid4())
        start = time.monotonic()
        first_token_emitted = False

        await self._emit(
            InferenceEvent(
                event=InferenceEventType.STARTED,
                model=request.model,
                provider=self.protocol,
                request_id=request_id,
                run_id=request.run_id,
                data={"message_count": len(messages), "tool_count": len(tools)},
            )
        )

        native_tools = [self.tool_to_native(t) for t in tools] if tools else None
        body = self._build_body(messages, native_tools, request.model, options)
        saw_final = False
        completed_usage: UsageInfo | None = None
        saw_text_delta = False
        saw_text_done = False
        try:
            async for event in self._transport_stream(body):
                if "__cliver_final_response__" in event:
                    payload = event["__cliver_final_response__"]
                    saw_final = True
                    completed_usage = self._usage_from_raw(payload.get("usage"))
                    yield self.on_chunk(
                        CLIverMessageChunk(
                            native=self._assistant_native(payload),
                            usage=completed_usage,
                        )
                    )
                    continue
                event_type = event.get("type")
                content: str | None = None
                vendor_ext: dict[str, str] = {}
                tool_call_chunks: list[ToolCallChunk] | None = None
                if event_type == "response.output_text.delta":
                    delta = event.get("delta") or ""
                    if delta:
                        content = delta
                        saw_text_delta = True
                elif event_type in ("response.reasoning_text.delta", "response.reasoning_summary_text.delta"):
                    delta = event.get("delta") or event.get("text") or ""
                    if delta:
                        vendor_ext["reasoning_content"] = delta
                elif event_type == "response.function_call_arguments.delta":
                    delta = event.get("delta") or ""
                    if delta:
                        tool_call_chunks = [ToolCallChunk(index=int(event.get("output_index") or 0), args_delta=delta)]
                elif event_type == "response.output_item.added":
                    item = event.get("item") or {}
                    if isinstance(item, dict) and item.get("type") == "function_call":
                        name = item.get("name") or "?"
                        call_id = item.get("call_id") or item.get("id") or "?"
                        await self._emit(
                            InferenceEvent(
                                event=InferenceEventType.TOOL_CALL,
                                model=request.model,
                                provider=self.protocol,
                                request_id=request_id,
                                run_id=request.run_id,
                                data={"tool_name": name, "tool_call_id": call_id},
                            )
                        )
                        tool_call_chunks = [
                            ToolCallChunk(
                                index=int(event.get("output_index") or 0),
                                id=item.get("id") or item.get("call_id"),
                                name=name,
                            )
                        ]
                elif event_type == "response.output_text.done":
                    if not saw_text_delta and not saw_text_done:
                        text = event.get("text") or ""
                        if text:
                            content = text
                            saw_text_done = True
                elif event_type == "response.output_item.done":
                    item = event.get("item") or {}
                    if (
                        isinstance(item, dict)
                        and item.get("type") == "message"
                        and not saw_text_delta
                        and not saw_text_done
                    ):
                        text = _responses_message_text(item)
                        if text:
                            content = text
                            saw_text_done = True

                if content or vendor_ext or tool_call_chunks:
                    if not first_token_emitted:
                        first_token_emitted = True
                        await self._emit(
                            InferenceEvent(
                                event=InferenceEventType.FIRST_TOKEN,
                                model=request.model,
                                provider=self.protocol,
                                request_id=request_id,
                                run_id=request.run_id,
                                data={"latency_ms": (time.monotonic() - start) * 1000},
                            )
                        )
                    yield self.on_chunk(
                        CLIverMessageChunk(
                            content=content,
                            tool_call_chunks=tool_call_chunks,
                            vendor_ext=vendor_ext,
                        )
                    )

            if not saw_final:
                raise RuntimeError(
                    f"{getattr(self.transport, 'label', 'transport')} stream ended "
                    "without the terminal __cliver_final_response__ event"
                )
        except Exception as e:
            data: dict[str, Any] = {"error": str(e)}
            if isinstance(e, ProviderError):
                data["retryable"] = e.retryable
            await self._emit(
                InferenceEvent(
                    event=InferenceEventType.ERROR,
                    model=request.model,
                    provider=self.protocol,
                    request_id=request_id,
                    run_id=request.run_id,
                    data=data,
                )
            )
            raise

        await self._emit(
            InferenceEvent(
                event=InferenceEventType.COMPLETED,
                model=request.model,
                provider=self.protocol,
                request_id=request_id,
                run_id=request.run_id,
                data={
                    "total_latency_ms": (time.monotonic() - start) * 1000,
                    "usage": completed_usage.model_dump() if completed_usage else None,
                },
            )
        )

    async def _emit(self, event: InferenceEvent) -> None:
        await dispatch_event(self.on_event, event)
