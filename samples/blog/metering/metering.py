"""Meter a whole agent run: one run_id, one request_id per model call, summed usage.

Run it:

    python samples/blog/metering/metering.py
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence

from cliver_core import (
    AgentCore,
    CLIverMessage,
    CLIverMessageChunk,
    ModelBinding,
    ModelBindings,
    ToolCall,
    UsageInfo,
)
from cliver_core.events import EventHandler, InferenceEvent, InferenceEventType, dispatch_event
from cliver_core.provider import CLIverRequest, CLIverResponse, Provider
from cliver_core.tool import tool


# region: tool
@tool(name="lookup_order", description="Look up the status of an order by id.")
def lookup_order(order_id: str) -> str:
    return f"{order_id}: shipped, arriving Friday"


# endregion: tool


# region: meter
class BudgetExceeded(RuntimeError):
    """Raised before a model call that would exceed the meter's token budget."""


class Meter:
    """Collect inference events and sum usage across the run."""

    def __init__(self, *, budget_tokens: int | None = None) -> None:
        self.events: list[InferenceEvent] = []
        self.budget_tokens = budget_tokens
        self.total_tokens = 0

    def __call__(self, event: InferenceEvent) -> None:
        self.events.append(event)
        if event.event is InferenceEventType.STARTED:
            if self.budget_tokens is not None and self.total_tokens >= self.budget_tokens:
                raise BudgetExceeded(f"budget exhausted: {self.total_tokens} >= {self.budget_tokens} tokens")
        elif event.event is InferenceEventType.COMPLETED:
            usage = (event.data or {}).get("usage")
            if usage:
                self.total_tokens += UsageInfo.model_validate(usage).total_tokens

    @property
    def completed(self) -> list[InferenceEvent]:
        return [event for event in self.events if event.event is InferenceEventType.COMPLETED]


# endregion: meter


# region: provider
class ScriptedProvider(Provider):
    """Emit real inference events around scripted responses."""

    protocol = "openai"
    brand = "scripted"

    def __init__(
        self,
        responses: Sequence[CLIverResponse],
        *,
        on_event: EventHandler | None = None,
    ) -> None:
        super().__init__(api_key="", base_url="")
        self._responses = list(responses)
        self.on_event = on_event
        self.requests: list[CLIverRequest] = []

    async def chat(self, request: CLIverRequest) -> CLIverResponse:
        request_id = f"req-{len(self.requests) + 1}"
        await dispatch_event(
            self.on_event,
            InferenceEvent(
                event=InferenceEventType.STARTED,
                model=request.model,
                provider=self.brand,
                request_id=request_id,
                run_id=request.run_id,
                data={"message_count": len(request.messages), "tool_count": len(request.tools or [])},
            ),
        )
        self.requests.append(request)
        if not self._responses:
            raise AssertionError("scripted provider ran out of responses")
        response = self._responses.pop(0)
        await dispatch_event(
            self.on_event,
            InferenceEvent(
                event=InferenceEventType.COMPLETED,
                model=request.model,
                provider=self.brand,
                request_id=request_id,
                run_id=request.run_id,
                data={
                    "total_latency_ms": 0.0,
                    "usage": response.usage.model_dump() if response.usage else None,
                },
            ),
        )
        return response

    async def stream(self, request: CLIverRequest) -> AsyncIterator[CLIverMessageChunk]:
        raise AssertionError("stream() is not used in this sample")


# endregion: provider


# region: agent
PROMPT = "Use lookup_order to check order A-1042, then summarize the status in one sentence."


def make_provider(meter: Meter) -> ScriptedProvider:
    return ScriptedProvider(
        [
            CLIverResponse(
                message=CLIverMessage(
                    role="assistant",
                    content=None,
                    tool_calls=[ToolCall(id="call-1", name="lookup_order", args={"order_id": "A-1042"})],
                ),
                usage=UsageInfo(input_tokens=120, output_tokens=18),
            ),
            CLIverResponse(
                message=CLIverMessage(
                    role="assistant",
                    content="Order A-1042 shipped, arriving Friday.",
                ),
                usage=UsageInfo(input_tokens=200, output_tokens=35),
            ),
        ],
        on_event=meter,
    )


def build_agent(provider: Provider) -> AgentCore:
    return AgentCore(
        ModelBindings(llm=ModelBinding.llm(model="scripted-model", provider=provider)),
        builtin_tools=[lookup_order],
    )


# endregion: agent


# region: run
async def run(*, budget_tokens: int | None = None) -> None:
    meter = Meter(budget_tokens=budget_tokens)
    provider = make_provider(meter)
    agent = build_agent(provider)
    run_id = "budget-run-1" if budget_tokens is not None else "order-run-1"
    try:
        try:
            response = await agent.chat(PROMPT, run_id=run_id)
        except BudgetExceeded as exc:
            print(f"stopped before the next model call: {exc}")
            print(f"spent: {meter.total_tokens} tokens across {len(meter.completed)} completed call(s)")
            print(f"requests sent: {len(provider.requests)}")
            return

        print(f"run_id: {response.run_id}")
        print("request_id  event                  input  output  running")
        running = 0
        for event in meter.completed:
            usage = UsageInfo.model_validate(event.data["usage"])
            running += usage.total_tokens
            print(
                f"{event.request_id:<10}  {event.event.value:<20}  "
                f"{usage.input_tokens:>5}  {usage.output_tokens:>6}  {running:>7}"
            )
        final = response.usage
        total = response.usage_total
        assert final is not None and total is not None
        print(f"final call: input={final.input_tokens} output={final.output_tokens} total={final.total_tokens}")
        print(f"run total:  input={total.input_tokens} output={total.output_tokens} total={total.total_tokens}")
    finally:
        await agent.aclose()


# endregion: run


async def main() -> None:
    await run()
    print()
    await run(budget_tokens=100)


if __name__ == "__main__":
    asyncio.run(main())
