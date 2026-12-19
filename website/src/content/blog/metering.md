---
title: "Meter the whole run, not one call"
description: "usage_total and run_id meter a logical run; request_id pinpoints one model call. Collect inference events, print the table, and stop at an application budget."
pubDate: 2026-12-19
tags:
  - Observability
  - AgentCore
  - Testing
issue: 12
draft: false
author: Lin Gao
series: Field Notes
---

A tool-using agent run is not one model call. The first call asks for a tool, the agent runs it,
and the second call answers with the result. If you meter only the response that comes back, you
miss the call that asked for the tool. The same run also has two different ids: one `run_id` for
the logical run, and one `request_id` per model call.

`response.usage` keeps its old meaning — the final call. `response.usage_total` sums every call
in the run. Inference events let you see the same numbers as they happen.

## The collector

Inference events are emitted by the provider. A synchronous or async handler attached to the
binding receives `inference.started`, `inference.completed`, and the other lifecycle events:

```python title="metering.py" file="samples/blog/metering/metering.py" region="meter"
```

Each `inference.completed` event carries that call's usage in `data["usage"]`; the meter adds it
to a running total. Each `inference.started` event is the place to enforce an application
budget: if the total has already crossed the limit, raising stops the run before the next
request leaves the process.

The handler is application code and runs inside the run's deadline. Keep it small, and do not
make it block the loop. A handler exception is not swallowed — raising `BudgetExceeded` aborts
the call, exactly like any other handler exception.

## The run

The sample scripts two model calls: one asks for a tool, the next answers, each with fixed usage.
The scripted provider emits real `InferenceEvent` objects around its responses; real protocol
providers do the same thing on the wire.

```python title="metering.py" file="samples/blog/metering/metering.py" region="agent"
```

With a real provider the handler goes on the binding, which builds the provider:

```python
meter = Meter(budget_tokens=5_000)
binding = ModelBinding.llm(model="...", api_key="...", base_url="...", on_event=meter)
agent = AgentCore(ModelBindings(llm=binding), builtin_tools=[lookup_order])
```

When you supply `provider=` yourself, pass `on_event=` to that provider's constructor instead.
`AgentCore`'s own `on_event=` is the tool-event surface; inference events stay on the provider.

## The table

```python title="metering.py" file="samples/blog/metering/metering.py" region="run"
```

Running the sample prints one row per completed model call:

```text
run_id: order-run-1
request_id  event                  input  output  running
req-1       inference.completed     120      18      138
req-2       inference.completed     200      35      373
final call: input=200 output=35 total=235
run total:  input=320 output=53 total=373
```

Both events carry `run_id=order-run-1`, while `request_id` changes from `req-1` to `req-2`. The
length of the run is three things at once: two model calls, two request ids, one run id. The
scripted provider uses sequential request ids for readable output; real providers generate a
UUID per call.

The difference between `final call` and `run total` is the point of the post: 235 tokens for the
final answer, 373 for the run. The test pins both, and checks that the sum of the
`inference.completed` payloads equals `response.usage_total`:

```python title="test_metering.py" file="samples/blog/metering/test_metering.py" region="totals"
```

## Stop at the budget

The second run in the sample sets `budget_tokens=100`. The first call completes and costs 138
tokens; the next `inference.started` sees that the budget is already crossed and raises
`BudgetExceeded`. Only one request was sent:

```text
stopped before the next model call: budget exhausted: 138 >= 100 tokens
spent: 138 tokens across 1 completed call(s)
requests sent: 1
```

```python title="test_metering.py" file="samples/blog/metering/test_metering.py" region="budget"
```

This is a guard, not a hard limiter. The call that crosses the budget has already been paid for;
the guard stops the *next* one. If you need a strict ceiling, reserve tokens before the call or
use a smaller budget than your real limit. `cliver-core` has no rate limiter or token budget —
the policy belongs to your application.

## Run it

```bash
cd samples && uv run pytest blog/metering -q
```

```text
2 passed, 1 skipped in 0.05s
```

The skipped test is the live check. With `DEEPSEEK_API_KEY` set (and the live gate on), the same
tool prompt runs through a real provider with `on_event=Meter`:

```bash
CLIVER_LIVE_VERIFICATION=1 uv run pytest blog/metering -q
```

```text
3 passed in 1.56s
```

Streaming runs have no response object, so there is no `usage_total` to read at the end; the
`inference.completed` events still carry usage per call, and the terminal trace chunk carries the
`run_id`. Meter from the events when you stream. See
[Event Correlation](../../core-concepts/concurrency/#event-correlation-run_id) for the id
contract across chat, stream, skills, and pipelines.

## In the CLI

The `cliver` CLI streams the assistant's text to stdout and reports tool activity on stderr; it
does not print a token table. Metering stays in the application that embeds `AgentCore`, using
the same binding `on_event` seam and `response.usage_total`. The CLI reads the same model
bindings from its JSON configuration, so the model and provider are already set up there:

```bash
pip install cliver
cliver --config ./cliver.json "Use lookup_order to check order A-1042."
```

The CLI decides what to show; the core decides what it is allowed to meter. Keep the meter on the
logical run, and the final call stops being the only number you see.
