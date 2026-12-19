# Meter the whole run, not one call

A run can make several model calls: one asks for a tool, the next answers. `response.usage` is
the last call; `response.usage_total` is the whole run. Inference events carry one `request_id`
per model call and the run's shared `run_id`.

## Run it

From this repository:

```bash
uv run python samples/blog/metering/metering.py
```

```text
run_id: order-run-1
request_id  event                  input  output  running
req-1       inference.completed     120      18      138
req-2       inference.completed     200      35      373
final call: input=200 output=35 total=235
run total:  input=320 output=53 total=373

stopped before the next model call: budget exhausted: 138 >= 100 tokens
spent: 138 tokens across 1 completed call(s)
requests sent: 1
```

The scripted provider emits real `InferenceEvent` objects around its prepared responses; its
sequential `req-1` / `req-2` ids keep the demo output stable. Real providers generate a UUID per
call.

The second run shows the budget guard: `Meter(budget_tokens=100)` sees 138 tokens after the first
call and raises `BudgetExceeded` on the next `inference.started`, before that request is sent.
The guard is application code and lives in the event handler; `cliver-core` has no rate limiter
or token budget.

## Test (no key, no network)

From `samples/`:

```bash
uv run pytest blog/metering -q
```

Two deterministic tests:

- `usage_total` sums both calls (320 input + 53 output = 373 tokens), `usage` stays the final
  call, every event carries the caller's `run_id`, and the two calls have distinct `request_id`s;
- a 100-token budget stops before the second model call — one request is sent and the handler
  records the aborted `inference.started`.

## Live check

With `DEEPSEEK_API_KEY` set (the gate loads `~/.cliver/.env` too):

```bash
CLIVER_LIVE_VERIFICATION=1 uv run pytest blog/metering -q
```

The live check runs the same tool prompt through a real provider with `on_event=Meter` and
asserts that the event sum equals `response.usage_total`.
