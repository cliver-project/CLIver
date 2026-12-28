# Trace the loop, not just the answer

`AgentRunTrace` is a compact per-run record of the Re-Act loop: iterations, advertised tools and
skills, tool calls, skill activation, model attempts, usage, and status. `response.trace` returns
it for `chat()`; the terminal streaming chunk carries it on `chunk.trace`.

## Run it

From this repository:

```bash
uv run python samples/blog/run_trace/run_trace.py
```

```text
run_id: order-trace-1
answer: Order A-1042 shipped, arriving Friday.
iterations: 4
  [0] active_skill=- tools=3 calls=FindSkills
  [1] active_skill=- tools=3 calls=ActivateSkill
  [2] active_skill=order-lookup tools=1 calls=lookup_order
  [3] active_skill=order-lookup tools=1 calls=-
late: lookup_order first called at iteration 2; 2 iteration(s) and 210 token(s) before (advertised before call: True; tool was available but called late)
skill: order-lookup activated at iteration 1 allowed=lookup_order
```

The scripted provider spends two rounds discovering and activating a skill even though
`lookup_order` was advertised from iteration 0. `diagnose_late_tool_call` reads the trace and
reports the delay and the tokens spent before the first call.

## Test (no key, no network)

From `samples/`:

```bash
uv run pytest blog/run_trace -q
```

```text
1 passed
```

The test pins the trace shape: initial advertised tools and skills, skill activation on
iteration 1, the narrowed tool set after activation, the three recorded tool calls, the total
usage, and the late-call diagnosis.
