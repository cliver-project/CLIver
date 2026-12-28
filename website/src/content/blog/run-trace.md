---
title: "Trace the loop, not just the answer"
description: "AgentRunTrace records each iteration, the tools and skills the model saw, and every tool call — enough to diagnose a tool that was called too late."
pubDate: 2026-12-28
tags:
  - Observability
  - Skills
  - AgentCore
issue: 13
draft: false
author: Lin Gao
series: Field Notes
---

A finished answer tells you what the model said, not how the run got there. Did the model know
the tool on its first turn? Did it spend two rounds searching for a skill before noticing the tool
it already had? Did a tool call fail and get retried, or was it never advertised at all?

`AgentRunTrace` answers those questions from the application side. It is a compact, versioned
record attached to the result: `response.trace` for `chat()` and `run_skill()`, and
`chunk.trace` on the terminal chunk of a stream. The existing events and raw diagnostic trace are
still there; this is a new surface built for inspection rather than logging.

## A run that took the long way

The sample gives the agent one tool, `lookup_order`, and one skill that allows it:

```python title="run_trace.py" file="samples/blog/run_trace/run_trace.py" region="tool"
```

The scripted provider makes the model take the scenic route: first `FindSkills`, then
`ActivateSkill`, and only on the third turn `lookup_order`. A real provider can produce the same
trace; the script makes the timing deterministic:

```python title="run_trace.py" file="samples/blog/run_trace/run_trace.py" region="agent"
```

The skill's `allowed-tools: lookup_order` is not hiding the tool — `lookup_order` is advertised
from iteration 0. The model spends two iterations on skill discovery and activation before it
calls the tool.

## The diagnosis

`AgentRunTrace` correlates the loop at three levels:

- `iterations[]` — model, provider, latency, usage, `advertised_tools`, `advertised_skills`,
  `active_skill`, and the tool-call ids proposed on that turn;
- `tool_calls[]` — each call's `iteration`, args, status, duration, error, and a short result
  preview;
- `skills[]` — pinned vs activated skills, their allowed tools, activation iteration, and any
  bundled files read through `ReadSkillFile`.

A small application-side check turns that into a finding:

```python title="run_trace.py" file="samples/blog/run_trace/run_trace.py" region="diagnose"
```

It reads `tool_calls[].iteration` to find the first call, counts the iterations and tokens before
it, and checks `iterations[].advertised_tools` to see whether the model had the tool all along.
That last distinction matters: a late call when the tool was unavailable is a configuration or
selection issue; a late call when it was available is a prompt, skill, or model-policy issue.

The run prints the timeline and the finding:

```python title="run_trace.py" file="samples/blog/run_trace/run_trace.py" region="run"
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

The tool list shrinks from three tools to one after activation, and `active_skill` appears on
iterations 2 and 3. The finding reports the delay without deciding whether it is acceptable:
two setup rounds may be fine when the skill instructions are essential, and wasteful when the
tool was obvious from the start. The threshold belongs to the application.

## Reading the result

| Trace signal | Likely cause |
|---|---|
| Tool never in `advertised_tools` | Tool registration, `tool_filter`, `allowed-tools`, or selection/config issue |
| Tool appears only after earlier iterations | Skill gating or activation happened late; consider pinning the skill with `run_skill()` or tightening the catalogue |
| Tool advertised from the start, first call later | Prompt, tool description, or model policy delayed the call; skill-discovery overhead is visible in the preceding iterations |
| `tool_calls[].status` is `denied` or `error` | Permission or tool-argument failure; read `error` and `result_preview` |
| Repeated calls with the same name/args | A retry loop worth fixing in the prompt or tool |
| `status` is `max_iterations` | The model never reached a final answer |

`AgentRunTrace` stays compact on purpose: it does not include full prompts, message bodies, or
tool schemas. If you need to inspect the model's actual reasoning or answer text, the raw
diagnostic trace is still available as `response.message.trace` (and the `__llm_trace__` streaming
sentinel). `iterations[].attempts` also records model failover attempts, and `compacted` notes
when the context seam changed the history.

One boundary: a trace covers one agent run. If “rounds later” means several separate user turns,
each turn has its own trace and `run_id`; group them by a session id in your application. The
trace covers what happened inside the loop, not the conversation between runs.

## Tests and streaming

The sample's offline test pins the trace shape, the narrowed tools after activation, and the
diagnosis:

```python title="test_run_trace.py" file="samples/blog/run_trace/test_run_trace.py" region="diagnosis"
```

```bash
cd samples && uv run pytest blog/run_trace -q
```

```text
1 passed in 0.07s
```

For streaming, the same `AgentRunTrace` is on the terminal chunk's `trace` field, including
`usage_total`; the `__llm_trace__` sentinel and its JSON payload are unchanged.

## In the CLI

The `cliver` CLI runs the same `AgentCore` loop, but it does not print an `AgentRunTrace`; this
surface is for application code embedding the core. Tool events still reach the CLI's stderr,
and the core's `run_id` still correlates them. When your service or script needs to evaluate a
run after the fact, read `response.trace` (or the terminal stream chunk) instead of rebuilding
the story from logs.

Next: [Run trace](../../api/#run-trace) documents the full `AgentRunTrace` model and its fields.
