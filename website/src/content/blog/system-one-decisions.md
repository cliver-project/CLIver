---
title: "Let the decision model narrow the run"
description: "System One can choose MCP servers, filter tools, and trim skills before the main model runs — with thresholds, hard constraints, fail-open fallbacks, and a trace of each decision."
pubDate: 2027-01-02
tags:
  - System One
  - AgentCore
  - MCP
issue: 14
draft: false
author: Lin Gao
series: Field Notes
---

A large tool catalogue is paid for on every turn: in prompt tokens, in attention, and in the
chance that the main model picks the wrong tool. Skills and MCP servers add another axis — a
run may only need one of four servers, or two of six skills.

A System One decision model is cheap enough to answer that question before the main model gets
the request. The new core flag wires it into `AgentCore` as one automatic pipeline: choose MCP
servers, filter tools, then trim the skill catalogue. It is opt-in, thresholded, fail-open, and
recorded in `AgentRunTrace`.

## One flag, three stages

Mount a `system_one` binding on `ModelBindings`, set `use_system_one=True`, and optionally tune
the policy:

```python title="system_one.py" file="samples/blog/system_one/system_one.py" region="agent"
```

The pipeline runs once per `chat()`, `stream()`, or `run_skill()` preparation, in order:

1. **MCP servers** — rank eligible servers from their name and tool descriptions, then keep
   only the selected servers' tools. `mcp_servers=` remains the hard allowlist.
2. **Tools** — rank local, extra, and selected MCP tools after `tool_filter` and a pinned
   skill's `allowed-tools` have already applied. Skill-control tools (`FindSkills`,
   `ActivateSkill`, `ReadSkillFile`) are appended afterward.
3. **Skills** — rank the prompt skill catalogue when skill dispatch is on.

The policy in the sample keeps the default `min_*` thresholds (3 MCP servers, 10 tools, 5
skills) and lowers only `top_k_mcp_servers`, `top_k_tools`, and `top_k_skills` to make the
narrowing visible in the output.

## A deterministic decision model

The sample uses a scripted stand-in for a real System One provider. A real deployment mounts
`presets.bailian_system_one(...)`, `presets.typesafe_system_one()`, or a local `laya` provider;
the decision model only needs to answer typed `Choice` and `Noul` questions:

```python title="system_one.py" file="samples/blog/system_one/system_one.py" region="decision"
```

The sample's score map ranks `docs` highest among four MCP servers, picks
`mcp__docs__search`, `mcp__docs__read_page`, and `mcp__docs__find_endpoint` among tools, and
keeps `api-docs` and `error-lookup` among six skills. Because the scripted binding is an HTTP
style binding, the close read runs too, so three stages make six decision calls: a wide pass and
a close read per stage. With local `laya`, the close read defaults off and each stage makes one
call.

## What the main model sees

The sample inventory has four MCP servers (docs, billing, calendar, weather), two local tools,
and six skills. The docs server alone carries ten tools, so after server selection the tool pool
is 12 candidates — above the default tool threshold of 10. Running the sample prints the
decisions and the main model's narrowed view:

```python title="system_one.py" file="samples/blog/system_one/system_one.py" region="run"
```

```text
answer: Rate limits are covered in the API docs.
decision calls: 6
mcp_servers: selected 4 -> docs
tools: selected 12 -> mcp__docs__search, mcp__docs__read_page, mcp__docs__find_endpoint
skills: selected 6 -> api-docs, error-lookup
main model tools: mcp__docs__search, mcp__docs__read_page, mcp__docs__find_endpoint, FindSkills, ActivateSkill
main model skills: api-docs, error-lookup
```

Every decision is also on `response.trace.decisions`, with the stage, outcome, candidate count,
selected names, and a reason for a skip or fallback. That turns “why did the model not see this
tool?” into a lookup instead of a guess.

## Thresholds, constraints, and failures

The pipeline is deliberately conservative at the edges:

- **Default thresholds skip small runs.** `min_mcp_servers=3`, `min_tools=10`, and
  `min_skills=5` mean a run with 2 servers, 3 skills, and 5 tools makes no decision-model calls;
  each stage is traced as `skipped`, and every candidate passes through unchanged. Override the
  thresholds in `SystemOnePolicy` when you want selection on smaller pools.
- **Hard constraints run first and are never widened.** `mcp_servers`, `tool_filter`, and a
  pinned skill's `allowed-tools` define the candidate set; an excluded tool cannot return. An
  explicit `candidate_selector`, `tool_selector`, or `skill_selector` keeps ownership of its
  surface.
- **Every stage fails open.** A provider error, timeout, or malformed answer keeps that stage's
  candidates, later stages still run, and the agent loop continues. Results preserve the input
  order and are always a subset of the input.

## Tests

The offline sample tests pin all three behaviors — narrowing, threshold skipping, and
fail-open:

```python title="test_system_one.py" file="samples/blog/system_one/test_system_one.py" region="selection"
```

```bash
cd samples && uv run pytest blog/system_one -q
```

```text
3 passed in 0.08s
```

The other two tests assert that a 2-server / 3-skill / 4-tool inventory makes zero decision
calls, and that a failing decision model leaves every server, tool, and skill intact.

## In the CLI

`CLIVER_SELECTOR=on` mounts the same automatic policy in the `cliver` CLI. The defaults are the
same 3 servers / 10 tools / 5 skills, and `CLIVER_SELECTOR_MIN_SERVERS`,
`CLIVER_SELECTOR_MIN_TOOLS`, `CLIVER_SELECTOR_MIN_SKILLS`, and the `TOP_K_*` variables override
them (or use the `selector` section in `config.json`):

```bash
export CLIVER_SELECTOR=on
export CLIVER_SELECTOR_MIN_TOOLS=5
uv run cliver --yes "Find every TODO comment under src and list the file paths."
```

The switch alone warns and stays off when no System One model is configured. `cliver --help`
lists the variables. As with `AgentRunTrace`, the decision records are an application-side
surface on `response.trace`; the one-shot CLI does not print them.

Next: [System One](../../core-concepts/system-one/#automatic-decisions-in-agentcore) documents
the full `SystemOnePolicy` and stage contract, and [Run trace](../../api/#run-trace) covers the
trace object that carries `decisions`.
