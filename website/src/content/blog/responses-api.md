---
title: "The Responses API, without the sessions"
description: "CLIver now speaks the OpenAI Responses API as a stateless protocol: typed output items, tool-loop round-trips, opt-in hosted tools, and four live-verified provider presets."
pubDate: 2027-01-02
tags:
  - AgentCore
  - Providers
  - Tools
issue: 15
draft: false
author: Lin Gao
series: Field Notes
---

Chat Completions is a turn-shaped API: one flat `choices[0].message` back, reasoning and
hosted tool details flattened away, state left to the client. The Responses API is shaped for
agent loops — typed output items (`reasoning`, `message`, `function_call`,
`web_search_call`), semantic streaming events, and optional server-side state and hosted
tools.

`cliver-core` now speaks it as a third wire protocol, `responses`, alongside `openai` and
`anthropic`. We took the stateless, function-tool-first subset: `store: false`, full history
on every request, no `previous_response_id`, no background responses, and hosted tools only
when you explicitly opt in.

## One provider, no new loop

The new provider is a dedicated protocol class, not a branch inside the OpenAI Chat
Completions provider. A small scripted transport keeps the example deterministic:

```python title="responses_api.py" file="samples/blog/responses_api/responses_api.py" region="agent"
```

The request is explicit about being stateless:

- system messages map to top-level `instructions`;
- other canonical messages map to `input` items (`input_text` / `input_image` content parts);
- CLIver `CLIverTool` definitions map to flat Responses function tools;
- configured `hosted_tools` are appended to the same `tools` array;
- `store: false` is always sent, and `previous_response_id`, `conversation`, and `background`
  are rejected.

The provider builds a `CLIverMessage` with the complete native turn preserved on
`message.native["output"]`, and the streaming path ends with the same native wrapper. That is
what lets the next request replay the conversation without flattening it.

## Typed items survive the tool loop

The first scripted response returns a `reasoning` item and a `function_call` for `echo`. The
agent executes `echo`, appends the tool result, and sends a second request: the prior reasoning
and function-call items go back untouched beside a `function_call_output` with the matching
`call_id`.

```python title="responses_api.py" file="samples/blog/responses_api/responses_api.py" region="run"
```

```text
request 1 store: False
request 1 instructions: You are a careful demo assistant.
request 1 tools: ['echo', 'web_search']
request 2 replayed: ['reasoning', 'function_call', 'function_call_output']
iteration 0 tool calls: ['call_1']
iteration 1 hosted tools: ['web_search_call']
answer: Echoed hello.
```

The second scripted response also returns a `web_search_call` item. Because it came from a
provider-hosted tool, CLIver did not execute or permission-check it; it shows up in
`message.hosted_tool_calls` and as the item type in
`response.trace.iterations[1].hosted_tool_calls`.

## Hosted tools are explicit opt-ins

Provider-hosted tools (`web_search`, `code_interpreter`, hosted MCP, …) live outside CLIver's
tool registry, `tool_filter`, skill `allowed-tools`, permission callback, `ExecutionPolicy`,
and System One selection. You declare the provider's raw descriptor on the binding, preset, or
config:

```python
from cliver_core import presets

llm = presets.qwen_responses(hosted_tools=[{"type": "web_search"}])
```

Each descriptor needs a non-empty `type`; `type: "function"` is rejected because client
function tools must remain `CLIverTool` definitions. A raw per-call `tools` option is rejected
for the same reason. Returned hosted items are exposed on:

- `response.message.hosted_tool_calls` (full items)
- `response.message.native["output"]` (complete native output)
- `AgentRunTrace.iterations[].hosted_tool_calls` (compact item types, chat and streaming)
- `request_info["hosted_tools"]` (configured descriptors, non-streaming)

## Providers differ, so the presets are live-verified

Four Responses presets ship with checked endpoints and default models:

| Preset | Endpoint | Default model |
|---|---|---|
| `deepseek_responses()` | `https://api.deepseek.com` | `deepseek-v4-flash` |
| `glm_responses()` | `https://open.bigmodel.cn/api/v1` | `glm-5.4` |
| `minimax_responses()` | `https://api.minimaxi.com/v1` | `MiniMax-M4` |
| `qwen_responses()` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen3.8-flash` |

We live-verified chat, streaming, function-tool loops, and hosted web search on all four.
Differences are real:

- DeepSeek Responses is stateless; its `deepseek-v4-pro` takes hosted `web_search`, while
  `deepseek-v4-flash` uses `deepseek_web_search`.
- Qwen's `qwen-plus` failed the Responses tool round-trip; `qwen3.8-flash` and newer models
  work.
- GLM-5.3 streaming occasionally missed the final `response.completed`; `glm-5.4` was reliable.
- Some providers silently ignore unsupported fields, so hosted-tool support is documented as
  model/provider-specific, not universal.

Any other compatible endpoint works with `protocol="responses"` and an explicit `base_url`;
without an exact brand hit there is no guessed default endpoint.

## Streaming and structured output

The streaming path translates semantic Responses events (`response.output_text.delta`,
reasoning deltas, function-call item/argument events, and `output_text.done` /
`output_item.done` fallbacks) into the usual `CLIverMessageChunk` stream and terminal native
turn. `chat_structured()` maps to Responses `text.format` (`json_object` or strict
`json_schema`).

The sample's offline tests pin the round-trip and the streaming translation:

```python title="test_responses_api.py" file="samples/blog/responses_api/test_responses_api.py" region="roundtrip"
```

```bash
cd samples && uv run pytest blog/responses_api -q
```

```text
2 passed in 0.48s
```

## In the CLI

The CLI exposes the protocol directly:

```bash
uv run cliver --provider deepseek --protocol responses --model deepseek-v4-flash --yes "Reply with exactly: ok"
```

`CLIVER_PROTOCOL=responses` and `--protocol responses` work with `--provider openai`, the four
brands above, or `--base-url` for any compatible endpoint. Hosted tools are configured under
`models.llm[].hosted_tools` in `config.json`. As with `AgentRunTrace`, hosted-tool items are an
application-side surface; the one-shot CLI does not print them.

Next: [Providers & Presets](../../configuration/providers/#responses-protocol) documents the
protocol, presets, and hosted-tool configuration, and [AgentCore API](../../api/) covers the
trace fields.
