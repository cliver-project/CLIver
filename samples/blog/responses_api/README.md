# The Responses API, without the sessions

`cliver-core` now speaks the OpenAI Responses API as its own `responses` protocol: stateless
full-history requests (`store: false`), typed output items that round-trip across tool loops,
semantic SSE streaming, `text.format` structured output, and opt-in provider-hosted tools.

## Run it

From this repository:

```bash
uv run python samples/blog/responses_api/responses_api.py
```

The sample uses a deterministic Responses transport that replays a reasoning + `function_call`
turn, then a `web_search_call` + final message turn. The same `AgentCore` wiring works against
the live-verified Responses presets (`deepseek_responses`, `glm_responses`,
`minimax_responses`, `qwen_responses`).

```text
request 1 store: False
request 1 instructions: You are a careful demo assistant.
request 1 tools: ['echo', 'web_search']
request 2 replayed: ['reasoning', 'function_call', 'function_call_output']
iteration 0 tool calls: ['call_1']
iteration 1 hosted tools: ['web_search_call']
answer: Echoed hello.
```

## Test (no key, no network)

From `samples/`:

```bash
uv run pytest blog/responses_api -q
```

Two deterministic tests:

- the request uses `instructions`/`input`, flat function tools plus the configured hosted tool,
  and `store: false`; the second request replays the native reasoning/function_call items beside
  the `function_call_output`, and hosted tool items surface on the message and iteration trace;
- streaming translates `response.output_text.delta` events and carries the terminal native
  response.

## Install

```bash
pip install "cliver-core>=0.3.7"
```
