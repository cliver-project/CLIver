# One agent, three models: failover that stays sticky

Ordered LLM bindings: a retryable provider failure moves to the next model, and the rest of the
run stays on the model that worked.

## Run it

From this repository:

```bash
uv run python samples/blog/failover/failover.py
```

The scripted providers make the run deterministic; they are a sample harness, not a public mock
library. The same `ModelBindings(llm=[...])` list works with real providers.

```text
answer: Beijing: 22 C, sunny
attempts: {'primary': 1, 'secondary': 1, 'tertiary': 2}
models: ['tertiary-model', 'tertiary-model']
```

The primary and secondary each see one retryable failure. The tertiary answers the tool call and
then the final turn, so it sees two requests, and the trace shows the run stayed on it.

## Test (no key, no network)

From `samples/`:

```bash
uv run pytest blog/failover -q
```

Five deterministic tests:

- retryable failures move forward and stay on the working binding for the rest of the run;
- a non-retryable error does not try a fallback;
- a stream may switch before the first chunk;
- a stream that has already emitted a chunk raises instead of replaying output;
- a new `chat()` run starts at the primary again.

The last point is the boundary: stickiness is per run, not a global circuit breaker. Every new
`chat()` or `stream()` begins with the first binding.
