---
title: "One agent, three models: failover that stays sticky"
description: "Ordered LLM bindings move to the next model on retryable failures — and the run stays on the one that worked. The contract, the boundary, and the offline tests."
pubDate: 2026-12-11
tags:
  - Reliability
  - AgentCore
  - Testing
issue: 11
draft: false
author: Lin Gao
series: Field Notes
---

One model is a dependency. A 429 or a timeout is not a reason to fail the whole run — but
switching models badly is worse than not switching at all. Two failure modes matter: bouncing
back to a broken primary on every loop iteration, and replaying a stream after half the answer
has already reached the user.

An ordered binding list handles both. Give `ModelBindings.llm` a list, and `AgentCore` tries
the models in order on retryable provider failures. Once one works, the rest of that run stays
on it.

## The list is the policy

The first element is the primary; the others are fallbacks. `bindings.llm` is still the primary
as a single handle, so existing code does not change. The full ordered group is available from
`get_all("llm")`.

```python title="failover.py" file="samples/blog/failover/failover.py" region="bindings"
```

The same shape works for every purpose that takes a binding list, not just chat: image, video,
tts, asr, embed, rerank, and System One all use the same ordered fallback rule. Failover never
crosses purposes — an image fallback is never used for chat.

## A deterministic demo

Real rate limits are hard to reproduce on demand, so the sample scripts three providers. The
first raises a retryable `ProviderError`, the second raises another, and the third answers the
tool call and then the final turn:

```python title="failover.py" file="samples/blog/failover/failover.py" region="run"
```

The provider class in `samples/blog/failover/failover.py` replays those outcomes and records
every request. Running the sample prints:

```text
answer: Beijing: 22 C, sunny
attempts: {'primary': 1, 'secondary': 1, 'tertiary': 2}
models: ['tertiary-model', 'tertiary-model']
```

The first model call tries `primary`, gets a retryable failure, tries `secondary`, gets another,
and lands on `tertiary`. `tertiary` asks for the weather tool; the agent runs it and starts the
next loop iteration. This time the active binding is still `tertiary` — the trace shows
`tertiary-model` twice. `primary` and `secondary` are not retried.

That is what “sticky” means here: sticky **for the rest of the run**.

## Stickiness has a boundary

Every new `chat()` or `stream()` run starts at the primary again. The selector is not a global
circuit breaker and it does not remember failures across runs:

```python title="test_failover.py" file="samples/blog/failover/test_failover.py" region="new-run"
```

The first run falls over to `backup`; the second run asks `primary` again and takes its answer.
That is deliberate. A short outage should not pin every future request to the fallback, and the
core does not guess when the primary has recovered.

## Retryable is a contract, not a guess

`ProviderError.retryable` is the classification the loop uses. Rate limits, timeouts, connection
failures, and 5xx responses are retryable; a 400 or an authentication failure is not. A
non-retryable error is raised immediately, and no fallback is called:

```python title="test_failover.py" file="samples/blog/failover/test_failover.py" region="non-retryable"
```

When every binding fails, the last error is raised. The core has no global circuit breaker or
rate limiter; concurrent runs fail independently. If a primary is persistently overloaded, that
is an application-level routing decision, not something a fallback list should hide.

One detail worth knowing: the SDK clients may retry transient HTTP failures before the binding
layer ever sees a `ProviderError`. If you want failover to react on the first 429, configure the
binding's client with `max_retries=0`; otherwise the SDK gets its usual retry budget first.

## Streams switch only at the start

A stream can switch bindings only before it has emitted a chunk. Before the first chunk, a
retryable failure is still safe to retry elsewhere:

```python title="test_failover.py" file="samples/blog/failover/test_failover.py" region="stream-before"
```

After a chunk has reached the consumer, switching would replay output that the caller already
saw. The agent raises the provider error instead:

```python title="test_failover.py" file="samples/blog/failover/test_failover.py" region="stream-after"
```

The sample's tests pin both paths, plus the non-retryable and new-run cases. They run offline
and deterministically:

```bash
cd samples && uv run pytest blog/failover -q
```

```text
5 passed in 0.05s
```

## In the CLI

The `cliver` CLI reads the same ordered list from `models.llm` in its JSON configuration:

```json
{
  "models": {
    "llm": [
      {
        "model": "primary-model",
        "base_url": "https://primary.example.test/v1",
        "api_key_env": "PRIMARY_KEY"
      },
      {
        "model": "backup-model",
        "base_url": "https://backup.example.test/v1",
        "api_key_env": "BACKUP_KEY"
      }
    ]
  }
}
```

```bash
pip install cliver
cliver --config ./cliver.json "Summarize this incident report."
```

The first entry is the primary and the rest are same-purpose fallbacks. The CLI does not add a
circuit breaker on top; each one-shot prompt or REPL turn is a new run and starts at the primary.
See [Same-Purpose Failover](../../configuration/#same-purpose-failover) for the full binding
contract, including the media and typed capabilities.

A fallback list is not a load balancer. It is a small, explicit policy: if this model cannot take
the call right now, try the next one — and do not look back for the rest of the run.
