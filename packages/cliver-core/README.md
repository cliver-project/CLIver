# cliver-core

The embeddable agent core behind [CLIver](https://github.com/cliver-project/CLIver): an agent loop
with tool calling, per-purpose model bindings, media capabilities, and first-class MCP support.

No CLI, no database, no config files — you pass Python objects in and get messages back.

## Install

```bash
pip install cliver-core==0.3.7          # core library + MCP client (stdio / streamable HTTP)
pip install "cliver-core[local]==0.3.7" # + in-process local embed / rerank / System One models
```

`0.3.7` is the latest release of the 0.3 API series: the public API stays backward
compatible, and `0.3.x` patch releases contain bug fixes and backward-compatible additions.
Python 3.10–3.13. See
[Stability & Versioning](https://cliver-project.github.io/CLIver/getting-started/stability/).

## 0.3 highlights

- Ordered binding mounts with same-purpose retryable failover
- `run_id` correlation, `run_timeout` deadlines, and `arefresh_credentials()`
- `chat_structured()` with pydantic / JSON-Schema validation and retries
- Caller-supplied `context_compactor` (declarative plans) plus an opt-in `LlmCompactor`
- System One decision models and `SystemOneSelector`
- A streamable-HTTP MCP session pool (`session_pool_size`)
- DashScope, Qwen, and Qwen-Image chat/media brands
- Reference-media wire shapes (`wire_shape=`) validated before the request, with
  `MediaReferenceError` for unsupported references
- `AgentCore.open`, `bindings.preflight()`, and a framework-free ASGI lifespan helper
- A committed live verification suite (`make live-verify`)

## Quick start

```python
import asyncio

from cliver_core import AgentCore, ModelBinding, ModelBindings


async def main():
    bindings = ModelBindings(
        llm=ModelBinding.llm(
            model="deepseek-v4-flash",
            api_key="...",
            base_url="https://api.deepseek.com",
        )
    )
    async with AgentCore.open(bindings) as agent:
        response = await agent.chat("Summarize the agent loop in one sentence.")
        print(response.message.content)


asyncio.run(main())
```

Ready-made bindings for live-verified providers live in `cliver_core.presets`:

```python
from cliver_core import ModelBindings, presets

bindings = ModelBindings(llm=presets.deepseek(api_key="..."))
agent = AgentCore(bindings)  # if you construct directly, close with `await agent.aclose()`
```

## Tools

`cliver_core.tools` ships nine file, shell, todo, and web tools. Register them directly:

```python
from cliver_core.tools import discover_builtin_tools

agent = AgentCore(bindings, builtin_tools=discover_builtin_tools())
```

`WebSearch` is not a static builtin — build it once with
`cliver_core.tools.web_search.make_web_search_tool(provider)` or with a `providers=` registry
for explicit selection and optional retryable fallback. Search providers: `deepseek` (Search &
Fetch), `tavily` (Search & Extract), `bocha` (Web Search), `tencent` (Yuanbao Search / WSA
SearchPro), `brave`, and `serper`. The CLI registers it when a web search provider is configured
and `WebFetch` falls back to a configured fetch API. See the
[Web Search Providers](https://cliver-project.github.io/CLIver/guides/web-search/) guide.
`ToolRegistry` and the `@tool` decorator build custom tools.

## Capabilities

Every purpose works standalone — no AgentCore required:

```python
from cliver_core import ModelBinding
from cliver_core.capabilities import embed, generate_image

async with ModelBinding.embed(model="text-embedding-3-small", api_key="...", base_url="...") as embedding:
    vectors = await embed(texts=["hello", "world"], binding=embedding)

async with ModelBinding.image(model="gpt-image-1", api_key="...", base_url="...") as image:
    picture = await generate_image(prompt="a red panda on a skateboard", binding=image)
```

`ModelBinding` and `ModelBindings` are async context managers: leaving the block closes the
providers the binding built, while a caller-supplied `provider=` stays open. Bindings created
once for many calls are closed with `await bindings.aclose()` at shutdown instead.

Purposes: image, video, text-to-speech, speech-to-text, embed, rerank. Long generations can return
a `MediaJob` future via `AgentCore`'s `submit_*` variants.

## Reliability and structured output

`ModelBindings` accepts an ordered list per purpose. Retryable failures — rate limits, timeouts,
connection failures, and 5xx — move to the next binding; non-retryable failures surface
immediately. Chat is sticky after a switch, and streams switch only before the first chunk.

`run_id` correlates inference, tool, and pipeline events; `run_timeout` bounds a whole run
(preamble, model calls, tools, and handler awaits); `arefresh_credentials()` rebuilds providers
after a credential rotation. `response.trace` (and the terminal streaming chunk's `chunk.trace`)
carries an `AgentRunTrace`: a compact per-run record of iterations, advertised tools/skills,
tool calls, skill activation, model attempts, usage, and status for application-side analysis.
It is additive; the raw diagnostic trace remains available as well. A caller-supplied
`context_compactor` can replace history once per
loop iteration before the model call: return a `CompactionPlan` and core applies it safely, or
return a full history as an escape hatch. `LlmCompactor` is an opt-in reference policy that is
never installed automatically.

`ClientOptions` is the single data object for every HTTP client a binding's provider owns —
User-Agent, SDK timeout/retries, and the connection-pool limits shared by the SDK client and the
shared raw-HTTP client (embeddings, rerank, System One, media polling):

```python
from cliver_core import ClientOptions, presets

binding = presets.deepseek(
    api_key="...",
    client=ClientOptions(
        user_agent="my-app/1.2",
        timeout=30,  # default: SDK read timeout, 600 s
        max_retries=0,  # default: SDK retries, 2
        max_connections=32,  # default: httpx pool, 100
    ),
)
```

The legacy `client_timeout` / `client_max_retries` factory arguments merge into the same object.

`await bindings.preflight()` builds every binding's provider and resolves credentials at
startup, so a missing endpoint or key fails before the first call. `AgentCore.open(bindings, ...)`
runs the agent as an async context manager and closes it on exit — normal or exceptional —
without closing a provider or MCP client you supplied;
`cliver_core.integrations.lifespan.agent_lifespan(bindings)` combines construction, preflight,
and shutdown in one ASGI lifespan. `binding.build_provider()` builds eagerly (and is
idempotent); `binding.owner_loop` reports the event loop the binding first used, or `None`
before first use.

`chat_structured()` validates a pydantic model or JSON-Schema dict and retries invalid output:

```python
from pydantic import BaseModel


class Item(BaseModel):
    title: str
    price: float


result = await agent.chat_structured("Extract the product from this page.", schema=Item)
print(result.value.title)
```

See [Structured Output](https://cliver-project.github.io/CLIver/core-concepts/structured-output/),
[Concurrency & Lifecycle](https://cliver-project.github.io/CLIver/core-concepts/concurrency/), and
[Context Window](https://cliver-project.github.io/CLIver/core-concepts/context-window/).

## System One

`ModelBinding.system_one(...)` mounts a Jev-compatible decision model. `AgentCore.system_one()`
answers typed `Choice` / `Score` / `Noul` questions, and `SystemOneSelector` uses the model to
narrow tools and skills as a fail-open candidate selector. Hosted Bailian and TypeSafe presets
and a local `laya` backend are available. See
[System One](https://cliver-project.github.io/CLIver/core-concepts/system-one/).

## Local models

Run embedding, rerank, and System One decision models in-process — no endpoint. The backends
pull torch, so they are opt-in:

```bash
pip install "cliver-core[local-st]==0.3.7"     # sentence-transformers embeddings
pip install "cliver-core[local-flag]==0.3.7"   # FlagEmbedding embeddings + rerank
pip install "cliver-core[local]==0.3.7"        # all three local backends
```

```python
from cliver_core.capabilities import embed, rerank
from cliver_core.local import (
    LocalEmbeddingProvider,
    LocalRerankProvider,
    local_embed,
    local_rerank,
)

embedder = LocalEmbeddingProvider(
    model="BAAI/bge-base-zh-v1.5",  # Hugging Face id or local directory
    backend="sentence-transformers",  # required; never inferred from the model name
)
reranker = LocalRerankProvider(
    model="BAAI/bge-reranker-v2-m3",
    backend="flag-embedding",
)

vectors = await embed(
    texts=["hello", "world"],
    binding=local_embed(provider=embedder, normalize=True),
)
items = await rerank(
    query="hello",
    documents=["hi", "hey"],
    binding=local_rerank(provider=reranker, top_k=1),
)

await embedder.close()
await reranker.close()
```

A provider owns one loaded model and is meant to be long-lived: create it once, share it across
bindings and calls, and close it at shutdown. There is no process-global model cache.
`ModelBinding.aclose()` never closes a provider you supplied.

The API is deliberately explicit: `model`, `backend`, `device`, and `dtype` are parameters, not
name-based defaults. Call options are generic — `dim` (optional output-size check), `normalize`
(off by default; raw vectors/scores), `batch_size`, and `top_k` (rerank). Query/document prefixes
and instruction templates belong to the application.

`provider.info()` reports the resolved model directory, revision, device, dtype, and load time.
Hugging Face downloads honor `HF_TOKEN`, `cache_dir`, `revision`, and `local_files_only`.

## MCP

```python
from cliver_core.mcp import MCPClient

client = MCPClient.from_discovery()  # ~/.cliver/mcp.json, .cliver/mcp.json, drop-ins
agent = AgentCore(bindings, mcp_client=client)
```

MCP tools are advertised to the model as `mcp__<server>__<tool>`. Prompts and resources are read on
demand — `list_prompts`, `get_prompt`, `list_resources`, `read_resource` — never registered as
tools.

## Skills

[Agent Skills](https://agentskills.io/specification): a skill is a directory with a `SKILL.md`
(frontmatter + instructions) plus optional `scripts/`, `references/`, `assets/`. cliver-core reads
skills from **explicit sources the application supplies** — a directory of skill directories or a
single skill directory; nothing is discovered implicitly, and later sources override earlier ones
by name.

```python
from cliver_core import AgentCore, SkillManager

skills = SkillManager(sources=["./skills"])  # routing metadata: skills.list_skills()
agent = AgentCore(bindings, builtin_tools=[...], skill_manager=skills)

result = await agent.run_skill("Refund", "订单 12345 想退货", conversation=history)
```

`run_skill` (name or an already-loaded `Skill` object) appends an activation header — skill
name and location, so bundled `scripts/` are runnable — plus the skill body to the single
system message and runs the normal agent loop; a declared `allowed-tools` frontmatter narrows
the advertised tools to that set — a non-empty allowlist matching zero available tools fails
fast, while an absent or empty list leaves tools unchanged. The other call parameters mirror
`chat()` (except `tool_filter` and `skill_dispatch`). `run_skill()` adds none of the
model-driven skill tools (`FindSkills`, `ActivateSkill`, `ReadSkillFile`); an `allowed-tools`
entry naming one of those is unavailable in this path.

Progressive disclosure: `list_skills()` exposes only routing metadata (name + description —
`format_skill_catalog()` renders the catalogue for prompts); the body enters context only when a
skill is activated; bundled files are listed (`skill.files`) and readable on demand
(`skill.read_file("references/policy.md")`, path escapes rejected).

With a `SkillManager` configured, `chat()`/`stream()` give the model that catalogue in the system
prompt (`skill_summary_limit`, default 10), `FindSkills(query, limit)` to search the full
catalogue, and `ActivateSkill(name)` to load a skill's body as a tool result for the rest of the
run. Activation is one skill at a time; a declared `allowed-tools` narrows the advertised tools
for the remaining iterations, and an activated skill that bundles files also gets
`ReadSkillFile(path)` — confined to that skill's directory (escapes refused, UTF-8 text, 256 KiB
cap), while workspace files stay on `Read`. Apps may rank the catalogue with
`skill_selector(skills, user_input)`, replace lexical search with
`skill_search(query, skills)`, and narrow both candidate pools with
`candidate_selector(tools, skills, user_input)` / `tool_selector(tools, user_input)`.
`run_skill()` disables dispatch for its run.

The dependency-free frontmatter parser covers the spec's surface plus what cross-agent skills
(workbuddy, accio, ...) carry — flat scalars, quoted strings, `>` / `|` blocks, and nested maps
of any depth (unknown keys are kept in `skill.frontmatter` for forward compatibility; no anchors
or `-` sequences). Validation follows the agentskills.io rules (name
pattern, 64/1024/500-char limits) as load-time warnings; skills stay loadable unless `name` or
the frontmatter itself is missing. (Anthropic's product-specific extras — reserved words in
names — are not enforced.) Script execution sandboxes remain future work.

## Pipelines

`SkillPipeline` runs an ordered list of steps sequentially, each in its own fresh context. The
caller defines the order — no LLM decides it. A step runs a skill (via `run_skill()`) or a raw
prompt (via `chat()`); its input is composed from the original input and the prior results. A
synthesis step is an ordinary final step that reads the earlier outputs.

```python
from cliver_core import PipelineStep, SkillPipeline


async def log(event) -> None:
    print(event.event, getattr(event, "step_name", None))


pipeline = SkillPipeline(
    [
        PipelineStep(name="market", skill="market-analysis"),
        PipelineStep(name="competitors", skill="competitor-scan"),
        PipelineStep(
            name="economics",
            skill="unit-economics",
            input_builder=lambda ctx: f"{ctx.input}\n\nMarket:\n{ctx.result('market').content}",
        ),
        PipelineStep(
            name="report",
            skill="report-writing",
            input_builder=lambda ctx: (
                "\n\n".join(f"## {r.name}\n{r.content}" for r in ctx.results) + f"\n\n## Idea\n{ctx.input}"
            ),
        ),
    ],
    agent=agent,
    on_event=log,  # pipeline lifecycle + forwarded tool events
)

result = await pipeline.run("A subscription box for office plants")
print(result.ok, result.final.content)
```

- **Results** — `PipelineResult.results` is an ordered tuple of `StepResult`s
  (`name`, `content`, optional `metadata`, `usage`, `error`); `.final` is the last result and
  `.ok` is true only when every step ran and none failed.
- **Input builders** — `PipelineContext` carries the original `input` and prior `results`
  (`ctx.result(name)`, `ctx.previous`). Builders may be sync or async. The default input is the
  pipeline input.
- **Step prompts** — `PipelineStep.prompt` is raw step instructions appended to the single
  system message (as extra instructions alongside a skill, or as the whole instruction when no
  skill is given).
- **Failure policy** — `on_failure=FailurePolicy.STOP` (default) stops at the first failed step
  and sets `PipelineResult.stopped`; `FailurePolicy.CONTINUE` records the error and runs the
  next step. Later steps can inspect `ctx.result(name).error`.
- **Runners** — a step may inject a `runner(step, step_input, context, emit)` to use a different
  `AgentCore` instance, model, tools, or skill set; pass `on_event=emit` so its tool events are
  forwarded. Custom runners may return `StepOutput` (content + metadata + usage),
  `CLIverResponse`, or a plain string.
- **Events** — the pipeline emits `PipelineEvent`s (`pipeline.start`, `pipeline.step_start`,
  `pipeline.step_end`, `pipeline.step_error`, `pipeline.end`) and forwards each step's
  `ToolEvent`s. Cancelling the task emits `pipeline.end` with `{"cancelled": true}` and
  re-raises `CancelledError`.

## Permissions & execution policy

Two independent axes, both opt-in — with neither set, every tool runs exactly as before.

**Permission axis (may this tool run?).** Every tool carries a category: `SAFE` or `ASK`.
Read-only builtins (`Read`, `LS`, `Grep`, `TodoRead`/`TodoWrite`) are `SAFE`; mutating ones
(`Write`, `Bash`, `Exec`, `WebFetch`) are `ASK` by default. MCP tools map the spec's
self-declared `readOnlyHint` annotation to `SAFE` — a hint, never a permission boundary.
An application-supplied async `permission_callback` is consulted before any `ASK` tool runs:

```python
from cliver_core import AgentCore, Decision, EnvSpec, ExecutionPolicy, SAFE_ENV_VARS, ToolCategory


async def ask_user(ctx) -> Decision:  # ctx: tool_name, args, server, category
    answer = await my_ui.confirm(f"Run {ctx.tool_name}?")
    return Decision.allow() if answer else Decision.deny("user said no")


agent = AgentCore(
    bindings,
    builtin_tools=[...],
    permission_callback=ask_user,  # None → ASK tools run unchecked
    execution_policy=ExecutionPolicy(  # environment axis, ambient per call
        env=EnvSpec(mode="allowlist", names=set(SAFE_ENV_VARS)),
        cwd=project_root,
        write_paths=[project_root / "src"],
    ),
    safety_overrides={"mcp__github__create_issue": ToolCategory.ASK},
)
```

A denial never raises: it returns `{"error": "Permission denied: …", "denied": true}` to the
model through the normal tool-result path and also emits `ToolEventType.PERMISSION_DENIED`
through `on_event` before the call's `TOOL_END`. Callback exceptions fail closed. Denials share
the consecutive cap with errors (5 in a row stops the loop). `safety_overrides` reclassify
individual tools per AgentCore instance — builtins are shared singletons and never mutated.

**Environment axis (where does it run, what does it see?).** Pass `execution_policy=` to the
constructor or per `chat()`/`stream()` call (call-site wins). While ambient: `Bash` and `Exec`
run with the policy env (`allowlist`/`denylist`/inherit) and pinned cwd — `Bash` logs an INFO
line when the pin overrides its `directory` argument; `Read`/`LS`/`Grep`/`Write` enforce
`read_paths`/`write_paths` (resolved against the policy cwd, symlinks followed). `run_skill`
applies a call-site policy verbatim; otherwise an agent-level policy is reused with cwd pinned
to the skill's directory.

The two axes are complementary, not a hard sandbox: `read_paths`/`write_paths` bind the file
tools only — an approved `Bash`/`Exec` call runs as your process user and can touch anything
that user can, under the filtered env and pinned working directory. Use the permission axis
(callback, `safety_overrides`) to decide whether shell access is granted at all; the paths are
a guardrail against accidental access, not an OS-level confinement.

## License

Apache-2.0
