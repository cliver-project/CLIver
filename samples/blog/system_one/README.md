# Let the decision model narrow the run

A System One decision model can choose MCP servers, filter tools, and trim the skill catalogue
before the main model sees them. `AgentCore(..., use_system_one=True)` runs that pipeline once per
run preparation; small inventories skip the model through the policy thresholds.

## Run it

From this repository:

```bash
uv run python samples/blog/system_one/system_one.py
```

The scripted decision model and scripted MCP inventory make the run deterministic; the same
`use_system_one=True` flag and `SystemOnePolicy` work with a real `ModelBinding.system_one(...)`
and a real `MCPClient`. The policy keeps the default thresholds (3 MCP servers, 10 tools, 5
skills) and lowers only the `top_k` caps for the demo.

```text
answer: Rate limits are covered in the API docs.
decision calls: 6
mcp_servers: selected 4 -> docs
tools: selected 12 -> mcp__docs__search, mcp__docs__read_page, mcp__docs__find_endpoint
skills: selected 6 -> api-docs, error-lookup
main model tools: mcp__docs__search, mcp__docs__read_page, mcp__docs__find_endpoint, FindSkills, ActivateSkill
main model skills: api-docs, error-lookup
```

## Test (no key, no network)

From `samples/`:

```bash
uv run pytest blog/system_one -q
```

Three deterministic tests:

- decisions narrow 4 MCP servers to `docs`, 12 tools to 3, and 6 skills to 2;
- default thresholds skip a small inventory (2 servers, 3 skills, 4 tools) without calling the
  decision model;
- a failing decision model is fail-open: every stage keeps its candidates and the run finishes.

## Install

```bash
pip install "cliver-core>=0.3.7"
```
