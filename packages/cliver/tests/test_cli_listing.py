"""The one-shot ``skills`` and ``mcp`` listing commands, offline."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cliver.cli as cli
import pytest
from cliver.config import CLIConfig, MCPSelection
from cliver.listing import SkillEntry
from cliver_core.mcp import MCPDiscoveryProblem, MCPServerProvenance


def patch_cli(
    monkeypatch,
    *,
    config: CLIConfig | None = None,
    selection: MCPSelection | None = None,
    skills: list[SkillEntry] | None = None,
) -> None:
    monkeypatch.setattr(cli, "load_environment", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "load_config", lambda **kwargs: config or CLIConfig())

    def fail(*args, **kwargs):
        raise AssertionError("listing commands must not build a chat model")

    monkeypatch.setattr(cli, "llm_binding_from_env", fail)
    monkeypatch.setattr(cli, "system_one_binding_from_env", fail)
    monkeypatch.setattr(cli, "system_one_policy_from_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "build_agent", fail)
    if selection is not None:
        monkeypatch.setattr(cli, "create_mcp_client", lambda config, **kwargs: selection)
    if skills is not None:
        monkeypatch.setattr(cli, "list_skills", lambda config, **kwargs: skills)


class FakeMCPClient:
    def __init__(
        self,
        tools: dict[str, list],
        errors: dict[str, str] | None = None,
        *,
        resources: dict[str, list[dict]] | None = None,
        prompts: dict[str, list[dict]] | None = None,
        call_result: list[dict] | None = None,
        resource_result: list[dict] | None = None,
        prompt_result: list[dict] | None = None,
    ) -> None:
        self.tools = tools
        self.errors = errors or {}
        self.start_errors = errors or {}
        self.resources = resources or {}
        self.prompts = prompts or {}
        self.call_result = call_result or []
        self.resource_result = resource_result or []
        self.prompt_result = prompt_result or []
        self.started = False
        self.closed = False
        self.requests: list[tuple] = []

    async def start(self) -> None:
        self.started = True

    async def get_tools(self, servers=None):
        names = list(self.tools) if servers is None else servers
        result = []
        for name in names:
            result.extend(self.tools.get(name, []))
        return result

    async def list_resources(self, servers=None):
        names = list(self.resources) if servers is None else list(servers)
        self.requests.append(("list_resources", names))
        result = []
        for name in names:
            if name in self.errors:
                result.append({"server": name, "error": self.errors[name]})
            else:
                result.append({"server": name, "resources": list(self.resources.get(name, []))})
        return result

    async def list_prompts(self, servers=None):
        names = list(self.prompts) if servers is None else list(servers)
        self.requests.append(("list_prompts", names))
        result = []
        for name in names:
            if name in self.errors:
                result.append({"server": name, "error": self.errors[name]})
            else:
                result.append({"server": name, "prompts": list(self.prompts.get(name, []))})
        return result

    async def call_tool(self, full_name, args):
        self.requests.append(("call_tool", full_name, args))
        return self.call_result

    async def read_resource(self, server, uri):
        self.requests.append(("read_resource", server, uri))
        return self.resource_result

    async def get_prompt(self, server, name, arguments=None):
        self.requests.append(("get_prompt", server, name, arguments))
        return self.prompt_result

    async def close(self) -> None:
        self.closed = True


def test_skills_lists_name_source_and_description(monkeypatch, capsys):
    patch_cli(
        monkeypatch,
        skills=[
            SkillEntry(name="alpha", description="First skill", source="config", path="/skills/alpha"),
            SkillEntry(name="beta", description="", source="project (.cliver)", path="/project/beta"),
        ],
    )

    assert cli.main(["skills"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "alpha  (config)  First skill",
        "beta  (project (.cliver))",
    ]


def test_skills_json_payload(monkeypatch, capsys):
    patch_cli(
        monkeypatch,
        skills=[SkillEntry(name="alpha", description="First skill", source="config", path="/skills/alpha")],
    )

    assert cli.main(["skills", "--json"]) == 0

    assert json.loads(capsys.readouterr().out) == {
        "skills": [{"name": "alpha", "description": "First skill", "source": "config", "path": "/skills/alpha"}]
    }


def test_skills_empty_output(monkeypatch, capsys):
    patch_cli(monkeypatch, skills=[])

    assert cli.main(["skills"]) == 0
    assert capsys.readouterr().out.strip() == "No skills found."

    assert cli.main(["skills", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"skills": []}


def selection_with_servers(client=None) -> MCPSelection:
    path = Path("/home/u/.cliver/mcp.json")
    return MCPSelection(
        client=client,
        servers={
            "fs": {
                "transport": "stdio",
                "command": "npx",
                "args": ["-y", "server-fs"],
                "env": {"TOKEN": "super-secret"},
            },
            "docs": {
                "transport": "streamable-http",
                "url": "https://example.test/mcp",
                "headers": {"Authorization": "Bearer super-secret"},
            },
        },
        provenance={
            "fs": MCPServerProvenance("fs", "cliver_user", path),
            "docs": MCPServerProvenance("docs", "explicit", None),
        },
    )


def test_mcp_lists_servers_without_connecting_or_leaking_secrets(monkeypatch, capsys):
    client = FakeMCPClient({})
    selection = selection_with_servers(client)
    patch_cli(monkeypatch, selection=selection)

    assert cli.main(["mcp"]) == 0

    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        f"fs  stdio  npx -y server-fs  (cliver_user: {Path('/home/u/.cliver/mcp.json')})",
        "docs  streamable-http  https://example.test/mcp  (config)",
    ]
    assert "super-secret" not in captured.out + captured.err
    assert client.started is False


def test_mcp_json_payload(monkeypatch, capsys):
    patch_cli(monkeypatch, selection=selection_with_servers())

    assert cli.main(["mcp", "--json"]) == 0

    assert json.loads(capsys.readouterr().out) == {
        "servers": [
            {
                "name": "fs",
                "transport": "stdio",
                "command": "npx",
                "args": ["-y", "server-fs"],
                "source": "cliver_user",
                "path": str(Path("/home/u/.cliver/mcp.json")),
            },
            {
                "name": "docs",
                "transport": "streamable-http",
                "url": "https://example.test/mcp",
                "source": "config",
                "path": None,
            },
        ]
    }


def test_mcp_empty_selection_and_problems(monkeypatch, capsys):
    problem = MCPDiscoveryProblem(
        code="parse-error",
        message="invalid JSON: boom",
        severity="error",
        source="cliver_user",
        path=Path("/home/u/.cliver/mcp.json"),
    )
    patch_cli(monkeypatch, selection=MCPSelection(client=None, problems=(problem,)))

    assert cli.main(["mcp"]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == "No MCP servers configured."
    assert "cliver: mcp: invalid JSON: boom" in captured.err

    assert cli.main(["mcp", "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"servers": []}
    assert "invalid JSON: boom" in captured.err


def test_mcp_tools_connects_and_reports_tools_and_errors(monkeypatch, capsys):
    client = FakeMCPClient(
        {"docs": [SimpleNamespace(name="mcp__docs__search", description="Search the docs")]},
        errors={"fs": "command not found"},
    )
    selection = selection_with_servers(client)
    patch_cli(monkeypatch, selection=selection)

    assert cli.main(["mcp", "--tools"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        f"fs  stdio  npx -y server-fs  (cliver_user: {Path('/home/u/.cliver/mcp.json')})",
        "  error: command not found",
        "docs  streamable-http  https://example.test/mcp  (config)",
        "  search  Search the docs",
    ]
    assert client.started is True
    assert client.closed is True


def test_mcp_tools_json_payload(monkeypatch, capsys):
    schema = {"type": "object", "properties": {"query": {"type": "string"}}}
    client = FakeMCPClient(
        {
            "docs": [
                SimpleNamespace(name="mcp__docs__search", description="Search the docs", parameters=schema),
            ]
        },
        errors={"fs": "command not found"},
    )
    patch_cli(monkeypatch, selection=selection_with_servers(client))

    assert cli.main(["mcp", "--tools", "--json"]) == 0

    payload = json.loads(capsys.readouterr().out)
    servers = {entry["name"]: entry for entry in payload["servers"]}
    assert servers["fs"]["error"] == "command not found"
    assert "tools" not in servers["fs"]
    assert servers["docs"]["tools"] == [{"name": "search", "description": "Search the docs", "input_schema": schema}]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["skills", "extra"], "skills takes no arguments"),
        (["mcp", "extra"], "mcp takes no arguments"),
        (["skills", "--tools"], "--tools only applies to the mcp command"),
        (["skills", "--skill", "x"], "--skill does not apply to skills"),
    ],
)
def test_listing_command_argument_errors(monkeypatch, capsys, argv, message):
    patch_cli(monkeypatch, skills=[])

    with pytest.raises(SystemExit) as excinfo:
        cli.main(argv)

    assert excinfo.value.code == 2
    assert message in capsys.readouterr().err


def test_tools_flag_is_rejected_for_chat_runs(monkeypatch, capsys):
    patch_cli(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["hello", "--tools"])

    assert excinfo.value.code == 2
    assert "--tools only applies to the mcp command" in capsys.readouterr().err


def test_mcp_server_flag_filters_the_listing_without_connecting(monkeypatch, capsys):
    client = FakeMCPClient({})
    patch_cli(monkeypatch, selection=selection_with_servers(client))

    assert cli.main(["mcp", "--server", "docs"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "docs  streamable-http  https://example.test/mcp  (config)",
    ]
    assert client.started is False

    assert cli.main(["mcp", "--server", "docs", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "servers": [
            {
                "name": "docs",
                "transport": "streamable-http",
                "url": "https://example.test/mcp",
                "source": "config",
                "path": None,
            }
        ]
    }


def test_mcp_resources_lists_metadata(monkeypatch, capsys):
    resource = {
        "uri": "test://demo",
        "name": "demo",
        "description": "A demo resource",
        "mime_type": "text/plain",
    }
    client = FakeMCPClient({}, resources={"docs": [resource]})
    patch_cli(monkeypatch, selection=selection_with_servers(client))

    assert cli.main(["mcp", "--resources"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        f"fs  stdio  npx -y server-fs  (cliver_user: {Path('/home/u/.cliver/mcp.json')})",
        "  (no resources)",
        "docs  streamable-http  https://example.test/mcp  (config)",
        "  test://demo  demo  (text/plain)  A demo resource",
    ]
    assert client.started is False
    assert client.closed is True

    assert cli.main(["mcp", "--server", "docs", "--resources", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "servers": [
            {
                "name": "docs",
                "transport": "streamable-http",
                "url": "https://example.test/mcp",
                "source": "config",
                "path": None,
                "resources": [resource],
            }
        ]
    }
    assert client.requests[-1] == ("list_resources", ["docs"])


def test_mcp_prompts_lists_metadata(monkeypatch, capsys):
    prompt = {
        "name": "greet",
        "description": "Greeting",
        "arguments": [{"name": "who", "description": "Whom", "required": True}],
    }
    client = FakeMCPClient({}, prompts={"docs": [prompt]})
    patch_cli(monkeypatch, selection=selection_with_servers(client))

    assert cli.main(["mcp", "--server", "docs", "--prompts"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "docs  streamable-http  https://example.test/mcp  (config)",
        "  greet  Greeting  args: who (required: Whom)",
    ]
    assert client.closed is True


def test_mcp_tools_server_scopes_the_connection(monkeypatch, capsys):
    client = FakeMCPClient(
        {"docs": [SimpleNamespace(name="mcp__docs__search", description="Search the docs")]},
        errors={"fs": "command not found"},
    )
    selection = MCPSelection(
        client=client,
        servers={"docs": selection_with_servers().servers["docs"]},
        provenance={"docs": selection_with_servers().provenance["docs"]},
    )
    patch_cli(monkeypatch, selection=selection)

    assert cli.main(["mcp", "--server", "docs", "--tools"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "docs  streamable-http  https://example.test/mcp  (config)",
        "  search  Search the docs",
    ]
    assert client.started is True
    assert client.closed is True


def test_mcp_call_tool_prints_text_and_json(monkeypatch, capsys):
    client = FakeMCPClient(
        {},
        call_result=[{"type": "text", "text": "echo: hi"}],
    )
    patch_cli(monkeypatch, selection=selection_with_servers(client))

    assert cli.main(["mcp", "--server", "docs", "--call", "echo", "--args", '{"message": "hi"}']) == 0

    assert capsys.readouterr().out.splitlines() == ["echo: hi"]
    assert client.requests == [("call_tool", "mcp__docs__echo", {"message": "hi"})]
    assert client.started is False
    assert client.closed is True

    assert cli.main(["mcp", "--server", "docs", "--call", "echo", "--args", '{"message": "hi"}', "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "server": "docs",
        "tool": "echo",
        "content": [{"type": "text", "text": "echo: hi"}],
    }


def test_mcp_call_tool_reports_errors(monkeypatch, capsys):
    client = FakeMCPClient({}, call_result=[{"error": "boom"}])
    patch_cli(monkeypatch, selection=selection_with_servers(client))

    assert cli.main(["mcp", "--server", "docs", "--call", "echo"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "cliver: error: boom" in captured.err

    assert cli.main(["mcp", "--server", "docs", "--call", "echo", "--json"]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"server": "docs", "tool": "echo", "error": "boom"}
    assert captured.err == ""


def test_mcp_read_resource_prints_contents(monkeypatch, capsys):
    client = FakeMCPClient(
        {},
        resource_result=[
            {
                "contents": [
                    {"uri": "test://demo", "mime_type": "text/plain", "text": "demo body"},
                    {"uri": "test://blob", "mime_type": "application/octet-stream", "blob": "AA=="},
                ]
            }
        ],
    )
    patch_cli(monkeypatch, selection=selection_with_servers(client))

    assert cli.main(["mcp", "--server", "docs", "--read-resource", "test://demo"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "demo body",
        '{"uri": "test://blob", "mime_type": "application/octet-stream", "blob": "AA=="}',
    ]
    assert client.requests == [("read_resource", "docs", "test://demo")]

    assert cli.main(["mcp", "--server", "docs", "--read-resource", "test://demo", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "server": "docs",
        "uri": "test://demo",
        "contents": [
            {"uri": "test://demo", "mime_type": "text/plain", "text": "demo body"},
            {"uri": "test://blob", "mime_type": "application/octet-stream", "blob": "AA=="},
        ],
    }


def test_mcp_get_prompt_prints_messages(monkeypatch, capsys):
    client = FakeMCPClient(
        {},
        prompt_result=[
            {
                "description": "Greeting",
                "messages": [{"role": "user", "content": {"type": "text", "text": "Hello cliver"}}],
            }
        ],
    )
    patch_cli(monkeypatch, selection=selection_with_servers(client))

    assert cli.main(["mcp", "--server", "docs", "--get-prompt", "greet", "--args", '{"who": "cliver"}']) == 0
    assert capsys.readouterr().out.splitlines() == ["user: Hello cliver"]
    assert client.requests == [("get_prompt", "docs", "greet", {"who": "cliver"})]

    assert cli.main(["mcp", "--server", "docs", "--get-prompt", "greet", "--args", '{"who": "cliver"}', "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "server": "docs",
        "prompt": "greet",
        "arguments": {"who": "cliver"},
        "result": client.prompt_result[0],
    }


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["mcp", "--call", "echo"], "--call requires --server"),
        (["mcp", "--read-resource", "test://demo"], "--read-resource requires --server"),
        (["mcp", "--get-prompt", "greet"], "--get-prompt requires --server"),
        (["mcp", "--server", "docs", "--args", "{}"], "--args requires --call or --get-prompt"),
        (["mcp", "--server", "docs", "--call", "echo", "--args", "{"], "--args is not valid JSON"),
        (["mcp", "--server", "docs", "--call", "echo", "--args", "[]"], "--args must be a JSON object"),
        (
            ["mcp", "--server", "docs", "--get-prompt", "greet", "--args", '{"who": 1}'],
            "--args values for --get-prompt must be strings",
        ),
        (["skills", "--resources"], "--resources only applies to the mcp command"),
        (["hello", "--server", "docs"], "--server only applies to the mcp command"),
    ],
)
def test_mcp_argument_errors(monkeypatch, capsys, argv, message):
    patch_cli(monkeypatch, skills=[], selection=selection_with_servers())

    with pytest.raises(SystemExit) as excinfo:
        cli.main(argv)

    assert excinfo.value.code == 2
    assert message in capsys.readouterr().err


def test_mcp_unknown_server_is_a_clean_error(monkeypatch, capsys):
    patch_cli(monkeypatch, selection=selection_with_servers())

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["mcp", "--server", "nope"])

    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "unknown MCP server 'nope' (available: fs, docs)" in captured.err
