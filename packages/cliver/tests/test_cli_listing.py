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
    monkeypatch.setattr(cli, "selector_from_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "build_agent", fail)
    if selection is not None:
        monkeypatch.setattr(cli, "create_mcp_client", lambda config, **kwargs: selection)
    if skills is not None:
        monkeypatch.setattr(cli, "list_skills", lambda config, **kwargs: skills)


class FakeMCPClient:
    def __init__(self, tools: dict[str, list], errors: dict[str, str] | None = None) -> None:
        self.tools = tools
        self.start_errors = errors or {}
        self.started = False
        self.closed = False

    async def start(self) -> None:
        self.started = True

    async def get_tools(self, servers=None):
        names = list(self.tools) if servers is None else servers
        result = []
        for name in names:
            result.extend(self.tools.get(name, []))
        return result

    async def close(self) -> None:
        self.closed = True


def test_skills_lists_name_source_and_description(monkeypatch, capsys):
    patch_cli(
        monkeypatch,
        skills=[
            SkillEntry(name="alpha", description="First skill", source="builtin", path="/skills/alpha"),
            SkillEntry(name="beta", description="", source="project (.cliver)", path="/project/beta"),
        ],
    )

    assert cli.main(["skills"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "alpha  (builtin)  First skill",
        "beta  (project (.cliver))",
    ]


def test_skills_json_payload(monkeypatch, capsys):
    patch_cli(
        monkeypatch,
        skills=[SkillEntry(name="alpha", description="First skill", source="builtin", path="/skills/alpha")],
    )

    assert cli.main(["skills", "--json"]) == 0

    assert json.loads(capsys.readouterr().out) == {
        "skills": [{"name": "alpha", "description": "First skill", "source": "builtin", "path": "/skills/alpha"}]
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
    client = FakeMCPClient(
        {"docs": [SimpleNamespace(name="mcp__docs__search", description="Search the docs")]},
        errors={"fs": "command not found"},
    )
    patch_cli(monkeypatch, selection=selection_with_servers(client))

    assert cli.main(["mcp", "--tools", "--json"]) == 0

    payload = json.loads(capsys.readouterr().out)
    servers = {entry["name"]: entry for entry in payload["servers"]}
    assert servers["fs"]["error"] == "command not found"
    assert "tools" not in servers["fs"]
    assert servers["docs"]["tools"] == [{"name": "search", "description": "Search the docs"}]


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
