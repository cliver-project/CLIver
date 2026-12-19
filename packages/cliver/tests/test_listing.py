"""The read-only skills and MCP server listings, offline."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from cliver.config import CLIConfig, MCPSelection
from cliver.listing import (
    ServerEntry,
    SkillEntry,
    ToolEntry,
    attach_tools,
    format_servers,
    format_skills,
    list_servers,
    list_skills,
    servers_payload,
    skills_payload,
)
from cliver_core.mcp import MCPServerProvenance


def write_skill(root: Path, name: str, description: str) -> Path:
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\nBody of {name}.\n",
        encoding="utf-8",
    )
    return skill_dir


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


def selection_with(*, client=None, servers=None, provenance=None) -> MCPSelection:
    return MCPSelection(client=client, servers=servers or {}, provenance=provenance or {})


def test_list_skills_uses_source_labels_and_overrides(tmp_path: Path) -> None:
    config_dir = tmp_path / "conf"
    cwd = tmp_path / "project"
    home = tmp_path / "home"
    team = tmp_path / "team-skills"
    write_skill(team, "brainstorm", "team brainstorm")
    write_skill(cwd / ".cliver" / "skills", "project-skill", "from the project")
    write_skill(home / ".claude" / "skills", "home-skill", "from home")

    config = CLIConfig(config_dir=config_dir, skill_sources=(team,))
    entries = list_skills(config, cwd=cwd, home=home)

    by_name = {entry.name: entry for entry in entries}
    assert [entry.name for entry in entries] == sorted(by_name)
    assert by_name["brainstorm"].description == "team brainstorm"
    assert by_name["brainstorm"].source == "config"
    assert by_name["brainstorm"].path == str(team / "brainstorm")
    assert by_name["project-skill"].source == "project (.cliver)"
    assert by_name["home-skill"].source == "global (.claude compat)"
    assert "execute-plan" in by_name  # builtin skill still present
    assert by_name["execute-plan"].source == "builtin"


def test_skills_payload_and_format() -> None:
    entries = [
        SkillEntry(name="alpha", description="First line\nsecond line", source="builtin", path="/skills/alpha"),
        SkillEntry(name="beta", description="", source="project (.cliver)", path="/project/beta"),
    ]

    assert skills_payload(entries) == {
        "skills": [
            {"name": "alpha", "description": "First line\nsecond line", "source": "builtin", "path": "/skills/alpha"},
            {"name": "beta", "description": "", "source": "project (.cliver)", "path": "/project/beta"},
        ]
    }
    assert format_skills(entries) == [
        "alpha  (builtin)  First line second line",
        "beta  (project (.cliver))",
    ]
    assert format_skills([]) == ["No skills found."]


def test_list_servers_keeps_selected_servers_and_hides_secrets(tmp_path: Path) -> None:
    path = tmp_path / "mcp.json"
    selection = selection_with(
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
            "inline": {"transport": "stdio", "command": "echo"},
        },
        provenance={
            "fs": MCPServerProvenance("fs", "cliver_user", path),
            "docs": MCPServerProvenance("docs", "explicit", None),
            "inline": MCPServerProvenance("inline", "cursor", None),
        },
    )

    entries = list_servers(selection)

    assert [(entry.name, entry.transport, entry.source, entry.path) for entry in entries] == [
        ("fs", "stdio", "cliver_user", str(path)),
        ("docs", "streamable-http", "config", None),
        ("inline", "stdio", "cursor", None),
    ]
    assert entries[0].target == "npx -y server-fs"
    assert entries[1].target == "https://example.test/mcp"
    payload = servers_payload(entries, include_tools=False)
    assert "super-secret" not in json.dumps(payload)
    assert payload["servers"][2] == {
        "name": "inline",
        "transport": "stdio",
        "command": "echo",
        "args": [],
        "source": "cursor",
        "path": None,
    }
    assert format_servers(entries, include_tools=False) == [
        f"fs  stdio  npx -y server-fs  (cliver_user: {path})",
        "docs  streamable-http  https://example.test/mcp  (config)",
        "inline  stdio  echo  (cursor)",
    ]
    assert format_servers([], include_tools=False) == ["No MCP servers configured."]


def test_list_servers_redacts_url_credentials() -> None:
    selection = selection_with(
        servers={
            "amap": {"transport": "streamable-http", "url": "https://user:secret@mcp.example.test/mcp?key=secret&v=1"}
        },
        provenance={"amap": MCPServerProvenance("amap", "cliver_user", None)},
    )

    entries = list_servers(selection)

    assert entries[0].url == "https://user:***@mcp.example.test/mcp?key=***&v=***"
    payload = servers_payload(entries, include_tools=False)
    assert "secret" not in json.dumps(payload)
    assert "secret" not in " ".join(format_servers(entries, include_tools=False))


def test_attach_tools_lists_tools_and_per_server_errors() -> None:
    good_tool = SimpleNamespace(name="mcp__docs__search", description="Search the docs")
    client = FakeMCPClient(
        {"docs": [good_tool], "quiet": []},
        errors={"broken": "connection refused"},
    )
    selection = selection_with(
        client=client,
        servers={
            "docs": {"transport": "streamable-http", "url": "https://example.test/mcp"},
            "quiet": {"transport": "streamable-http", "url": "https://quiet.test/mcp"},
            "broken": {"transport": "stdio", "command": "missing"},
        },
        provenance={
            "docs": MCPServerProvenance("docs", "explicit", None),
            "quiet": MCPServerProvenance("quiet", "explicit", None),
            "broken": MCPServerProvenance("broken", "explicit", None),
        },
    )

    entries = asyncio.run(attach_tools(selection, list_servers(selection)))

    assert client.started is True
    assert client.closed is True
    by_name = {entry.name: entry for entry in entries}
    assert by_name["docs"].tools == (ToolEntry(name="search", description="Search the docs"),)
    assert by_name["docs"].error is None
    assert by_name["quiet"].tools == ()
    assert by_name["broken"].error == "connection refused"
    assert format_servers(entries, include_tools=True) == [
        "docs  streamable-http  https://example.test/mcp  (config)",
        "  search  Search the docs",
        "quiet  streamable-http  https://quiet.test/mcp  (config)",
        "  (no tools)",
        "broken  stdio  missing  (config)",
        "  error: connection refused",
    ]
    payload = servers_payload(entries, include_tools=True)["servers"]
    assert payload[2] == {
        "name": "broken",
        "transport": "stdio",
        "command": "missing",
        "args": [],
        "source": "config",
        "path": None,
        "error": "connection refused",
    }
    assert payload[0]["tools"] == [{"name": "search", "description": "Search the docs"}]
    assert payload[1]["tools"] == []


def test_attach_tools_without_a_client_returns_the_entries() -> None:
    entry = ServerEntry(name="inline", transport="stdio", command="echo", source="config")
    selection = selection_with()

    assert asyncio.run(attach_tools(selection, [entry])) == [entry]
