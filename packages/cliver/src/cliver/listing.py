"""Read-only listings and inspection helpers for skills and MCP servers.

``list_skills`` uses the same sources and override order as the agent's
skill manager.  ``list_servers`` reflects the servers ``create_mcp_client``
selected.  ``attach_tools``, ``attach_resources``, and ``attach_prompts``
are the opt-in connection passes that record metadata (or per-server
errors) without failing the whole listing.  The direct helpers connect for
one tool call, resource read, or prompt render and always close the client.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import parse_qsl, quote, urlsplit, urlunsplit

from cliver_core.mcp import MCPClient
from cliver_core.util import exception_detail

from cliver.config import CLIConfig, MCPSelection
from cliver.skills import create_skill_manager, default_skill_sources, source_for_skill

__all__ = [
    "ServerEntry",
    "SkillEntry",
    "ToolEntry",
    "attach_prompts",
    "attach_resources",
    "attach_tools",
    "call_server_tool",
    "format_servers",
    "format_skills",
    "list_servers",
    "list_skills",
    "narrow_selection",
    "read_server_resource",
    "render_server_prompt",
    "servers_payload",
    "skills_payload",
]


@dataclass(frozen=True)
class SkillEntry:
    name: str
    description: str
    source: str
    path: str

    def as_dict(self) -> dict:
        return {"name": self.name, "description": self.description, "source": self.source, "path": self.path}


@dataclass(frozen=True)
class ToolEntry:
    name: str
    description: str
    input_schema: dict | None = None

    def as_dict(self) -> dict:
        data = {"name": self.name, "description": self.description}
        if self.input_schema is not None:
            data["input_schema"] = self.input_schema
        return data


@dataclass(frozen=True)
class ServerEntry:
    name: str
    transport: str
    source: str
    path: str | None = None
    command: str | None = None
    args: tuple[str, ...] = ()
    url: str | None = None
    tools: tuple[ToolEntry, ...] | None = None
    resources: tuple[dict, ...] | None = None
    prompts: tuple[dict, ...] | None = None
    error: str | None = None

    @property
    def target(self) -> str:
        if self.transport == "stdio":
            return " ".join((self.command or "", *self.args)).strip()
        return self.url or ""

    @property
    def provenance(self) -> str:
        return f"{self.source}: {self.path}" if self.path else self.source

    def as_dict(
        self,
        *,
        include_tools: bool = False,
        include_resources: bool = False,
        include_prompts: bool = False,
    ) -> dict:
        data: dict = {"name": self.name, "transport": self.transport}
        if self.transport == "stdio":
            data["command"] = self.command or ""
            data["args"] = list(self.args)
        else:
            data["url"] = self.url or ""
        data["source"] = self.source
        data["path"] = self.path
        sections = (
            (include_tools, "tools", [tool.as_dict() for tool in self.tools or ()]),
            (include_resources, "resources", [dict(item) for item in self.resources or ()]),
            (include_prompts, "prompts", [dict(item) for item in self.prompts or ()]),
        )
        for include, key, values in sections:
            if not include:
                continue
            if self.error is not None:
                data["error"] = self.error
            else:
                data[key] = values
        return data


def list_skills(
    config: CLIConfig,
    *,
    cwd: Path,
    home: Path | None = None,
) -> list[SkillEntry]:
    """The effective skills (after source priority) sorted by name."""
    sources = default_skill_sources(
        config_dir=config.config_dir,
        cwd=cwd,
        home=home,
        extra_sources=config.skill_sources,
    )
    manager = create_skill_manager(
        config_dir=config.config_dir,
        cwd=cwd,
        home=home,
        extra_sources=config.skill_sources,
    )
    entries = []
    for skill in manager.list_skills():
        source = source_for_skill(skill, sources)
        label = source.label if source is not None else (skill.source or "unknown")
        entries.append(
            SkillEntry(
                name=skill.name,
                description=skill.description,
                source=label,
                path=str(skill.base_dir),
            )
        )
    return sorted(entries, key=lambda entry: entry.name)


def list_servers(selection: MCPSelection) -> list[ServerEntry]:
    """The selected MCP servers with their transport, target, and origin."""
    entries = []
    for name, raw in selection.servers.items():
        transport = str(raw.get("transport", ""))
        provenance = selection.provenance.get(name)
        source = provenance.source if provenance is not None else "unknown"
        if source == "explicit":
            source = "config"
        path = str(provenance.path) if provenance is not None and provenance.path is not None else None
        if transport == "stdio":
            entries.append(
                ServerEntry(
                    name=name,
                    transport=transport,
                    source=source,
                    path=path,
                    command=str(raw.get("command", "")),
                    args=tuple(str(arg) for arg in (raw.get("args") or ())),
                )
            )
        else:
            entries.append(
                ServerEntry(
                    name=name,
                    transport=transport,
                    source=source,
                    path=path,
                    url=_redact_url(str(raw.get("url", ""))),
                )
            )
    return entries


async def attach_tools(selection: MCPSelection, entries: list[ServerEntry]) -> list[ServerEntry]:
    """Connect to the selected servers and record each one's tools or error."""
    client = selection.client
    if client is None or not entries:
        return list(entries)
    try:
        try:
            await client.start()
        except Exception as exc:
            message = exception_detail(exc)
            return [replace(entry, tools=None, error=message) for entry in entries]
        errors = getattr(client, "start_errors", {}) or {}
        results = []
        for entry in entries:
            error = errors.get(entry.name)
            if error:
                results.append(replace(entry, tools=None, error=str(error)))
                continue
            try:
                tools = await client.get_tools([entry.name])
            except Exception as exc:
                results.append(replace(entry, tools=None, error=exception_detail(exc)))
                continue
            prefix = f"mcp__{entry.name}__"
            results.append(
                replace(
                    entry,
                    tools=tuple(
                        ToolEntry(
                            name=tool.name[len(prefix) :] if tool.name.startswith(prefix) else tool.name,
                            description=tool.description,
                            input_schema=_tool_input_schema(tool),
                        )
                        for tool in tools
                    ),
                    error=None,
                )
            )
        return results
    finally:
        await client.close()


def _tool_input_schema(tool) -> dict | None:
    parameters = getattr(tool, "parameters", None)
    return parameters if isinstance(parameters, dict) else None


async def attach_resources(selection: MCPSelection, entries: list[ServerEntry]) -> list[ServerEntry]:
    """Connect to the selected servers and record each one's resource metadata."""
    return await _attach_metadata(selection, entries, "resources")


async def attach_prompts(selection: MCPSelection, entries: list[ServerEntry]) -> list[ServerEntry]:
    """Connect to the selected servers and record each one's prompt metadata."""
    return await _attach_metadata(selection, entries, "prompts")


async def _attach_metadata(selection: MCPSelection, entries: list[ServerEntry], section: str) -> list[ServerEntry]:
    client = selection.client
    if client is None or not entries:
        return list(entries)
    try:
        try:
            items = await getattr(client, f"list_{section}")([entry.name for entry in entries])
        except Exception as exc:
            message = exception_detail(exc)
            return [replace(entry, error=message, **{section: None}) for entry in entries]
        by_server: dict[str, dict] = {}
        for item in items:
            if isinstance(item, dict):
                name = item.get("server")
                if isinstance(name, str):
                    by_server[name] = item
        results = []
        for entry in entries:
            item = by_server.get(entry.name)
            if item is None:
                results.append(replace(entry, error=None, **{section: ()}))
                continue
            if "error" in item:
                results.append(replace(entry, error=str(item["error"]), **{section: None}))
                continue
            values = item.get(section)
            if not isinstance(values, list):
                values = []
            results.append(replace(entry, error=None, **{section: tuple(values)}))
        return results
    finally:
        await client.close()


def narrow_selection(selection: MCPSelection, server: str) -> MCPSelection:
    """A copy of ``selection`` whose client only knows ``server``.

    Used for tool discovery, where ``MCPClient.start()`` starts every adapter
    it owns; metadata reads and direct calls already target one server.
    """
    if server not in selection.servers:
        raise ValueError(f"unknown MCP server '{server}'")
    if len(selection.servers) == 1:
        return selection
    servers = {server: selection.servers[server]}
    provenance = {server: selection.provenance[server]} if server in selection.provenance else {}
    client = MCPClient(servers) if selection.client is not None else None
    return MCPSelection(
        client=client,
        problems=selection.problems,
        summary=selection.summary,
        servers=servers,
        provenance=provenance,
    )


async def call_server_tool(selection: MCPSelection, server: str, tool: str, arguments: dict) -> list[dict]:
    """Call one MCP tool directly from its short server-local name."""
    client = selection.client
    if client is None:
        return [{"error": f"MCP server '{server}' is not available"}]
    try:
        return await client.call_tool(f"mcp__{server}__{tool}", arguments)
    except Exception as exc:
        return [{"error": f"MCP tool '{tool}' on server '{server}' failed: {exception_detail(exc)}"}]
    finally:
        await client.close()


async def read_server_resource(selection: MCPSelection, server: str, uri: str) -> list[dict]:
    """Read one MCP resource by URI."""
    client = selection.client
    if client is None:
        return [{"error": f"MCP server '{server}' is not available"}]
    try:
        return await client.read_resource(server, uri)
    except Exception as exc:
        return [{"error": f"MCP resource '{uri}' on server '{server}' failed: {exception_detail(exc)}"}]
    finally:
        await client.close()


async def render_server_prompt(
    selection: MCPSelection,
    server: str,
    prompt: str,
    arguments: dict[str, str] | None = None,
) -> list[dict]:
    """Render one MCP prompt with optional string arguments."""
    client = selection.client
    if client is None:
        return [{"error": f"MCP server '{server}' is not available"}]
    try:
        return await client.get_prompt(server, prompt, arguments or None)
    except Exception as exc:
        return [{"error": f"MCP prompt '{prompt}' on server '{server}' failed: {exception_detail(exc)}"}]
    finally:
        await client.close()


def format_skills(entries: list[SkillEntry]) -> list[str]:
    """One line per skill: ``name  (source)  description``."""
    if not entries:
        return ["No skills found."]
    lines = []
    for entry in entries:
        parts = [entry.name, f"({entry.source})"]
        description = _one_line(entry.description)
        if description:
            parts.append(description)
        lines.append("  ".join(parts))
    return lines


def format_servers(
    entries: list[ServerEntry],
    *,
    include_tools: bool = False,
    include_resources: bool = False,
    include_prompts: bool = False,
) -> list[str]:
    """One block per server; an include flag adds the indented metadata lines."""
    if not entries:
        return ["No MCP servers configured."]
    lines = []
    for entry in entries:
        lines.append("  ".join([entry.name, entry.transport, entry.target, f"({entry.provenance})"]))
        if not (include_tools or include_resources or include_prompts):
            continue
        if entry.error is not None:
            lines.append(f"  error: {_one_line(entry.error, limit=200)}")
        elif include_tools:
            if entry.tools:
                for tool in entry.tools:
                    description = _one_line(tool.description)
                    lines.append(f"  {tool.name}  {description}" if description else f"  {tool.name}")
            else:
                lines.append("  (no tools)")
        elif include_resources:
            if entry.resources:
                for resource in entry.resources:
                    lines.append(f"  {_format_resource(resource)}")
            else:
                lines.append("  (no resources)")
        elif include_prompts:
            if entry.prompts:
                for prompt in entry.prompts:
                    lines.append(f"  {_format_prompt(prompt)}")
            else:
                lines.append("  (no prompts)")
    return lines


def _format_resource(resource: dict) -> str:
    uri = _one_line(str(resource.get("uri", "")))
    name = str(resource.get("name", "") or "")
    mime = resource.get("mime_type") or resource.get("mimeType")
    parts = [uri]
    if name and name != uri:
        parts.append(_one_line(name))
    if mime:
        parts.append(f"({_one_line(str(mime))})")
    description = resource.get("description")
    if description:
        parts.append(_one_line(str(description)))
    return "  ".join(part for part in parts if part)


def _format_prompt(prompt: dict) -> str:
    parts = [_one_line(str(prompt.get("name", "")))]
    description = prompt.get("description")
    if description:
        parts.append(_one_line(str(description)))
    arguments = prompt.get("arguments")
    if isinstance(arguments, list):
        rendered = [_format_prompt_argument(argument) for argument in arguments if isinstance(argument, dict)]
        rendered = [item for item in rendered if item]
        if rendered:
            parts.append("args: " + ", ".join(rendered))
    return "  ".join(part for part in parts if part)


def _format_prompt_argument(argument: dict) -> str:
    name = _one_line(str(argument.get("name", "")))
    details = []
    if argument.get("required"):
        details.append("required")
    description = argument.get("description")
    if description:
        details.append(_one_line(str(description)))
    if not details:
        return name
    return f"{name} ({': '.join(details)})"


def skills_payload(entries: list[SkillEntry]) -> dict:
    return {"skills": [entry.as_dict() for entry in entries]}


def servers_payload(
    entries: list[ServerEntry],
    *,
    include_tools: bool = False,
    include_resources: bool = False,
    include_prompts: bool = False,
) -> dict:
    return {
        "servers": [
            entry.as_dict(
                include_tools=include_tools,
                include_resources=include_resources,
                include_prompts=include_prompts,
            )
            for entry in entries
        ]
    }


def _redact_url(url: str) -> str:
    """Mask query values and password userinfo — URLs often carry API keys."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    query = "&".join(f"{quote(key, safe='')}=***" for key, _ in parse_qsl(parts.query, keep_blank_values=True))
    netloc = parts.netloc
    if "@" in netloc:
        userinfo, _, host = netloc.rpartition("@")
        user, sep, _ = userinfo.partition(":")
        netloc = f"{user}:***@{host}" if sep else netloc
    return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))


def _one_line(text: str, *, limit: int = 160) -> str:
    collapsed = " ".join(text.split())
    collapsed = "".join(ch if ch.isprintable() else " " for ch in collapsed)
    if len(collapsed) > limit:
        collapsed = collapsed[: limit - 1] + "…"
    return collapsed
