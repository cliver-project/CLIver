"""Read-only listings of CLIver's effective skills and MCP servers.

``list_skills`` uses the same sources and override order as the agent's
skill manager.  ``list_servers`` reflects the servers ``create_mcp_client``
selected; ``attach_tools`` is the opt-in connection pass that starts those
servers and records each one's tools (or start error) without failing the
whole listing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import parse_qsl, quote, urlsplit, urlunsplit

from cliver_core.util import exception_detail

from cliver.config import CLIConfig, MCPSelection
from cliver.skills import create_skill_manager, default_skill_sources, source_for_skill

__all__ = [
    "ServerEntry",
    "SkillEntry",
    "ToolEntry",
    "attach_tools",
    "format_servers",
    "format_skills",
    "list_servers",
    "list_skills",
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

    def as_dict(self) -> dict:
        return {"name": self.name, "description": self.description}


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
    error: str | None = None

    @property
    def target(self) -> str:
        if self.transport == "stdio":
            return " ".join((self.command or "", *self.args)).strip()
        return self.url or ""

    @property
    def provenance(self) -> str:
        return f"{self.source}: {self.path}" if self.path else self.source

    def as_dict(self, *, include_tools: bool) -> dict:
        data: dict = {"name": self.name, "transport": self.transport}
        if self.transport == "stdio":
            data["command"] = self.command or ""
            data["args"] = list(self.args)
        else:
            data["url"] = self.url or ""
        data["source"] = self.source
        data["path"] = self.path
        if include_tools:
            if self.error is not None:
                data["error"] = self.error
            else:
                data["tools"] = [tool.as_dict() for tool in self.tools or ()]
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
                        )
                        for tool in tools
                    ),
                    error=None,
                )
            )
        return results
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


def format_servers(entries: list[ServerEntry], *, include_tools: bool) -> list[str]:
    """One block per server; ``include_tools`` adds indented tool lines."""
    if not entries:
        return ["No MCP servers configured."]
    lines = []
    for entry in entries:
        lines.append("  ".join([entry.name, entry.transport, entry.target, f"({entry.provenance})"]))
        if not include_tools:
            continue
        if entry.error is not None:
            lines.append(f"  error: {_one_line(entry.error, limit=200)}")
        elif entry.tools:
            for tool in entry.tools:
                description = _one_line(tool.description)
                lines.append(f"  {tool.name}  {description}" if description else f"  {tool.name}")
        else:
            lines.append("  (no tools)")
    return lines


def skills_payload(entries: list[SkillEntry]) -> dict:
    return {"skills": [entry.as_dict() for entry in entries]}


def servers_payload(entries: list[ServerEntry], *, include_tools: bool) -> dict:
    return {"servers": [entry.as_dict(include_tools=include_tools) for entry in entries]}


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
