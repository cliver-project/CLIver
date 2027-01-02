"""Application-side wiring for the CLI.

The core stays config-free: this module supplies CLIver's conventions — the
skill discovery sources, the builtin toolset, the identity prompt, the model
endpoint from environment variables, and the interactive permission callback.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TextIO

from cliver_core import AgentCore, CLIverTool, Decision, ModelBinding, ModelBindings, ToolCallContext, presets
from cliver_core.events import InferenceEvent, InferenceEventType, ToolEvent, ToolEventType
from cliver_core.local import LocalSystemOneProvider, local_system_one
from cliver_core.provider.providers import API_KEY_ENV
from cliver_core.system_one import SystemOnePolicy
from cliver_core.system_one.selector import SystemOneSelector
from cliver_core.tools import discover_builtin_tools

from cliver.media_tools import build_media_tools
from cliver.paths import get_config_dir
from cliver.skills import create_skill_manager

__all__ = [
    "build_agent",
    "llm_binding_from_env",
    "load_environment",
    "make_event_logger",
    "make_permission_callback",
    "selector_from_env",
    "system_one_binding_from_env",
    "system_one_policy_from_env",
]


def _parse_env_file(env_file: Path) -> dict[str, str]:
    """Parse the simple ``KEY=VALUE`` subset the CLI documents for ``.env``.

    Blank lines and lines starting with ``#`` are ignored, an ``export``
    prefix is allowed, and single or double quotes are stripped from a value.
    An unquoted value loses a trailing `` # comment``.  No variable expansion,
    escaping, or multi-line values — keep ``{config_dir}/.env`` simple.
    """
    values: dict[str, str] = {}
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not key:
            continue
        value = value.strip()
        if value[:1] in {'"', "'"}:
            end = value.find(value[0], 1)
            value = value[1:end] if end != -1 else value[1:]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        values[key] = value
    return values


def load_environment(config_dir: Path | None = None) -> None:
    """Load ``{config_dir}/.env`` without overriding the process environment."""
    config_path = get_config_dir() if config_dir is None else Path(config_dir).expanduser()
    env_file = config_path / ".env"
    if env_file.is_file():
        for key, value in _parse_env_file(env_file).items():
            os.environ.setdefault(key, value)


def _env_file(values: Mapping[str, str]) -> Path:
    """The settings file the CLI loads at startup."""
    return get_config_dir(env=values) / ".env"


def llm_binding_from_env(
    env: Mapping[str, str] | None = None,
    *,
    model: str | None = None,
    provider: str | None = None,
    base_url: str | None = None,
    protocol: str | None = None,
    api_key: str | None = None,
) -> ModelBinding:
    """Build the chat binding from explicit values, then ``CLIVER_*`` variables.

    A known ``provider`` supplies its default ``base_url``; otherwise an
    explicit ``base_url`` is required.  A provider with a conventional key
    variable requires that key.  Missing settings are reported together,
    naming the flag and environment variable for each.
    """
    values = os.environ if env is None else env

    resolved_model = model or values.get("CLIVER_MODEL", "")
    resolved_provider = provider if provider is not None else values.get("CLIVER_PROVIDER", "")
    resolved_base_url = base_url if base_url is not None else values.get("CLIVER_BASE_URL", "")

    missing: list[str] = []
    if not resolved_model:
        missing.append("model (--model or CLIVER_MODEL)")
    if not resolved_provider and not resolved_base_url:
        missing.append("endpoint (--provider or --base-url, or CLIVER_PROVIDER / CLIVER_BASE_URL)")
    if missing:
        raise ValueError(
            "CLIver is not configured: missing "
            + " and ".join(missing)
            + f". Add these settings to the environment or to {_env_file(values)}."
        )

    resolved_protocol = protocol or values.get("CLIVER_PROTOCOL", "openai")
    resolved_api_key = api_key if api_key is not None else values.get("CLIVER_API_KEY", "")
    brand = (resolved_provider or "").strip().lower()
    if not resolved_api_key:
        key_vars = API_KEY_ENV.get(brand, ())
        resolved_api_key = next((values[name] for name in key_vars if values.get(name)), "")
        if not resolved_api_key and key_vars:
            names = " or ".join(("CLIVER_API_KEY", *key_vars))
            raise ValueError(
                f"The {brand} provider needs an API key: set {names} in the environment or in {_env_file(values)}."
            )
        if not resolved_api_key:
            raise ValueError(
                "No API key configured: set CLIVER_API_KEY (any non-empty value works for an "
                f"endpoint that needs no auth) in the environment or in {_env_file(values)}."
            )

    return ModelBinding.llm(
        model=resolved_model,
        api_key=resolved_api_key,
        base_url=resolved_base_url,
        protocol=resolved_protocol,
        provider_name=resolved_provider or None,
    )


def system_one_binding_from_env(env: Mapping[str, str] | None = None) -> ModelBinding | None:
    """Build the System One decision binding from ``CLIVER_SYSTEM_ONE_*``.

    Returns ``None`` when no System One model is configured.  ``PROVIDER`` is
    ``bailian`` (needs ``WORKSPACE_ID``; ``REGION`` defaults to
    ``cn-beijing``), ``typesafe``, or ``laya`` (a local checkpoint, default
    backend ``laya``; ``DEVICE`` and ``MAX_LEN`` tune it).  A custom HTTP
    endpoint using the shared ``/v1/systemone`` wire sets ``BASE_URL`` and
    leaves ``PROVIDER`` unset.

    ``MODEL`` is optional for the hosted ``bailian`` and ``typesafe`` presets
    (they pin ``decision-model-preview`` and ``jev-latest``) and required for
    ``laya`` (a checkpoint) and a custom ``BASE_URL`` (no backend identity to
    derive a default from).

    The key is ``CLIVER_SYSTEM_ONE_API_KEY`` or the provider's conventional
    variable (``DASHSCOPE_API_KEY`` / ``TYPESAFE_API_KEY``).
    """
    values = os.environ if env is None else env
    model = values.get("CLIVER_SYSTEM_ONE_MODEL", "").strip()
    provider = values.get("CLIVER_SYSTEM_ONE_PROVIDER", "").strip().lower()
    base_url = values.get("CLIVER_SYSTEM_ONE_BASE_URL", "").strip()
    if not model and not provider and not base_url:
        return None

    if provider == "laya":
        if not model:
            raise ValueError(
                "CLIVER_SYSTEM_ONE_MODEL is required for the laya provider "
                "(a checkpoint name, a repository id, or 'auto')."
            )
        max_len_raw = values.get("CLIVER_SYSTEM_ONE_MAX_LEN", "").strip()
        provider_obj = LocalSystemOneProvider(
            model=model,
            backend="laya",
            device=values.get("CLIVER_SYSTEM_ONE_DEVICE", "").strip() or "auto",
            max_length=_env_int(values, "CLIVER_SYSTEM_ONE_MAX_LEN", 0, minimum=1) if max_len_raw else None,
        )
        return local_system_one(provider=provider_obj)

    if provider == "bailian":
        workspace_id = values.get("CLIVER_SYSTEM_ONE_WORKSPACE_ID", "").strip()
        if not workspace_id and not base_url:
            raise ValueError("bailian requires CLIVER_SYSTEM_ONE_WORKSPACE_ID (or CLIVER_SYSTEM_ONE_BASE_URL).")
        bailian_options: dict[str, str] = {}
        if model:
            bailian_options["model"] = model
        return presets.bailian_system_one(
            workspace_id=workspace_id,
            api_key=_system_one_api_key(values, "dashscope"),
            region=values.get("CLIVER_SYSTEM_ONE_REGION", "").strip() or "cn-beijing",
            base_url=base_url,
            **bailian_options,
        )

    if provider == "typesafe":
        typesafe_options: dict[str, str] = {}
        if model:
            typesafe_options["model"] = model
        return presets.typesafe_system_one(
            api_key=_system_one_api_key(values, "typesafe"),
            base_url=base_url,
            **typesafe_options,
        )

    if provider:
        raise ValueError(
            f"unknown System One provider {provider!r}: use bailian, typesafe, or laya "
            "(a custom endpoint sets CLIVER_SYSTEM_ONE_BASE_URL and leaves the provider unset)."
        )
    if not base_url:
        raise ValueError(
            "a System One endpoint is required: set CLIVER_SYSTEM_ONE_PROVIDER "
            "(bailian/typesafe/laya) or CLIVER_SYSTEM_ONE_BASE_URL."
        )
    if not model:
        raise ValueError(
            "CLIVER_SYSTEM_ONE_MODEL is required for a custom System One endpoint (CLIVER_SYSTEM_ONE_BASE_URL)."
        )
    return ModelBinding.system_one(
        model=model,
        api_key=_system_one_api_key(values, None) or "",
        base_url=base_url,
    )


def selector_from_env(
    system_one_binding: ModelBinding | None,
    env: Mapping[str, str] | None = None,
) -> SystemOneSelector | None:
    """Build the legacy candidate selector when ``CLIVER_SELECTOR`` is on.

    Kept for callers that still mount ``SystemOneSelector`` as
    ``candidate_selector``.  The CLI uses :func:`system_one_policy_from_env`
    with the core auto decision path instead.
    """
    values = os.environ if env is None else env
    if not _env_bool(values, "CLIVER_SELECTOR", False):
        return None
    if system_one_binding is None:
        print(
            "warning: CLIVER_SELECTOR is on but no System One model is configured; "
            "set CLIVER_SYSTEM_ONE_PROVIDER (bailian/typesafe/laya, or a custom "
            "CLIVER_SYSTEM_ONE_BASE_URL plus MODEL) to enable selection.",
            file=sys.stderr,
        )
        return None

    timeout_raw = values.get("CLIVER_SELECTOR_TIMEOUT", "").strip()
    return SystemOneSelector(
        binding=system_one_binding,
        min_tools=_env_int(values, "CLIVER_SELECTOR_MIN_TOOLS", 20),
        min_skills=_env_int(values, "CLIVER_SELECTOR_MIN_SKILLS", 20),
        top_k_tools=_env_int(values, "CLIVER_SELECTOR_TOP_K_TOOLS", 10, minimum=1),
        top_k_skills=_env_int(values, "CLIVER_SELECTOR_TOP_K_SKILLS", 5, minimum=1),
        chunk_size=_env_int(values, "CLIVER_SELECTOR_CHUNK_SIZE", 20, minimum=1),
        shortlist=_env_int(values, "CLIVER_SELECTOR_SHORTLIST", 12, minimum=1),
        # The close read sharpens hosted models (Bailian/Jev) but a local laya
        # model ranks better from the wide pass: its full-detail Choice is
        # noisy and its Noul gate saturates.  Explicit env still wins.
        close_read=_env_bool(values, "CLIVER_SELECTOR_CLOSE_READ", system_one_binding.protocol != "local"),
        fit_threshold=_env_float(values, "CLIVER_SELECTOR_FIT_THRESHOLD", 0.3),
        timeout=_env_positive_float(values, "CLIVER_SELECTOR_TIMEOUT") if timeout_raw else None,
    )


def system_one_policy_from_env(
    system_one_binding: ModelBinding | None,
    env: Mapping[str, str] | None = None,
) -> SystemOnePolicy | None:
    """Build the core System One decision policy when ``CLIVER_SELECTOR`` is on.

    Thresholds mirror the policy defaults (3 servers / 10 tools / 5 skills):
    a stage decides only when candidates exceed its threshold, so small
    inventories skip the decision model.  ``CLIVER_SELECTOR_CLOSE_READ``
    defaults to the binding's protocol behavior (off for local laya, on for
    HTTP) via the policy's ``None``.
    """
    values = os.environ if env is None else env
    if not _env_bool(values, "CLIVER_SELECTOR", False):
        return None
    if system_one_binding is None:
        print(
            "warning: CLIVER_SELECTOR is on but no System One model is configured; "
            "set CLIVER_SYSTEM_ONE_PROVIDER (bailian/typesafe/laya, or a custom "
            "CLIVER_SYSTEM_ONE_BASE_URL plus MODEL) to enable selection.",
            file=sys.stderr,
        )
        return None

    close_raw = values.get("CLIVER_SELECTOR_CLOSE_READ", "").strip()
    timeout_raw = values.get("CLIVER_SELECTOR_TIMEOUT", "").strip()
    return SystemOnePolicy(
        min_mcp_servers=_env_int(values, "CLIVER_SELECTOR_MIN_SERVERS", 3),
        min_tools=_env_int(values, "CLIVER_SELECTOR_MIN_TOOLS", 10),
        min_skills=_env_int(values, "CLIVER_SELECTOR_MIN_SKILLS", 5),
        top_k_mcp_servers=_env_int(values, "CLIVER_SELECTOR_TOP_K_SERVERS", 3, minimum=1),
        top_k_tools=_env_int(values, "CLIVER_SELECTOR_TOP_K_TOOLS", 10, minimum=1),
        top_k_skills=_env_int(values, "CLIVER_SELECTOR_TOP_K_SKILLS", 5, minimum=1),
        chunk_size=_env_int(values, "CLIVER_SELECTOR_CHUNK_SIZE", 20, minimum=1),
        shortlist=_env_int(values, "CLIVER_SELECTOR_SHORTLIST", 12, minimum=1),
        close_read=_env_bool(values, "CLIVER_SELECTOR_CLOSE_READ", False) if close_raw else None,
        fit_threshold=_env_float(values, "CLIVER_SELECTOR_FIT_THRESHOLD", 0.3),
        timeout=_env_positive_float(values, "CLIVER_SELECTOR_TIMEOUT") if timeout_raw else None,
    )


def build_agent(
    binding: ModelBinding | ModelBindings,
    *,
    cwd: Path | None = None,
    config_dir: Path | None = None,
    home: Path | None = None,
    permission_callback=None,
    on_event=None,
    system_one_binding: ModelBinding | None = None,
    candidate_selector=None,
    use_system_one: bool = False,
    system_one_policy: SystemOnePolicy | None = None,
    mcp_client=None,
    skill_sources: Iterable[str | Path] = (),
    web_tools: Iterable[CLIverTool] = (),
) -> AgentCore:
    """Build an ``AgentCore`` with CLIver's tools, skills, and identity.

    *binding* is a single chat binding (the legacy shape) or a full
    :class:`ModelBindings` carrying several purposes.  *system_one_binding* is
    only used with the single-binding form.  *mcp_client* is injected as-is;
    the caller owns its lifecycle.  Media tools are registered for each purpose
    bound on *bindings* (``image``, ``video``, ``tts``/``audio``, ``asr``).
    *web_tools* replaces the builtin ``WebSearch`` / ``WebFetch`` definitions
    with provider-bound versions (see :func:`cliver.web_tools.build_web_tools`).
    """
    working_dir = Path.cwd() if cwd is None else Path(cwd)
    bindings = _as_bindings(binding, system_one_binding)
    agent = AgentCore(
        bindings,
        builtin_tools=discover_builtin_tools(),
        mcp_client=mcp_client,
        skill_manager=create_skill_manager(
            config_dir=config_dir,
            cwd=working_dir,
            home=home,
            extra_sources=skill_sources,
        ),
        permission_callback=permission_callback,
        candidate_selector=candidate_selector,
        use_system_one=use_system_one,
        system_one_policy=system_one_policy,
        on_event=on_event,
        builtin_system_prompt=_system_prompt(working_dir),
    )
    agent.tool_registry.register_all(build_media_tools(agent, bindings))
    agent.tool_registry.register_all(list(web_tools))
    return agent


def _as_bindings(
    binding: ModelBinding | ModelBindings,
    system_one_binding: ModelBinding | None,
) -> ModelBindings:
    """Normalize the two accepted ``build_agent`` shapes into ``ModelBindings``."""
    if isinstance(binding, ModelBindings):
        if system_one_binding is not None and binding.system_one is None:
            binding.system_one = system_one_binding
        return binding
    if not isinstance(binding, ModelBinding):
        raise TypeError(f"build_agent needs a ModelBinding or ModelBindings (got {type(binding).__name__})")
    mounts: dict[str, ModelBinding] = {"llm": binding}
    if system_one_binding is not None:
        mounts["system_one"] = system_one_binding
    return ModelBindings(**mounts)


# ── Environment helpers ─────────────────────────────────────


def _env_int(values: Mapping[str, str], name: str, default: int, *, minimum: int = 0) -> int:
    raw = values.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        number = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer (got {raw!r}).") from exc
    if number < minimum:
        raise ValueError(f"{name} must be >= {minimum} (got {number}).")
    return number


def _env_float(values: Mapping[str, str], name: str, default: float) -> float:
    raw = values.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number (got {raw!r}).") from exc


def _env_positive_float(values: Mapping[str, str], name: str) -> float | None:
    raw = values.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        number = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number (got {raw!r}).") from exc
    if number <= 0:
        raise ValueError(f"{name} must be positive (got {number}).")
    return number


def _env_bool(values: Mapping[str, str], name: str, default: bool) -> bool:
    raw = values.get(name)
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean (got {raw!r}).")


def _system_one_api_key(values: Mapping[str, str], brand: str | None) -> str | None:
    """Explicit key first, then the provider's conventional variable."""
    explicit = values.get("CLIVER_SYSTEM_ONE_API_KEY")
    if explicit is not None:
        return explicit
    if brand is None:
        return None
    return next(
        (values[name] for name in API_KEY_ENV.get(brand, ()) if values.get(name)),
        None,
    )


def make_permission_callback(*, assume_yes: bool = False):
    """Return the ASK-tool gate used by the one-shot CLI.

    ``--yes`` approves everything.  Otherwise an interactive terminal is
    prompted, and a non-interactive run denies with a hint instead of hanging.
    """

    async def decide(context: ToolCallContext) -> Decision:
        if assume_yes:
            return Decision.allow()
        if not sys.stdin.isatty():
            return Decision.deny("non-interactive session; rerun with --yes to approve tool calls")
        answer = await asyncio.to_thread(input, f"Allow {context.tool_name}? [y/N] ")
        if answer.strip().lower() in {"y", "yes"}:
            return Decision.allow()
        return Decision.deny("user denied the tool call")

    return decide


def make_event_logger(stream: TextIO | None = None):
    """Return an event handler that reports tool activity on stderr."""

    output = sys.stderr if stream is None else stream

    def write(line: str) -> None:
        print(line, file=output, flush=True)

    async def log(event: InferenceEvent | ToolEvent) -> None:
        if isinstance(event, ToolEvent):
            if event.event is ToolEventType.START:
                args = _tool_args_summary(event.args)
                write(f"[tool] {event.tool_name}{' ' + args if args else ''} ...")
            elif event.event is ToolEventType.END:
                duration = f" ({event.duration_ms:.0f} ms)" if event.duration_ms is not None else ""
                result = event.result or ""
                error = _tool_error_text(result)
                if error is not None and not error.startswith("Permission denied"):
                    write(f"[tool] {event.tool_name} failed: {_one_line(error)}{duration}")
                else:
                    summary = "" if error is not None else _tool_result_summary(result)
                    suffix = f": {summary}" if summary else ""
                    write(f"[tool] {event.tool_name} done{duration}{suffix}")
            elif event.event is ToolEventType.ERROR:
                write(f"[tool] {event.tool_name} failed: {_one_line(event.error or 'unknown error')}")
            elif event.event is ToolEventType.PERMISSION_DENIED:
                write(f"[tool] {event.tool_name} denied: {_one_line(event.error or 'denied')}")
        elif event.event is InferenceEventType.ERROR:
            error = (event.data or {}).get("error", "unknown error")
            write(f"[llm] error: {_one_line(str(error))}")

    return log


def _tool_args_summary(args: dict | None, limit: int = 160) -> str:
    """Compact single-line rendering of tool arguments for the event log."""
    if not args:
        return ""
    try:
        text = json.dumps(args, ensure_ascii=False, default=str, separators=(",", ":"))
    except (TypeError, ValueError):
        text = str(args)
    return _one_line(text, limit=limit)


def _tool_error_text(result: str) -> str | None:
    """Extract the message when a tool returned an error result."""
    prefix = "Error: "
    if result.startswith(prefix):
        return result[len(prefix) :].strip()
    return None


def _tool_result_summary(result: str, limit: int = 140) -> str:
    """First non-empty line of a tool result, sanitized and bounded."""
    for line in result.splitlines():
        line = line.strip()
        if line:
            return _one_line(line, limit=limit)
    return ""


def _one_line(text: str, limit: int = 200) -> str:
    collapsed = " ".join(text.split())
    collapsed = "".join(ch if ch.isprintable() else " " for ch in collapsed)
    if len(collapsed) > limit:
        collapsed = collapsed[: limit - 1] + "…"
    return collapsed


def _system_prompt(cwd: Path) -> str:
    return (
        "You are CLIver, a terminal AI assistant. Use the available tools to inspect the "
        "workspace and do work accurately; prefer reading files over guessing. When a task "
        "needs current or external web information, use WebSearch if it is available and "
        "WebFetch to read a specific URL; do not scrape search engines. When a task "
        "matches an available skill, activate it before proceeding. "
        f"The current working directory is {cwd}."
    )
