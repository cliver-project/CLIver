"""CLIverTool and the @tool decorator — no langchain dependency."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import types
from pathlib import Path
from typing import Any, Awaitable, Callable, Union, get_args, get_origin

from pydantic import BaseModel

logger = logging.getLogger(__name__)


# ── JSON Schema helpers ────────────────────────────────────────

_UNION_ORIGINS = (Union, types.UnionType)


def _python_type_to_json_schema(annotation) -> dict:
    """Map a Python type hint to a JSON Schema type dict."""
    origin = get_origin(annotation)
    args = get_args(annotation)

    # Optional[X] (typing.Union[X, None] and PEP 604 X | None) reduces to
    # the non-None type; wider unions become anyOf.
    if origin in _UNION_ORIGINS:
        non_none = [arg for arg in args if arg is not type(None)]
        if len(non_none) == 1:
            return _python_type_to_json_schema(non_none[0])
        if not non_none:
            return {"type": "null"}
        return {"anyOf": [_python_type_to_json_schema(arg) for arg in non_none]}

    if annotation is str:
        return {"type": "string"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is Path:
        return {"type": "string", "format": "path"}
    if annotation is type(None):
        return {"type": "null"}
    if annotation is dict:
        return {"type": "object"}
    if annotation is list:
        return {"type": "array"}

    if origin is list:
        item_schema = _python_type_to_json_schema(args[0]) if args else {}
        return {"type": "array", "items": item_schema}

    if origin is dict:
        return {"type": "object"}

    return {"type": "string"}  # fallback


def _is_optional(annotation) -> bool:
    """Check if a type hint is Optional[X] (i.e., allows None)."""
    if annotation is type(None):
        return True
    if get_origin(annotation) in _UNION_ORIGINS:
        return type(None) in get_args(annotation)
    return False


# ── CLIverTool ─────────────────────────────────────────────────


class CLIverTool(BaseModel):
    """A tool definition — what the LLM sees + how to execute it.

    ``execute`` is a synchronous callable returning ``list[dict]`` — the
    universal entry point (direct callers and the CLI use it).  An async tool
    also carries ``execute_async``, its native coroutine factory.  AgentCore
    awaits that on its own event loop, so async tools can use loop-bound
    resources and a timeout/cancellation reaches them.  Sync tools run via
    ``asyncio.to_thread()``, off the loop.
    """

    name: str
    description: str  # one-liner for LLM tool schema
    long_description: str | None = None  # full docstring, for humans / help
    parameters: dict[str, Any]  # JSON Schema
    execute: Callable[..., list[dict]]
    #: Present for ``@tool`` async functions: returns the tool's coroutine.
    execute_async: Callable[..., Awaitable[list[dict]]] | None = None
    # Permission category hint: "safe" tools run without consulting the
    # permission callback; "mutating" (the fail-closed default) tools ask.
    safety: str = "mutating"
    # Where the tool lives: "local" (executed in-process) or "mcp" (routed
    # through the agent's MCP client).  Routing follows this identity, never
    # the tool's name — a local tool may legitimately be called anything,
    # including a name that starts with ``mcp__``.
    origin: str = "local"

    model_config = {"arbitrary_types_allowed": True}

    def to_openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_anthropic_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }


# ── Decorator ──────────────────────────────────────────────────


def tool(
    *,
    name: str | None = None,
    description: str = "",
    safety: str = "mutating",
) -> Callable:
    """Decorator: convert a sync or async function into a CLIverTool.

    JSON Schema for ``parameters`` is auto-generated from Python type hints.
    The function's docstring becomes ``long_description``.

    Sync functions are wrapped so ``execute`` is always synchronous.
    Async functions are wrapped via ``asyncio.run()`` — AgentCore calls
    ``execute`` via ``asyncio.to_thread()``, so each tool invocation
    gets its own event loop on a fresh thread.

    Example:

        @tool(description="Read a file from disk.")
        def read_file(path: str, offset: int = 0) -> list[dict]:
            \"\"\"Read a file from the local filesystem.

            Args:
                path: Path to read, relative to working directory.
                offset: Line number to start from (0-indexed).
            \"\"\"
            lines = Path(path).read_text().splitlines()
            if offset:
                lines = lines[offset:]
            return [{"text": "\\n".join(lines)}]
    """

    def decorator(fn):
        sig = inspect.signature(fn)

        # Build JSON Schema properties from type hints
        properties = {}
        required = []
        for param_name, param in sig.parameters.items():
            if param.annotation is inspect.Parameter.empty:
                properties[param_name] = {"type": "string"}
                required.append(param_name)
                continue

            properties[param_name] = _python_type_to_json_schema(param.annotation)
            if param.default is inspect.Parameter.empty and not _is_optional(param.annotation):
                required.append(param_name)

        parameters: dict[str, Any] = {
            "type": "object",
            "properties": properties,
        }
        if required:
            parameters["required"] = required

        # Normalize execute to sync, with argument coercion.  Async tools also
        # expose their native coroutine factory for AgentCore to await on its
        # own loop; `execute` stays available for direct synchronous callers.
        tool_name = name or fn.__name__
        accepted = {
            param_name
            for param_name, param in sig.parameters.items()
            if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        required = {
            param_name
            for param_name, param in sig.parameters.items()
            if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            and param.default is inspect.Parameter.empty
        }
        accepts_var_kw = any(param.kind is inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values())

        def _invalid_args_error(kwargs: dict[str, Any]) -> list[dict] | None:
            """Reject unknown/missing arguments as a tool error, never a TypeError."""
            problems: list[str] = []
            if not accepts_var_kw:
                unknown = sorted(set(kwargs) - accepted)
                if unknown:
                    problems.append(f"unexpected argument(s): {', '.join(unknown)}")
            missing = sorted(required - set(kwargs))
            if missing:
                problems.append(f"missing required argument(s): {', '.join(missing)}")
            if not problems:
                return None
            allowed = ", ".join(sorted(accepted)) or "(none)"
            return [{"error": f"{tool_name}: {'; '.join(problems)}. Allowed arguments: {allowed}."}]

        execute_async = None
        if inspect.iscoroutinefunction(fn):

            def _execute_sync(**kwargs):
                error = _invalid_args_error(kwargs)
                if error is not None:
                    return error
                return asyncio.run(fn(**_coerce_args(parameters, kwargs)))

            async def _execute_async(**kwargs):
                error = _invalid_args_error(kwargs)
                if error is not None:
                    return error
                return await fn(**_coerce_args(parameters, kwargs))

            execute = _execute_sync
            execute_async = _execute_async
        else:

            def _execute_coerced(**kwargs):
                error = _invalid_args_error(kwargs)
                if error is not None:
                    return error
                return fn(**_coerce_args(parameters, kwargs))

            execute = _execute_coerced

        return CLIverTool(
            name=tool_name,
            description=description or _first_line(inspect.getdoc(fn) or ""),
            long_description=inspect.getdoc(fn),
            parameters=parameters,
            execute=execute,
            execute_async=execute_async,
            safety=safety,
        )

    return decorator


def _coerce_int(value: Any) -> int:
    """Best-effort int conversion for model-supplied values.

    Accepts ints, integral floats, and strings like "100", " 100 ", "1,000",
    or "100.0".  Raises ValueError/TypeError when the value is not integral
    so ``_coerce_args`` can keep the original for the tool to validate.
    """
    if isinstance(value, bool):
        raise TypeError("boolean is not an integer argument")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        raise ValueError(f"{value!r} is not an integer")
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if not text:
            raise ValueError("empty string is not an integer")
        try:
            return int(text)
        except ValueError:
            number = float(text)
            if number.is_integer():
                return int(number)
            raise
    raise TypeError(f"{type(value).__name__} is not an integer")


def _coerce_args(parameters: dict, kwargs: dict) -> dict:
    """Coerce argument values to match JSON Schema types.

    LLMs sometimes pass "100" instead of 100 for integer params.
    This prevents TypeErrors at runtime.
    """
    props = parameters.get("properties", {})
    coerced = {}
    for key, value in kwargs.items():
        schema = props.get(key, {})
        json_type = schema.get("type", "string")
        try:
            if json_type == "integer" and not isinstance(value, int):
                coerced[key] = _coerce_int(value)
            elif json_type == "number" and not isinstance(value, (int, float)):
                coerced[key] = float(str(value).strip().replace(",", ""))
            elif json_type == "boolean" and not isinstance(value, bool):
                coerced[key] = str(value).strip().lower() in ("true", "1", "yes")
            elif json_type == "array" and isinstance(value, str):
                parsed = json.loads(value)
                coerced[key] = parsed if isinstance(parsed, list) else value
            else:
                coerced[key] = value
        except (ValueError, TypeError):
            coerced[key] = value  # keep original on coercion failure
    return coerced


def _first_line(text: str) -> str:
    """Extract the first non-empty line of a docstring."""
    for line in text.strip().splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


# ── Tool Registry ──────────────────────────────────────────────


class ToolRegistry:
    """Registry for builtin CLIverTools — registration is enablement."""

    def __init__(self, tools: list[CLIverTool] | None = None):
        self._by_name: dict[str, CLIverTool] = {}
        if tools:
            for t in tools:
                self._by_name[t.name] = t

    def register(self, tool: CLIverTool) -> None:
        self._by_name[tool.name] = tool

    def register_all(self, tools: list[CLIverTool]) -> None:
        for t in tools:
            self._by_name[t.name] = t

    @property
    def all_tools(self) -> list[CLIverTool]:
        """Get registered tools (to send to LLM), sorted by name."""
        return sorted(self._by_name.values(), key=lambda t: t.name)

    def get(self, name: str) -> CLIverTool | None:
        return self._by_name.get(name)

    @property
    def tool_names(self) -> list[str]:
        return [t.name for t in self.all_tools]


# ── Auto-discovery ────────────────────────────────────────────


def discover_builtin_tools() -> list[CLIverTool]:
    """Return the builtin tools that ship with cliver-core."""
    from cliver_core.tools import discover_builtin_tools as _discover

    return _discover()
