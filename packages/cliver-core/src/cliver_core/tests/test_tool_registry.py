"""ToolRegistry advertising: registration is enablement.

``builtin_tools=[...]`` / ``register()`` means "this tool is on" — the
registry advertises exactly what was registered, and AgentCore can only
execute what it advertised (pinned end-to-end in ``test_chat_roundtrip``).
"""

from __future__ import annotations

import importlib
import sys

import pytest

from cliver_core.tool import CLIverTool, ToolRegistry


def _tool(name: str) -> CLIverTool:
    return CLIverTool(
        name=name,
        description=f"{name} test tool",
        parameters={"type": "object", "properties": {}},
        execute=lambda: [],
    )


def _write_tool_module(package, module: str, tool_name: str) -> None:
    (package / f"{module}.py").write_text(
        "from cliver_core.tool import tool\n"
        "\n"
        "\n"
        f"@tool(name={tool_name!r}, description='test tool')\n"
        f"def {module.lstrip('_')}() -> list[dict]:\n"
        "    return []\n"
    )


def _forget_package(name: str) -> None:
    for module_name in list(sys.modules):
        if module_name == name or module_name.startswith(f"{name}."):
            sys.modules.pop(module_name, None)


def test_discovery_scans_every_public_module(tmp_path, monkeypatch) -> None:
    package = tmp_path / "scanpkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    _write_tool_module(package, "alpha", "Alpha")
    _write_tool_module(package, "_helper", "Hidden")

    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    try:
        from cliver_core.tools import _discover

        found = _discover("scanpkg", [str(package)])
    finally:
        _forget_package("scanpkg")

    assert [tool.name for tool in found] == ["Alpha"]


def test_discovery_rejects_duplicate_tool_names(tmp_path, monkeypatch) -> None:
    package = tmp_path / "duppkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    _write_tool_module(package, "one", "Dup")
    _write_tool_module(package, "two", "Dup")

    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    try:
        from cliver_core.tools import _discover

        with pytest.raises(RuntimeError, match="duplicate builtin tool name 'Dup'"):
            _discover("duppkg", [str(package)])
    finally:
        _forget_package("duppkg")


def test_registry_advertises_every_registered_tool() -> None:
    registry = ToolRegistry([_tool("Read"), _tool("Browser"), _tool("sum")])

    assert [t.name for t in registry.all_tools] == ["Browser", "Read", "sum"]


def test_register_adds_a_tool_to_the_advertised_set() -> None:
    registry = ToolRegistry()
    registry.register(_tool("sum"))
    registry.register_all([_tool("Read")])

    assert [t.name for t in registry.all_tools] == ["Read", "sum"]


def test_discover_builtin_tools_delegates_to_the_tools_package() -> None:
    from cliver_core.tool import discover_builtin_tools
    from cliver_core.tools import discover_builtin_tools as tools_discover

    discovered = discover_builtin_tools()
    assert [tool.name for tool in discovered] == [tool.name for tool in tools_discover()]
    assert len(discovered) == 9


# ── Schema generation and argument coercion ──────────────────


def test_optional_and_union_annotations_map_to_their_inner_schema():
    from typing import Optional

    from cliver_core.tool import _is_optional, _python_type_to_json_schema

    assert _python_type_to_json_schema(Optional[int]) == {"type": "integer"}
    assert _python_type_to_json_schema(Optional[list[str]]) == {
        "type": "array",
        "items": {"type": "string"},
    }
    assert _python_type_to_json_schema(int | None) == {"type": "integer"}
    assert _python_type_to_json_schema(list[dict]) == {"type": "array", "items": {"type": "object"}}
    assert _python_type_to_json_schema(dict) == {"type": "object"}
    assert _is_optional(Optional[int])
    assert _is_optional(int | None)
    assert not _is_optional(int)


def test_builtin_optional_parameters_advertise_their_real_types():
    from cliver_core.tools import discover_builtin_tools

    tools = {tool.name: tool for tool in discover_builtin_tools()}

    assert tools["Read"].parameters["properties"]["offset"] == {"type": "integer"}
    assert tools["Read"].parameters["properties"]["limit"] == {"type": "integer"}
    assert tools["Bash"].parameters["properties"]["timeout"] == {"type": "integer"}
    assert tools["Exec"].parameters["properties"]["timeout"] == {"type": "integer"}
    assert tools["Grep"].parameters["properties"]["limit"] == {"type": "integer"}
    assert tools["LS"].parameters["properties"]["ignore"] == {"type": "array", "items": {"type": "string"}}
    assert tools["TodoWrite"].parameters["properties"]["todos"] == {
        "type": "array",
        "items": {"type": "object"},
    }


def test_coerce_args_parses_model_style_integer_and_array_strings():
    from cliver_core.tool import _coerce_args

    parameters = {
        "type": "object",
        "properties": {
            "offset": {"type": "integer"},
            "limit": {"type": "integer"},
            "ignore": {"type": "array", "items": {"type": "string"}},
        },
    }

    coerced = _coerce_args(parameters, {"offset": "1,000", "limit": "50.0", "ignore": '["*.pyc"]'})

    assert coerced == {"offset": 1000, "limit": 50, "ignore": ["*.pyc"]}


def test_coerce_args_keeps_unparseable_values_for_tool_validation():
    from cliver_core.tool import _coerce_args

    parameters = {"type": "object", "properties": {"offset": {"type": "integer"}}}

    assert _coerce_args(parameters, {"offset": "abc"}) == {"offset": "abc"}


def test_read_tool_returns_clear_errors_for_invalid_offset_and_limit(tmp_path):
    from cliver_core.tools.read_file import read_file

    path = tmp_path / "sample.txt"
    path.write_text("line one\nline two\nline three\n", encoding="utf-8")

    for kwargs in (
        {"offset": "abc"},
        {"limit": "abc"},
        {"offset": "100-200", "limit": "300-400"},
        {"offset": -1},
        {"limit": 0},
    ):
        result = read_file.execute(file_path=str(path), **kwargs)
        assert "error" in result[0], kwargs

    sliced = read_file.execute(file_path=str(path), offset="1", limit="1.0")
    assert "line two" in sliced[0]["text"]
    assert "line three" not in sliced[0]["text"]
