"""Tool argument robustness: string offsets/limits, Exec directory, extra kwargs.

Models sometimes send numeric arguments as strings and extra parameters the
tool does not declare.  These cases must return clear tool errors (or work)
rather than crashing with ``TypeError``/``ValueError``.
"""

from __future__ import annotations

import os

import pytest

from cliver_core.policy import ExecutionPolicy, policy_scope
from cliver_core.tool import tool
from cliver_core.tools import discover_builtin_tools
from cliver_core.tools.execute_code import execute_code
from cliver_core.tools.read_file import read_file


def _sample_file(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("line 1\nline 2\nline 3\nline 4\n", encoding="utf-8")
    return path


# ── Read: offset / limit parsing ───────────────────────────────


def test_read_tool_accepts_string_and_numeric_string_offset_limit(tmp_path):
    path = _sample_file(tmp_path)

    sliced = read_file.execute(file_path=str(path), offset="1", limit="2")
    assert "error" not in sliced[0]
    text = sliced[0]["text"]
    assert "line 2" in text
    assert "line 3" in text
    assert "line 1" not in text
    assert "line 4" not in text

    for kwargs in (
        {"offset": 1, "limit": 2},
        {"offset": " 1 ", "limit": "2.0"},
        {"offset": "1,000", "limit": "1"},
    ):
        result = read_file.execute(file_path=str(path), **kwargs)
        assert "error" not in result[0], kwargs


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [
        ({"offset": "abc"}, "offset must be an integer"),
        ({"limit": "abc"}, "limit must be an integer"),
        ({"offset": "100-200"}, "offset must be an integer"),
        ({"offset": "1.5"}, "offset must be an integer"),
        ({"offset": -1}, "offset must be an integer"),
        ({"limit": 0}, "limit must be an integer"),
        ({"limit": True}, "limit must be an integer"),
    ],
)
def test_read_tool_returns_clear_error_for_invalid_line_args(tmp_path, kwargs, needle):
    path = _sample_file(tmp_path)

    result = read_file.execute(file_path=str(path), **kwargs)

    assert "error" in result[0], kwargs
    assert needle in result[0]["error"]


# ── Exec: optional directory parameter ─────────────────────────


def test_exec_tool_accepts_directory(tmp_path):
    work = tmp_path / "work dir"
    work.mkdir()

    result = execute_code.execute(code="import os; print(os.getcwd())", directory=str(work))

    assert "error" not in result[0], result
    assert os.path.realpath(result[0]["text"].strip()) == os.path.realpath(str(work))


def test_exec_policy_cwd_overrides_directory(tmp_path, caplog):
    pinned = tmp_path / "pinned"
    other = tmp_path / "other"
    pinned.mkdir()
    other.mkdir()

    with caplog.at_level("INFO", logger="cliver_core.tools.execute_code"):
        with policy_scope(ExecutionPolicy(cwd=pinned)):
            result = execute_code.execute(code="import os; print(os.getcwd())", directory=str(other))

    assert os.path.realpath(result[0]["text"].strip()) == os.path.realpath(str(pinned))
    assert any("pins cwd" in record.getMessage() for record in caplog.records)


def test_exec_tool_rejects_non_path_directory_without_type_error():
    result = execute_code.execute(code="print('ok')", directory=12345)

    assert "error" in result[0]
    assert "directory" in result[0]["error"]


def test_exec_schema_advertises_directory():
    tools = {item.name: item for item in discover_builtin_tools()}

    assert tools["Exec"].parameters["properties"]["directory"] == {"type": "string"}


# ── Unexpected / missing arguments never raise TypeError ───────


def test_exec_tool_rejects_unknown_argument_as_tool_error():
    result = execute_code.execute(code="print('ok')", bogus_option="x")

    assert "error" in result[0]
    assert "bogus_option" in result[0]["error"]
    assert "unexpected argument" in result[0]["error"]


def test_tool_decorator_validates_unexpected_and_missing_arguments():
    @tool(name="Probe", description="Echo a value.")
    def probe(value: str) -> list[dict]:
        return [{"text": value}]

    assert probe.execute(value="ok") == [{"text": "ok"}]

    unexpected = probe.execute(value="ok", directory=".")
    assert "error" in unexpected[0]
    assert "directory" in unexpected[0]["error"]
    assert "unexpected argument" in unexpected[0]["error"]

    missing = probe.execute()
    assert "error" in missing[0]
    assert "missing required argument" in missing[0]["error"]
    assert "value" in missing[0]["error"]
