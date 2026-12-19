"""Subprocess output decoding — UTF-8 first, then GB18030/GBK, never losing output.

Python 3.15 enables UTF-8 mode by default; Chinese Windows ``cmd.exe`` built-ins
write CP936/GBK.  Strict UTF-8 text capture used to fail inside the reader
thread and drop stdout, so tools capture bytes and decode with the fallback
helper instead.
"""

from __future__ import annotations

import platform
import subprocess

import pytest

from cliver_core.tools.execute_code import execute_code
from cliver_core.tools.grep_search import grep_search
from cliver_core.tools.run_shell_command import run_shell_command
from cliver_core.util import decode_output

WINDOWS = platform.system() == "Windows"


# ── decode_output helper ───────────────────────────────────────


def test_decode_output_empty_inputs():
    assert decode_output(None) == ""
    assert decode_output(b"") == ""
    assert decode_output(bytearray()) == ""


def test_decode_output_pure_utf8_chinese():
    text = "中文测试\n第二行\n"
    assert decode_output(text.encode("utf-8")) == text


def test_decode_output_strips_utf8_bom():
    text = "中文测试"
    assert decode_output(text.encode("utf-8-sig")) == text


def test_decode_output_pure_gb18030_and_gbk_chinese():
    text = "中文测试\n第二行\n"
    assert decode_output(text.encode("gb18030")) == text
    assert decode_output("中文测试".encode("gbk")) == "中文测试"


def test_decode_output_mixed_utf8_and_gbk_lines_decodes_both():
    raw = (
        "第一行 UTF-8 中文\n".encode("utf-8")
        + "第二行 GBK 中文\n".encode("gbk")
        + b"ascii line\n"
        + "第四行 UTF-8 中文\n".encode("utf-8")
    )
    assert decode_output(raw) == "第一行 UTF-8 中文\n第二行 GBK 中文\nascii line\n第四行 UTF-8 中文\n"


def test_decode_output_preserves_line_endings():
    raw = "中文一行\r\n".encode("gbk") + "utf8 二行".encode("utf-8")
    assert decode_output(raw) == "中文一行\r\nutf8 二行"


def test_decode_output_replaces_undecodable_bytes_without_raising():
    decoded = decode_output(b"prefix \xff\xfe suffix\n")
    assert decoded.startswith("prefix ")
    assert decoded.endswith(" suffix\n")
    assert "�" in decoded


# ── Builtin tools emit readable Chinese ──────────────────────


def test_exec_tool_decodes_chinese_output():
    result = execute_code.execute(code="print('执行结果：中文测试')")
    assert "error" not in result[0]
    assert result[0]["text"].strip() == "执行结果：中文测试"


def test_grep_search_finds_utf8_chinese(tmp_path):
    target = tmp_path / "note.txt"
    target.write_text("first line\n设备名称 中文测试\nlast line\n", encoding="utf-8")

    result = grep_search.execute(pattern="中文测试", path=str(tmp_path))

    assert "error" not in result[0]
    assert "设备名称 中文测试" in result[0]["text"]


# ── Windows cmd.exe output encoding ────────────────────────────


@pytest.mark.skipif(not WINDOWS, reason="Windows cmd.exe encoding behavior")
def test_bash_tool_decodes_windows_cmd_chinese_output(capsys):
    result = run_shell_command.execute(command="echo 中文测试")

    captured = capsys.readouterr()
    assert "UnicodeDecodeError" not in captured.err
    assert "error" not in result[0], result
    assert "中文测试" in result[0]["text"]
    assert result[0]["text"].strip() != ""


@pytest.mark.skipif(not WINDOWS, reason="Windows cmd.exe encoding behavior")
def test_cmd_exe_output_is_not_lost_with_byte_capture():
    result = subprocess.run(["cmd.exe", "/c", "echo 中文测试"], capture_output=True, timeout=30)

    assert result.returncode == 0
    assert result.stdout, "stdout should not be empty"
    assert "中文测试" in decode_output(result.stdout)


@pytest.mark.skipif(not WINDOWS, reason="Windows cmd.exe encoding behavior")
def test_bash_tool_preserves_nonzero_exit_code_on_windows():
    result = run_shell_command.execute(command="exit /b 7")

    assert "Command exited with code 7" in result[0]["text"]


@pytest.mark.skipif(not WINDOWS, reason="Windows cmd.exe encoding behavior")
def test_bash_tool_captures_stderr_on_windows():
    result = run_shell_command.execute(command="echo errmsg 1>&2")

    text = result[0]["text"]
    assert "STDERR:" in text
    assert "errmsg" in text


@pytest.mark.skipif(not WINDOWS, reason="Windows cmd.exe encoding behavior")
def test_bash_tool_timeout_still_returns_error_on_windows():
    result = run_shell_command.execute(command="ping -n 10 127.0.0.1 > nul 2>&1", timeout=300)

    assert "timed out" in result[0]["error"].lower()


# ── POSIX shell behavior stays intact ──────────────────────────


@pytest.mark.skipif(WINDOWS, reason="POSIX shell behavior")
def test_bash_tool_nonzero_stderr_and_timeout_on_posix():
    nonzero = run_shell_command.execute(command="exit 7")
    assert "Command exited with code 7" in nonzero[0]["text"]

    stderr = run_shell_command.execute(command="echo errmsg >&2")
    assert "STDERR:" in stderr[0]["text"]
    assert "errmsg" in stderr[0]["text"]

    timed_out = run_shell_command.execute(command="sleep 5", timeout=200)
    assert "timed out" in timed_out[0]["error"].lower()
