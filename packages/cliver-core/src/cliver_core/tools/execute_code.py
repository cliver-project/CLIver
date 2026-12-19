"""Built-in tool for executing Python code in a sandboxed subprocess.

Enables the LLM to write and run Python scripts that perform multi-step
operations in a single tool call, dramatically reducing token usage.
The code runs in an isolated subprocess with stdout/stderr capture.
"""

import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from cliver_core.policy import current_policy
from cliver_core.tool import tool
from cliver_core.util import _safe_int, decode_output

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 30
MAX_TIMEOUT_S = 300  # 5 minutes
MAX_OUTPUT_LENGTH = 50000  # characters


def _build_env() -> dict:
    """Build environment for the subprocess.

    Inherits the parent environment so installed packages (yaml, etc.) are available.
    """
    env = os.environ.copy()
    # Ensure UTF-8 output
    env["PYTHONIOENCODING"] = "utf-8"
    return env


@tool(
    name="Exec",
    description=(
        "Execute a Python script in a separate subprocess and return its output. "
        "Use this for any Python code — including short calculations — as well as "
        "multi-step data processing, file manipulation, or tasks that would otherwise "
        "require many sequential tool calls. "
        "Use Bash instead for shell/terminal commands (git, npm, docker, pip, make, ...). "
        "The script runs in the current working directory (or directory when given) with full "
        "filesystem access. Print results to stdout -- that's what you'll see. "
        "The standard library is available (json, csv, os, pathlib, re, math, ...) "
        "plus any third-party packages installed in the environment.\n\n"
        f"timeout is in seconds (default {DEFAULT_TIMEOUT_S}, max {MAX_TIMEOUT_S}).\n"
        "- directory sets the working directory (defaults to the current directory)."
    ),
)
def execute_code(
    code: str,
    timeout: Optional[int] = None,
    directory: Optional[str] = None,
) -> list[dict]:
    """Execute Python code in a sandboxed subprocess.

    Args:
        code: Python code to execute. Has access to the filesystem (cwd) and standard
            library. Print results to stdout -- the output is returned to you.
        timeout: Timeout in seconds (max 300). Defaults to 30s.
        directory: Optional absolute path to run the script in.
            If not provided, the current working directory is used.
    """
    timeout_s = min(_safe_int(timeout, DEFAULT_TIMEOUT_S), MAX_TIMEOUT_S)

    if directory is not None:
        try:
            directory = os.fspath(directory)
        except TypeError:
            return [{"error": f"directory must be a path string (got {directory!r})"}]
        if isinstance(directory, bytes):
            directory = os.fsdecode(directory)
        if not directory:
            directory = None

    # Ambient execution policy (AgentCore chat/stream call): the policy env
    # filters the inherited environment; a pinned cwd replaces the process
    # cwd (and the ``directory`` param, logged so the override is never
    # silent). No policy → today's behavior exactly.
    policy = current_policy()
    env = _build_env()
    cwd = directory if directory else os.getcwd()
    if policy is not None:
        env = policy.env.build(env)
        if policy.cwd is not None:
            if directory:
                try:
                    differs = Path(directory).resolve() != Path(policy.cwd).resolve()
                except OSError:
                    differs = True
                if differs:
                    logger.info("Exec: execution policy pins cwd to %s, ignoring directory=%s", policy.cwd, directory)
            cwd = str(policy.cwd)

    # Write code to a temp file (avoids shell escaping issues)
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(code)
            script_path = f.name
    except Exception as e:
        return [{"error": f"Error creating script file: {e}"}]

    try:
        # Capture raw bytes and decode with the fallback helper: strict UTF-8
        # text mode loses output when a child writes GBK/CP936 on Windows.
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            timeout=timeout_s,
            cwd=cwd,
            env=env,
        )

        stdout = decode_output(result.stdout)
        stderr = decode_output(result.stderr)
        output_parts = []

        if stdout:
            if len(stdout) > MAX_OUTPUT_LENGTH:
                stdout = stdout[:MAX_OUTPUT_LENGTH] + f"\n\n... (truncated, {len(stdout)} total chars)"
            output_parts.append(stdout)

        if stderr:
            if len(stderr) > MAX_OUTPUT_LENGTH:
                stderr = stderr[:MAX_OUTPUT_LENGTH] + f"\n\n... (truncated, {len(stderr)} total chars)"
            output_parts.append(f"STDERR:\n{stderr}")

        if result.returncode != 0:
            output_parts.append(f"\nExit code: {result.returncode}")

        if not output_parts:
            return [{"text": "(no output)"}]

        return [{"text": "\n".join(output_parts)}]

    except subprocess.TimeoutExpired:
        return [{"error": f"Script timed out after {timeout_s} seconds."}]
    except Exception as e:
        logger.warning(f"Code execution error: {e}")
        return [{"error": f"Error executing code: {e}"}]
    finally:
        # Clean up temp file
        try:
            os.unlink(script_path)
        except OSError:
            pass
