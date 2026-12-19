"""Built-in read_file tool for reading file contents."""

import logging
import os
import re

from cliver_core.policy import pinned_cwd, scope_violation
from cliver_core.tool import tool

logger = logging.getLogger(__name__)

DEFAULT_MAX_LINES = 2000
MAX_LINE_LENGTH = 2000

_SENSITIVE_PATTERNS = [
    r"\.env$",
    r"\.env\..+$",
    r"credentials\.json$",
    r"credentials\.yaml$",
    r"credentials\.yml$",
    r"\.secret$",
    r"\.secrets$",
    r"secrets\.json$",
    r"secrets\.yaml$",
    r"secrets\.yml$",
    r"\.pem$",
    r"\.key$",
    r"id_rsa$",
    r"id_ed25519$",
    r"id_dsa$",
    r"id_ecdsa$",
    r"\.p12$",
    r"\.pfx$",
    r"\.keystore$",
    r"\.jks$",
    r"htpasswd$",
    r"shadow$",
    r"\.netrc$",
    r"\.pgpass$",
    r"token\.json$",
    r"service[-_]?account.*\.json$",
    r"kubeconfig$",
]
_SENSITIVE_RE = re.compile("|".join(f"(?:{p})" for p in _SENSITIVE_PATTERNS), re.IGNORECASE)


def _is_sensitive_file(file_path: str) -> bool:
    basename = os.path.basename(file_path)
    return bool(_SENSITIVE_RE.search(basename))


def _line_arg(value: object, name: str, *, default: int, minimum: int = 0) -> int:
    """Parse an integer offset/limit argument, with a clear error on bad input."""
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer >= {minimum} (got {value!r})")
    if isinstance(value, int):
        number = value
    elif isinstance(value, float) and value.is_integer():
        number = int(value)
    elif isinstance(value, str):
        text = value.strip().replace(",", "")
        try:
            number = int(text)
        except ValueError:
            try:
                parsed = float(text)
            except ValueError:
                raise ValueError(f"{name} must be an integer >= {minimum} (got {value!r})") from None
            if not parsed.is_integer():
                raise ValueError(f"{name} must be an integer >= {minimum} (got {value!r})") from None
            number = int(parsed)
    else:
        raise ValueError(f"{name} must be an integer >= {minimum} (got {value!r})")
    if number < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum} (got {value!r})")
    return number


@tool(
    name="Read",
    description=(
        "Reads and returns the content of a specified file with line numbers. "
        "Use offset (a 0-indexed line number) and limit (max lines, "
        f"default {DEFAULT_MAX_LINES}) to read a slice of large files. "
        "Sensitive files (e.g. .env, keys, credentials) are refused."
    ),
    safety="safe",
)
def read_file(
    file_path: str,
    offset: int | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Read a file from the filesystem.

    If the file is large, the content will be truncated. The response
    indicates if truncation occurred and provides details on how to
    read more using offset/limit.
    """
    try:
        start = _line_arg(offset, "offset", default=0)
        max_lines = _line_arg(limit, "limit", default=DEFAULT_MAX_LINES, minimum=1)
    except ValueError as exc:
        return [{"error": str(exc)}]

    try:
        pin = pinned_cwd()
        if pin is not None and not os.path.isabs(file_path):
            file_path = str(pin / file_path)

        violation = scope_violation(file_path, write=False)
        if violation:
            return [{"error": violation}]

        abs_path = os.path.abspath(file_path)

        if _is_sensitive_file(abs_path):
            return [{"error": f"Access denied: '{os.path.basename(abs_path)}' appears to be a sensitive file."}]

        if not os.path.exists(abs_path):
            return [{"error": f"File not found: {abs_path}"}]
        if not os.path.isfile(abs_path):
            return [{"error": f"Path is not a file: {abs_path}"}]

        with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
            all_lines = f.readlines()

        total_lines = len(all_lines)
        end = min(start + max_lines, total_lines)
        selected = all_lines[start:end]

        result_lines = []
        for i, line in enumerate(selected):
            line_no = start + i + 1
            content = line.rstrip("\n\r")
            if len(content) > MAX_LINE_LENGTH:
                content = content[:MAX_LINE_LENGTH] + "... (truncated)"
            result_lines.append(f"{line_no:>6}\t{content}")

        result = "\n".join(result_lines)
        if end < total_lines:
            result += (
                f"\n\n--- File truncated ---\n"
                f"Showing lines {start + 1}-{end} of {total_lines} total lines.\n"
                f"Use offset={end} to read more."
            )

        return [{"text": result}]
    except Exception as e:
        logger.debug("Error reading file %s", file_path, exc_info=True)
        return [{"error": f"Error reading file: {e}"}]
