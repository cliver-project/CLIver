"""Built-in web_fetch tool for fetching and extracting content from URLs."""

import logging
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

from cliver_core.tool import CLIverTool, tool
from cliver_core.util import decode_output, url_request
from cliver_core.web import WebProvider, WebProviderError, fetch_provider_from_env

logger = logging.getLogger(__name__)

MAX_CONTENT_LENGTH = 20000  # ~5k tokens — keeps LLM context lean

_DESCRIPTION = (
    "Fetches content from a URL and returns it as readable text.\n\n"
    "For LARGE pages, prefer the save_to_file workflow to avoid flooding the context:\n"
    "  1. WebFetch(url=..., save_to_file='/tmp/page.md') — saves full content to a local file\n"
    "  2. Grep(pattern='...', path='/tmp/page.md') — search the saved file locally\n"
    "  3. Read(file_path='/tmp/page.md', offset=..., limit=...) — read specific sections\n\n"
    "This keeps large web content out of the conversation and avoids unnecessary round trips.\n\n"
    "Without save_to_file, content is returned directly (truncated to ~20k chars).\n\n"
    "Usage notes:\n"
    "- The URL must be a fully-formed valid URL\n"
    "- This tool is read-only (except when saving to a file)\n"
    "- Supports both public and localhost URLs\n"
    "- If a direct fetch fails (connection reset, timeout, bot block) and a fetch API "
    "provider is configured, the page is retried through that API."
)

_DOC = """Fetches content from a URL and returns it as readable text.

For large pages, use save_to_file to avoid flooding context.
Returns content directly (truncated to ~20k chars) when save_to_file is not set.
Falls back to a configured fetch API provider (for example DeepSeek Fetch)
when the direct HTTP request fails.

Args:
    url: URL to fetch. Must be a fully-formed valid URL.
    save_to_file: Save the full fetched content to this local file path instead
        of returning it. Returns a short summary and the file path. Use Grep or
        Read on the saved file to search or read specific sections without
        loading it all into context.
"""


def _html_to_text(html: str) -> str:
    """Convert HTML to readable plain text."""
    text = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<nav[^>]*>.*?</nav>", "", text, flags=re.DOTALL | re.IGNORECASE)

    text = re.sub(r"<h1[^>]*>(.*?)</h1>", r"\n# \1\n", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<h2[^>]*>(.*?)</h2>", r"\n## \1\n", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<h3[^>]*>(.*?)</h3>", r"\n### \1\n", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<li[^>]*>(.*?)</li>", r"\n- \1", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<p[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</p>", "\n", text, flags=re.IGNORECASE)

    text = re.sub(r'<a[^>]*href="([^"]*)"[^>]*>(.*?)</a>', r"\2 (\1)", text, flags=re.DOTALL | re.IGNORECASE)

    text = re.sub(r"<[^>]+>", "", text)

    import html

    text = html.unescape(text)

    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)

    return text.strip()


def _save_and_summarize(url: str, content: str, file_path: str) -> str:
    """Save full content to a file and return a short summary."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")

    lines = content.splitlines()
    line_count = len(lines)
    char_count = len(content)

    preview_lines = lines[:30]
    preview = "\n".join(preview_lines)
    if line_count > 30:
        preview += f"\n... ({line_count - 30} more lines)"

    return (
        f"Saved to: {file_path} ({char_count:,} chars, {line_count:,} lines)\n"
        f"Source: {url}\n\n"
        f"Preview (first 30 lines):\n{preview}\n\n"
        f"Use Grep(pattern='...', path='{file_path}') to search, "
        f"or Read(file_path='{file_path}', offset=..., limit=...) to read sections."
    )


def _fetch_direct(url: str) -> tuple[str, str]:
    """Fetch *url* with urllib. Returns ``(kind, content)`` where kind is binary/text."""
    req = url_request(
        url,
        headers={
            "Accept": ("text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.7"),
        },
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        content_type = response.headers.get("Content-Type", "")
        ct_lower = content_type.lower().split(";")[0].strip()
        if ct_lower.startswith(("image/", "audio/", "video/", "application/octet-stream")):
            content_length = response.headers.get("Content-Length", "unknown")
            return (
                "binary",
                (
                    f"This URL points to a binary file ({ct_lower}, {content_length} bytes), "
                    "not readable text. If you already have this image/media embedded in the "
                    "conversation, analyze it directly instead of fetching it."
                ),
            )

        raw = response.read()
        encoding = "utf-8"
        if "charset=" in content_type:
            encoding = content_type.split("charset=")[-1].split(";")[0].strip() or "utf-8"
        try:
            content = raw.decode(encoding, errors="replace")
        except LookupError:
            content = decode_output(raw)

    if "html" in content_type.lower():
        content = _html_to_text(content)
    elif "json" in content_type.lower():
        import json

        try:
            parsed = json.loads(content)
            content = json.dumps(parsed, indent=2)
        except json.JSONDecodeError:
            pass
    return "text", content


def _format_content(url: str, content: str, save_to_file: Optional[str]) -> list[dict]:
    if save_to_file:
        return [{"text": _save_and_summarize(url, content, save_to_file)}]
    if len(content) > MAX_CONTENT_LENGTH:
        total = len(content)
        content = content[:MAX_CONTENT_LENGTH]
        content += (
            f"\n\n... (truncated — showing {MAX_CONTENT_LENGTH:,} of {total:,} chars. "
            f"Use save_to_file to get the full content for local search.)"
        )
    return [{"text": f"URL: {url}\n\nContent:\n{content}"}]


def _direct_error_message(url: str, exc: BaseException) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code} - {exc.reason} for URL: {url}"
    if isinstance(exc, urllib.error.URLError):
        return f"Could not reach URL: {url} - {exc.reason}"
    return f"Error fetching URL: {exc}"


def _fallback_markdown(page) -> str:
    title = (page.title or "").strip()
    body = (page.content or "").strip()
    if not body:
        raise WebProviderError("fetch API returned no content")
    if title and not body.startswith("# "):
        body = f"# {title}\n\n{body}"
    return body


def _run_fetch(url: str, save_to_file: Optional[str], fallback_provider: WebProvider | None) -> list[dict]:
    if not isinstance(url, str):
        return [{"error": f"URL must be a string (got {url!r})"}]
    if not url.startswith(("http://", "https://")):
        return [{"error": "URL must start with http:// or https://"}]

    try:
        kind, content = _fetch_direct(url)
    except Exception as exc:
        direct_error = _direct_error_message(url, exc)
        if not isinstance(exc, (urllib.error.HTTPError, urllib.error.URLError)):
            logger.error("Error fetching URL %s: %s", url, exc)
        provider = fallback_provider
        if provider is None:
            try:
                provider = fetch_provider_from_env()
            except ValueError as config_exc:
                return [{"error": f"{direct_error}; fetch API fallback configuration error: {config_exc}"}]
        if provider is None:
            return [{"error": direct_error}]
        try:
            page = provider.fetch(url)
            content = _fallback_markdown(page)
        except Exception as fallback_exc:
            logger.warning(
                "WebFetch direct fetch failed (%s); fetch API fallback failed: %s", direct_error, fallback_exc
            )
            return [{"error": f"{direct_error}; fetch API fallback failed: {fallback_exc}"}]
        return _format_content(url, content, save_to_file)

    if kind == "binary":
        return [{"text": content}]
    return _format_content(url, content, save_to_file)


def _safe_run_fetch(url: str, save_to_file: Optional[str], fallback_provider: WebProvider | None) -> list[dict]:
    try:
        return _run_fetch(url, save_to_file, fallback_provider)
    except Exception as exc:
        logger.error("Error fetching URL %s: %s", url, exc)
        return [{"error": f"Error fetching URL: {exc}"}]


def _build_tool(fallback_provider: WebProvider | None) -> CLIverTool:
    def web_fetch(url: str, save_to_file: Optional[str] = None) -> list[dict]:
        return _safe_run_fetch(url, save_to_file, fallback_provider)

    web_fetch.__doc__ = _DOC
    return tool(name="WebFetch", description=_DESCRIPTION, safety="mutating")(web_fetch)


web_fetch = _build_tool(None)


def make_web_fetch_tool(fallback_provider: WebProvider) -> CLIverTool:
    """Return a ``WebFetch`` tool that falls back to *fallback_provider* on direct failure."""
    return _build_tool(fallback_provider)


__all__ = ["make_web_fetch_tool", "web_fetch"]
