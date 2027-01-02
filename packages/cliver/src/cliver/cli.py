"""Command line entry point for the ``cliver`` application."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from cliver_core import ModelBinding, ModelBindings, ProviderError
from cliver_core.capabilities import embed, rerank
from cliver_core.provider import EmbeddingsResult, RerankItem

from cliver import media
from cliver.app import (
    build_agent,
    llm_binding_from_env,
    load_environment,
    make_event_logger,
    make_permission_callback,
    system_one_binding_from_env,
    system_one_policy_from_env,
)
from cliver.config import CLIConfig, MCPSelection, create_mcp_client, load_config
from cliver.listing import (
    attach_prompts,
    attach_resources,
    attach_tools,
    call_server_tool,
    format_servers,
    format_skills,
    list_servers,
    list_skills,
    narrow_selection,
    read_server_resource,
    render_server_prompt,
    servers_payload,
    skills_payload,
)
from cliver.repl import run_repl
from cliver.web_tools import build_web_tools

__all__ = ["build_parser", "main"]

#: One-shot commands that call a standalone capability and need no chat model.
UTILITY_COMMANDS = ("embed", "rerank")

#: One-shot read-only listings that need no chat model.
LISTING_COMMANDS = ("skills", "mcp")


def build_parser() -> argparse.ArgumentParser:
    try:
        package_version = version("cliver")
    except PackageNotFoundError:  # running from a source tree without install metadata
        package_version = "unknown"

    parser = argparse.ArgumentParser(
        prog="cliver",
        description="CLIver — agent work from the terminal.",
        epilog=(
            "commands:\n"
            '  cliver image "..."   generate an image into the current directory\n'
            '  cliver video "..."   generate a video into the current directory\n'
            '  cliver audio "..."   synthesize speech (alias: tts)\n'
            "  cliver asr FILE      transcribe an audio file or URL\n"
            "  cliver embed TEXT... embed texts from arguments, --text-file, or stdin\n"
            "  cliver rerank QUERY DOC... rank documents against a query\n"
            "  cliver skills        list available skills\n"
            "  cliver mcp [--server NAME] [--tools|--resources|--prompts] [--json]\n"
            "                      list mounted MCP servers or one server's metadata\n"
            "  cliver mcp --server NAME --call TOOL [--args JSON]\n"
            "                      call an MCP tool directly\n"
            "  cliver mcp --server NAME --read-resource URI\n"
            "                      read an MCP resource directly\n"
            "  cliver mcp --server NAME --get-prompt NAME [--args JSON]\n"
            "                      render an MCP prompt directly\n"
            '  cliver chat "..."    force a chat prompt that starts with a command word\n'
            "\n"
            "media and embed/rerank models come from the JSON configuration (models.image,\n"
            "models.video, models.tts / models.audio, models.asr, models.embed, models.rerank);\n"
            "no chat model is needed for them.\n"
            "\n"
            "environment:\n"
            "  CLIVER_MODEL      chat model (with --model)\n"
            "  CLIVER_PROVIDER   known provider brand (with --provider)\n"
            "  CLIVER_BASE_URL   endpoint for any compatible server (with --base-url)\n"
            "  CLIVER_PROTOCOL   openai (default), anthropic, or responses (with --protocol)\n"
            "  CLIVER_API_KEY    API key; otherwise the brand's variable (DEEPSEEK_API_KEY, ...)\n"
            "  CLIVER_SYSTEM_ONE_PROVIDER  bailian, typesafe, laya, or a custom endpoint\n"
            "  CLIVER_SYSTEM_ONE_MODEL     decision model (optional for bailian/typesafe)\n"
            "  CLIVER_SYSTEM_ONE_BASE_URL  custom Jev-compatible /v1/systemone base\n"
            "  CLIVER_SYSTEM_ONE_WORKSPACE_ID  Bailian workspace id; optional with BASE_URL\n"
            "                            (REGION: CLIVER_SYSTEM_ONE_REGION)\n"
            "  CLIVER_SYSTEM_ONE_API_KEY   key; else DASHSCOPE_API_KEY / TYPESAFE_API_KEY\n"
            "  CLIVER_SELECTOR   on/off: route MCP servers, tools, and skills with System One\n"
            "  CLIVER_SELECTOR_MIN_SERVERS, CLIVER_SELECTOR_MIN_TOOLS, CLIVER_SELECTOR_MIN_SKILLS\n"
            "                      activation thresholds (defaults: 3 servers, 10 tools, 5 skills;\n"
            "                      a stage decides only when candidates exceed the threshold)\n"
            "  CLIVER_CONF_DIR   config directory; {config_dir}/.env is loaded at startup\n"
            "  CLIVER_CONFIG     explicit JSON config file (default: user + project config.json)\n"
            "  CLIVER_SEARCH_PROVIDER  web search API: deepseek, tavily, brave, serper, bocha\n"
            "  CLIVER_SEARCH_API_KEY   search API key; else DEEPSEEK_API_KEY / TAVILY_API_KEY / ...\n"
            "  CLIVER_SEARCH_BASE_URL, CLIVER_SEARCH_TIMEOUT  optional search endpoint/timeout\n"
            "  CLIVER_FETCH_PROVIDER   page fetch API fallback: deepseek or tavily\n"
            "                          (defaults to CLIVER_SEARCH_PROVIDER when unset)\n"
            "  CLIVER_FETCH_API_KEY    fetch API key; else provider key variable\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="prompt to run, or a command (image, video, audio, tts, asr, embed, rerank, skills, mcp); "
        "reads stdin when piped and starts the REPL when omitted",
    )
    parser.add_argument("-m", "--model", help="chat model (default: CLIVER_MODEL)")
    parser.add_argument("--provider", help="known provider brand (default: CLIVER_PROVIDER)")
    parser.add_argument("--base-url", help="endpoint base URL (default: CLIVER_BASE_URL)")
    parser.add_argument(
        "--protocol",
        choices=("openai", "anthropic", "responses"),
        help="wire protocol (default: CLIVER_PROTOCOL or openai)",
    )
    parser.add_argument("--skill", help="run this skill with the prompt")
    parser.add_argument(
        "--out",
        help="directory for generated media, or JSON output file for embed/rerank (default: current directory)",
    )
    parser.add_argument("--language", help="language hint for asr (e.g. zh, en)")
    parser.add_argument("--text-file", help="embed: read texts from a file, one text per line")
    parser.add_argument("--doc-file", help="rerank: read documents from a JSON array or JSONL file")
    parser.add_argument("--top-k", type=int, help="rerank: keep only the top K documents")
    mcp_action = parser.add_mutually_exclusive_group()
    mcp_action.add_argument(
        "--tools",
        action="store_true",
        help="mcp: connect to each server and list its tools (off by default)",
    )
    mcp_action.add_argument(
        "--resources",
        action="store_true",
        help="mcp: connect to each server and list resource metadata",
    )
    mcp_action.add_argument(
        "--prompts",
        action="store_true",
        help="mcp: connect to each server and list prompt metadata",
    )
    mcp_action.add_argument("--call", metavar="TOOL", help="mcp: call TOOL on --server with --args JSON")
    mcp_action.add_argument(
        "--read-resource",
        metavar="URI",
        help="mcp: read resource URI from --server",
    )
    mcp_action.add_argument(
        "--get-prompt",
        metavar="NAME",
        help="mcp: render prompt NAME from --server with --args JSON",
    )
    parser.add_argument("--server", metavar="NAME", help="mcp: select one configured server")
    parser.add_argument(
        "--args",
        metavar="JSON",
        help="mcp: JSON object of arguments for --call or --get-prompt",
    )
    parser.add_argument("--json", action="store_true", help="embed/rerank/skills/mcp: print one JSON object")
    parser.add_argument("--cwd", help="working directory and project skill root")
    parser.add_argument(
        "--config",
        help="JSON configuration file (default: {config_dir}/config.json plus <cwd>/.cliver/config.json)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="maximum agent loop iterations (default: no limit; runs until a final answer)",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="approve ASK tools without prompting (non-interactive runs need this)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {package_version}")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    load_environment()

    words = list(args.prompt)
    first = words[0].lower() if words else ""
    media_command = first if first in media.MEDIA_COMMANDS else None
    utility_command = first if first in UTILITY_COMMANDS else None
    listing_command = first if first in LISTING_COMMANDS else None
    if media_command is not None or utility_command is not None or listing_command is not None or first == "chat":
        # A command carries its input; "chat" is the escape hatch for chat
        # prompts that start with a command word.
        words = words[1:]

    mcp_only_flags = (
        ("--tools", args.tools),
        ("--resources", args.resources),
        ("--prompts", args.prompts),
        ("--server", args.server is not None),
        ("--call", args.call is not None),
        ("--read-resource", args.read_resource is not None),
        ("--get-prompt", args.get_prompt is not None),
        ("--args", args.args is not None),
    )
    for flag, used in mcp_only_flags:
        if used and listing_command != "mcp":
            parser.error(f"{flag} only applies to the mcp command")
    if args.max_iterations is not None and args.max_iterations <= 0:
        parser.error("--max-iterations must be a positive integer")

    prompt = ""
    interactive = False
    if listing_command is not None:
        if words:
            parser.error(f"{listing_command} takes no arguments")
        if args.skill:
            parser.error(f"--skill does not apply to {listing_command}")
    elif utility_command is None:
        prompt = " ".join(words).strip()
        if not prompt and not sys.stdin.isatty():
            prompt = sys.stdin.read().strip()
        if media_command is not None:
            if not prompt:
                parser.error(
                    "asr needs an audio file or URL" if media_command == "asr" else f"{media_command} needs a prompt"
                )
            if args.skill:
                parser.error("--skill does not apply to media commands")
        interactive = media_command is None and not prompt and sys.stdin.isatty() and sys.stdout.isatty()
        if not prompt and not interactive:
            parser.error("a prompt is required (or pipe one on stdin)")
        if not prompt and args.skill:
            parser.error("--skill requires a prompt")
    elif args.skill:
        parser.error(f"--skill does not apply to {utility_command}")

    mcp_arguments: dict = {}
    if listing_command == "mcp":
        mcp_arguments = _parse_mcp_command_args(parser, args)

    # Configuration problems are user errors, not crashes: report them as a
    # one-line CLI error (exit 2) instead of a traceback.
    try:
        if args.cwd:
            os.chdir(Path(args.cwd).expanduser())

        config = load_config(config_path=args.config, cwd=Path.cwd())
        if listing_command is not None:
            return _run_listing_command(
                parser,
                listing_command,
                config,
                cwd=Path.cwd(),
                args=args,
                mcp_arguments=mcp_arguments,
            )
        if utility_command is not None:
            _, binding = media.binding_for(config, utility_command)
            build = getattr(binding, "build_provider", None)
            if build is not None:
                build()
            return _run_utility_command(parser, utility_command, binding, words, args)
        if media_command is not None:
            _, binding = media.binding_for(config, media_command)
            build = getattr(binding, "build_provider", None)
            if build is not None:
                build()
            return _run_media_command(parser, media_command, prompt, binding, args.out, args.language)

        run_binding, model_bindings, system_one_binding, system_one_bindings = _resolve_bindings(config, args)
        display_binding = run_binding.llm if isinstance(run_binding, ModelBindings) else run_binding
        _preflight(run_binding, model_bindings, system_one_bindings)
        mcp = create_mcp_client(config, cwd=Path.cwd())
        _report_mcp(mcp)
        if config.selector_env:
            system_one_policy = system_one_policy_from_env(
                system_one_binding,
                env={**config.selector_env, **os.environ},
            )
        else:
            system_one_policy = system_one_policy_from_env(system_one_binding)
        web_tools = build_web_tools(config)
        agent = build_agent(
            model_bindings if model_bindings is not None else run_binding,
            cwd=Path.cwd(),
            permission_callback=make_permission_callback(assume_yes=args.yes),
            on_event=make_event_logger(),
            system_one_binding=None if model_bindings is not None else system_one_binding,
            use_system_one=system_one_policy is not None,
            system_one_policy=system_one_policy,
            mcp_client=mcp.client,
            skill_sources=config.skill_sources,
            web_tools=web_tools,
        )
    except (OSError, ImportError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")

    try:
        if interactive:
            return asyncio.run(
                _run_repl(
                    agent,
                    display_binding,
                    args.max_iterations,
                    system_one_binding,
                    mcp.client,
                    media.config_hint(config),
                ),
            )

        asyncio.run(
            _run(agent, prompt, args.skill, args.max_iterations, system_one_binding, mcp.client),
        )
    except ProviderError as exc:
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        hint = _endpoint_hint(display_binding)
        if hint:
            print(f"{parser.prog}: endpoint: {hint}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"{parser.prog}: interrupted", file=sys.stderr)
        return 130

    return 0


def _run_media_command(parser, command: str, prompt: str, binding, out: str | None, language: str | None) -> int:
    """Run one media subcommand and print its result or a clean error."""
    print(media.status_line(command, prompt), file=sys.stderr)
    try:
        response = asyncio.run(media.run_once(binding, command, prompt, language=language))
    except ProviderError as exc:
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        hint = _endpoint_hint(binding)
        if hint:
            print(f"{parser.prog}: endpoint: {hint}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"{parser.prog}: interrupted", file=sys.stderr)
        return 130

    failure = media.failure_message(response)
    if failure is not None:
        print(f"{parser.prog}: error: {failure}", file=sys.stderr)
        return 1
    if command == "asr":
        content = (response.message.content or "").strip()
        if content:
            print(content)
        return 0

    directory = Path(out).expanduser() if out else Path.cwd()
    saved = media.save_media(response, command, directory)
    if not saved:
        detail = (response.message.content or "the provider returned no media").strip()
        print(f"{parser.prog}: error: {detail}", file=sys.stderr)
        return 1
    for path in saved:
        print(media.display_path(path))
    return 0


def _run_utility_command(parser, command: str, binding, words: list[str], args) -> int:
    """Run embed/rerank from the configured binding, without building an agent."""
    if command == "embed":
        texts = _embed_texts(parser, words, args.text_file)
        return _run_embed(parser, binding, texts, as_json=args.json, out=args.out)
    query, documents = _rerank_inputs(parser, words, args.doc_file, args.top_k)
    return _run_rerank(parser, binding, query, documents, top_k=args.top_k, as_json=args.json, out=args.out)


def _embed_texts(parser, positional: list[str], text_file: str | None) -> list[str]:
    """Positional texts, then --text-file lines, then piped stdin lines."""
    texts = list(positional)
    if text_file:
        texts.extend(_read_lines(parser, "--text-file", text_file))
    if not positional and not sys.stdin.isatty():
        texts.extend(_lines(sys.stdin.read()))
    if not texts:
        parser.error("embed needs at least one text (positional, --text-file, or stdin)")
    return texts


def _read_lines(parser, flag: str, path: str) -> list[str]:
    try:
        return _lines(Path(path).expanduser().read_text(encoding="utf-8"))
    except OSError as exc:
        parser.error(f"cannot read {flag} {path}: {exc}")


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _rerank_inputs(parser, words: list[str], doc_file: str | None, top_k: int | None) -> tuple[str, list[str]]:
    if not words:
        parser.error("rerank needs a query")
    query = words[0]
    documents = list(words[1:])
    if doc_file:
        documents.extend(_read_documents(parser, doc_file))
    if top_k is not None and top_k <= 0:
        parser.error("--top-k must be a positive integer")
    if not documents:
        parser.error("rerank needs at least one document (positional or --doc-file)")
    return query, documents


def _read_documents(parser, path: str) -> list[str]:
    """A JSON array of strings, or JSONL with one JSON string per line."""
    try:
        raw = Path(path).expanduser().read_text(encoding="utf-8")
    except OSError as exc:
        parser.error(f"cannot read --doc-file {path}: {exc}")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, list):
        if not all(isinstance(item, str) for item in data):
            parser.error("--doc-file JSON array must contain only strings")
        return data
    documents: list[str] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            parser.error(f"--doc-file is neither a JSON array nor JSONL strings: {exc}")
        if not isinstance(value, str):
            parser.error("--doc-file JSONL lines must be strings")
        documents.append(value)
    return documents


def _run_embed(parser, binding, texts: list[str], *, as_json: bool, out: str | None) -> int:
    try:
        result = asyncio.run(embed(texts=texts, binding=binding))
    except ProviderError as exc:
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        hint = _endpoint_hint(binding)
        if hint:
            print(f"{parser.prog}: endpoint: {hint}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"{parser.prog}: interrupted", file=sys.stderr)
        return 130
    return _emit(parser, _embed_payload(result), _embed_lines(result), as_json=as_json, out=out)


def _run_rerank(
    parser,
    binding,
    query: str,
    documents: list[str],
    *,
    top_k: int | None,
    as_json: bool,
    out: str | None,
) -> int:
    try:
        items = asyncio.run(rerank(query=query, documents=documents, binding=binding, top_k=top_k))
    except ProviderError as exc:
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        hint = _endpoint_hint(binding)
        if hint:
            print(f"{parser.prog}: endpoint: {hint}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"{parser.prog}: interrupted", file=sys.stderr)
        return 130
    payload = _rerank_payload(binding, items, documents)
    return _emit(parser, payload, _rerank_lines(binding, items, documents, top_k), as_json=as_json, out=out)


def _emit(parser, payload: dict, lines: list[str], *, as_json: bool, out: str | None) -> int:
    """Write the optional JSON file, then the JSON or human summary."""
    if out:
        path = Path(out).expanduser()
        try:
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            print(f"{parser.prog}: error: cannot write {path}: {exc}", file=sys.stderr)
            return 1
    if as_json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        for line in lines:
            print(line)
    return 0


def _embed_payload(result: EmbeddingsResult) -> dict:
    usage = result.usage.model_dump() if result.usage is not None else None
    return {
        "model": result.model,
        "dim": len(result.vectors[0]) if result.vectors else 0,
        "vectors": result.vectors,
        "usage": usage,
    }


def _embed_lines(result: EmbeddingsResult) -> list[str]:
    dim = len(result.vectors[0]) if result.vectors else 0
    lines = [f"model={result.model}  vectors={len(result.vectors)}  dim={dim}"]
    for index, vector in enumerate(result.vectors):
        norm = math.sqrt(sum(value * value for value in vector))
        first = ", ".join(f"{value:.5g}" for value in vector[:5])
        lines.append(f"[{index}] |v|={norm:.6f}  first5=[{first}]")
    return lines


def _rerank_payload(binding, items: list[RerankItem], documents: list[str]) -> dict:
    return {
        "model": binding.model,
        "items": [
            {
                "index": item.index,
                "score": item.relevance_score,
                "document": _item_document(item, documents),
            }
            for item in items
        ],
    }


def _rerank_lines(binding, items: list[RerankItem], documents: list[str], top_k: int | None) -> list[str]:
    label = "all" if top_k is None else str(top_k)
    lines = [f"model={binding.model}  documents={len(documents)}  top_k={label}"]
    for item in items:
        document = _one_line(_item_document(item, documents))
        lines.append(f"#{item.index}  score={item.relevance_score:.6f}  {document}")
    return lines


def _item_document(item: RerankItem, documents: list[str]) -> str:
    if item.document is not None:
        return item.document
    if 0 <= item.index < len(documents):
        return documents[item.index]
    return ""


def _one_line(text: str, limit: int = 160) -> str:
    """Escape newlines/control characters and truncate for a one-line summary."""
    escaped = text.replace("\\", "\\\\").replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
    escaped = "".join(ch if ch.isprintable() else f"\\x{ord(ch):02x}" for ch in escaped)
    if len(escaped) > limit:
        escaped = escaped[: limit - 1] + "…"
    return escaped


_MEDIA_PURPOSES = ("embed", "rerank", "image", "audio", "video", "tts", "asr")


def _resolve_bindings(
    config: CLIConfig,
    args,
) -> tuple[ModelBinding | ModelBindings, ModelBindings | None, ModelBinding | None, list[ModelBinding]]:
    """Combine configuration models with the existing environment overrides.

    Flags and ``CLIVER_*`` variables keep their precedence: an explicit LLM
    setting replaces the configured LLM list, and any ``CLIVER_SYSTEM_ONE_*``
    variable replaces the configured System One list.  Media purposes come
    from the configuration only.

    A single chat binding (with at most one System One binding and no media
    purposes) keeps the legacy ``build_agent(binding, ...)`` shape; anything
    larger becomes a ``ModelBindings``.
    """
    explicit_llm = bool(args.model or args.provider or args.base_url or args.protocol or os.environ.get("CLIVER_MODEL"))
    if explicit_llm:
        llm_bindings = [
            llm_binding_from_env(
                model=args.model,
                provider=args.provider,
                base_url=args.base_url,
                protocol=args.protocol,
            )
        ]
    else:
        llm_bindings = list(config.models.get("llm") or ())
        if not llm_bindings:
            llm_bindings = [
                llm_binding_from_env(
                    model=args.model,
                    provider=args.provider,
                    base_url=args.base_url,
                    protocol=args.protocol,
                )
            ]

    configured = system_one_binding_from_env()
    if configured is not None:
        system_one_bindings = [configured]
    else:
        system_one_bindings = list(config.models.get("system_one") or ())

    system_one = system_one_bindings[0] if system_one_bindings else None
    media = {purpose: config.models[purpose] for purpose in _MEDIA_PURPOSES if config.models.get(purpose)}

    if len(llm_bindings) == 1 and not media and len(system_one_bindings) <= 1:
        return llm_bindings[0], None, system_one, system_one_bindings

    mounts: dict[str, object] = {"llm": llm_bindings, **media}
    if system_one_bindings:
        mounts["system_one"] = system_one_bindings
    model_bindings = ModelBindings(**mounts)
    return model_bindings, model_bindings, system_one, system_one_bindings


def _preflight(
    binding,
    model_bindings: ModelBindings | None,
    system_one_bindings: list[ModelBinding] | None = None,
) -> None:
    """Build configured providers now, so bad settings fail as a one-line error."""
    if model_bindings is None:
        targets = [binding, *(system_one_bindings or [])]
    else:
        targets = [*model_bindings.get_all("llm"), *model_bindings.get_all("system_one")]
    for target in targets:
        build = getattr(target, "build_provider", None)
        if build is not None:
            build()


def _report_mcp_problems(problems) -> None:
    for problem in problems:
        if problem.severity == "info":
            continue
        location = f" ({problem.path})" if problem.path else ""
        print(f"cliver: mcp: {problem.message}{location}", file=sys.stderr)


def _report_mcp(selection: MCPSelection) -> None:
    _report_mcp_problems(selection.problems)
    if selection.client is not None:
        print(f"cliver: mcp: {selection.summary}", file=sys.stderr)


def _parse_mcp_command_args(parser, args) -> dict:
    direct = (
        ("--call", args.call),
        ("--read-resource", args.read_resource),
        ("--get-prompt", args.get_prompt),
    )
    for flag, value in direct:
        if value is not None and not args.server:
            parser.error(f"{flag} requires --server")
        if value is not None and not value.strip():
            parser.error(f"{flag} needs a non-empty value")
    if args.args is not None and args.call is None and args.get_prompt is None:
        parser.error("--args requires --call or --get-prompt")
    if args.args is None:
        return {}
    try:
        value = json.loads(args.args)
    except json.JSONDecodeError as exc:
        parser.error(f"--args is not valid JSON: {exc}")
    if not isinstance(value, dict):
        parser.error("--args must be a JSON object")
    if args.get_prompt is not None and any(not isinstance(item, str) for item in value.values()):
        parser.error("--args values for --get-prompt must be strings")
    return value


def _run_listing_command(
    parser,
    command: str,
    config: CLIConfig,
    *,
    cwd: Path,
    args,
    mcp_arguments: dict | None = None,
) -> int:
    """List the effective skills or inspect the selected MCP servers, without an agent."""
    if command == "skills":
        entries = list_skills(config, cwd=cwd)
        if args.json:
            print(json.dumps(skills_payload(entries), ensure_ascii=False))
        else:
            for line in format_skills(entries):
                print(line)
        return 0
    return _run_mcp_command(parser, config, cwd=cwd, args=args, arguments=mcp_arguments or {})


def _run_mcp_command(parser, config: CLIConfig, *, cwd: Path, args, arguments: dict) -> int:
    selection = create_mcp_client(config, cwd=cwd)
    _report_mcp_problems(selection.problems)
    if args.server is not None and args.server not in selection.servers:
        available = ", ".join(selection.servers) or "none"
        parser.exit(2, f"{parser.prog}: error: unknown MCP server '{args.server}' (available: {available})\n")
    entries = list_servers(selection)
    if args.server is not None:
        entries = [entry for entry in entries if entry.name == args.server]

    if args.call is not None or args.read_resource is not None or args.get_prompt is not None:
        return _run_mcp_action(parser, selection, args, arguments)

    action = None
    if args.tools:
        if args.server is not None and len(selection.servers) > 1:
            selection = narrow_selection(selection, args.server)
        action = attach_tools(selection, entries)
    elif args.resources:
        action = attach_resources(selection, entries)
    elif args.prompts:
        action = attach_prompts(selection, entries)
    if action is not None:
        try:
            entries = asyncio.run(action)
        except KeyboardInterrupt:
            print(f"{parser.prog}: interrupted", file=sys.stderr)
            return 130

    if args.json:
        print(
            json.dumps(
                servers_payload(
                    entries,
                    include_tools=args.tools,
                    include_resources=args.resources,
                    include_prompts=args.prompts,
                ),
                ensure_ascii=False,
            )
        )
    else:
        for line in format_servers(
            entries,
            include_tools=args.tools,
            include_resources=args.resources,
            include_prompts=args.prompts,
        ):
            print(line)
    return 0


def _run_mcp_action(parser, selection: MCPSelection, args, arguments: dict) -> int:
    server = args.server
    try:
        if args.call is not None:
            items = asyncio.run(call_server_tool(selection, server, args.call, arguments))
            return _emit_mcp_tool_result(parser, server, args.call, items, as_json=args.json)
        if args.read_resource is not None:
            items = asyncio.run(read_server_resource(selection, server, args.read_resource))
            return _emit_mcp_resource_result(parser, server, args.read_resource, items, as_json=args.json)
        items = asyncio.run(render_server_prompt(selection, server, args.get_prompt, arguments))
        return _emit_mcp_prompt_result(parser, server, args.get_prompt, arguments, items, as_json=args.json)
    except KeyboardInterrupt:
        print(f"{parser.prog}: interrupted", file=sys.stderr)
        return 130


def _first_error(items: list[dict]) -> str | None:
    for item in items:
        if isinstance(item, dict) and "error" in item:
            return str(item["error"])
    return None


def _emit_mcp_error(parser, payload: dict, error: str, *, as_json: bool) -> int:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(f"{parser.prog}: error: {error}", file=sys.stderr)
    return 1


def _emit_mcp_tool_result(parser, server: str, tool: str, items: list[dict], *, as_json: bool) -> int:
    error = _first_error(items)
    if error is not None:
        payload = {"server": server, "tool": tool, "error": error}
        return _emit_mcp_error(parser, payload, error, as_json=as_json)
    if as_json:
        print(json.dumps({"server": server, "tool": tool, "content": items}, ensure_ascii=False))
    else:
        for block in items:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                print(block["text"])
            else:
                print(json.dumps(block, ensure_ascii=False))
    return 0


def _emit_mcp_resource_result(parser, server: str, uri: str, items: list[dict], *, as_json: bool) -> int:
    error = _first_error(items)
    if error is not None:
        payload = {"server": server, "uri": uri, "error": error}
        return _emit_mcp_error(parser, payload, error, as_json=as_json)
    contents: list[dict] = []
    for item in items:
        values = item.get("contents") if isinstance(item, dict) else None
        if isinstance(values, list):
            contents.extend(values)
    if as_json:
        print(json.dumps({"server": server, "uri": uri, "contents": contents}, ensure_ascii=False))
    else:
        for content in contents:
            if isinstance(content, dict) and isinstance(content.get("text"), str):
                print(content["text"])
            else:
                print(json.dumps(content, ensure_ascii=False))
    return 0


def _emit_mcp_prompt_result(
    parser,
    server: str,
    prompt: str,
    arguments: dict,
    items: list[dict],
    *,
    as_json: bool,
) -> int:
    error = _first_error(items)
    if error is not None:
        payload = {"server": server, "prompt": prompt, "error": error}
        return _emit_mcp_error(parser, payload, error, as_json=as_json)
    result = next((item for item in items if isinstance(item, dict)), {})
    if as_json:
        payload = {"server": server, "prompt": prompt, "arguments": arguments, "result": result}
        print(json.dumps(payload, ensure_ascii=False))
        return 0
    messages = result.get("messages")
    for message in messages if isinstance(messages, list) else []:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "prompt"))
        content = message.get("content")
        if isinstance(content, dict) and isinstance(content.get("text"), str):
            text = content["text"]
        elif isinstance(content, str):
            text = content
        else:
            text = json.dumps(content, ensure_ascii=False)
        print(f"{role}: {text}")
    return 0


async def _run(
    agent,
    prompt: str,
    skill: str | None,
    max_iterations: int | None,
    system_one_binding=None,
    mcp_client=None,
) -> None:
    """Stream one shot's assistant text to stdout and close the agent afterwards."""
    stream = None
    wrote = False
    last_char = ""
    try:
        if skill:
            stream = agent.stream_skill(skill, prompt, max_iterations=max_iterations)
        else:
            stream = agent.stream(prompt, max_iterations=max_iterations)
        async for chunk in stream:
            content = chunk.content or ""
            if content:
                sys.stdout.write(content)
                sys.stdout.flush()
                wrote = True
                last_char = content[-1]
        if wrote and last_char != "\n":
            sys.stdout.write("\n")
            sys.stdout.flush()
    finally:
        if stream is not None:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except asyncio.CancelledError:
                    pass
        await _close_agent(agent, system_one_binding, mcp_client)


async def _run_repl(
    agent,
    binding,
    max_iterations: int | None,
    system_one_binding=None,
    mcp_client=None,
    config_hint: str = "",
) -> int:
    try:
        return await run_repl(
            agent,
            max_iterations=max_iterations,
            model=getattr(binding, "model", ""),
            endpoint=_endpoint_hint(binding),
            config_hint=config_hint,
        )
    finally:
        await _close_agent(agent, system_one_binding, mcp_client)


def _endpoint_hint(binding) -> str:
    base_url = getattr(binding, "base_url", "") or ""
    protocol = getattr(binding, "protocol", "") or ""
    return f"{base_url} ({protocol} protocol)" if base_url else ""


async def _close_agent(agent, system_one_binding=None, mcp_client=None) -> None:
    try:
        await agent.aclose()
    finally:
        # A local System One model (laya) is caller-supplied, so the binding
        # never closes it — the CLI owns that provider and releases it here.
        # The explicit primary covers the legacy single-binding shape; the
        # bindings cover a configured System One list.  De-duplicate by
        # provider identity so a primary is closed once.
        providers = []
        if system_one_binding is not None:
            providers.append(system_one_binding)
        bindings = getattr(agent, "bindings", None)
        if bindings is not None and hasattr(bindings, "get_all"):
            providers.extend(bindings.get_all("system_one"))
        seen: set[int] = set()
        for item in providers:
            provider = getattr(item, "provider", None)
            if provider is None or id(provider) in seen:
                continue
            seen.add(id(provider))
            close = getattr(provider, "close", None)
            if close is not None:
                await close()
        if mcp_client is not None:
            await mcp_client.close()
