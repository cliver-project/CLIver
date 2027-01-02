"""The one-shot embed and rerank commands, offline."""

from __future__ import annotations

import io
import json
import sys
from types import SimpleNamespace

import cliver.cli as cli
import pytest
from cliver.config import CLIConfig, MCPSelection
from cliver_core import ProviderError, UsageInfo
from cliver_core.provider import EmbeddingsResult, RerankItem


class FakeBinding:
    model = "bge-m3"
    base_url = "https://example.test/v1"
    protocol = "openai"

    def build_provider(self):
        return None


class FakeRerankBinding(FakeBinding):
    model = "bge-reranker-v2-m3"


class PipedStdin(io.StringIO):
    def isatty(self) -> bool:
        return False


class TtyStdin(io.StringIO):
    def isatty(self) -> bool:
        return True


class FakeAgent:
    def __init__(self, content: str = "answer") -> None:
        self.content = content
        self.calls: list[tuple[str, str]] = []
        self.closed = False

    async def stream(self, prompt: str, **kwargs):
        self.calls.append(("stream", prompt))
        if self.content:
            yield SimpleNamespace(content=self.content)

    async def stream_skill(self, name: str, prompt: str, **kwargs):
        self.calls.append(("stream_skill", f"{name}:{prompt}"))
        if self.content:
            yield SimpleNamespace(content=self.content)

    async def aclose(self) -> None:
        self.closed = True


def patch_config(monkeypatch, models: dict, *, stdin=None) -> None:
    monkeypatch.setattr(cli, "load_environment", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "load_config", lambda **kwargs: CLIConfig(models=models))
    if stdin is not None:
        monkeypatch.setattr(sys, "stdin", stdin)


def patch_chat(monkeypatch, fake: FakeAgent) -> None:
    monkeypatch.setattr(cli, "load_environment", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "load_config", lambda **kwargs: CLIConfig())
    monkeypatch.setattr(cli, "create_mcp_client", lambda config, **kwargs: MCPSelection(client=None))
    monkeypatch.setattr(cli, "llm_binding_from_env", lambda **kwargs: FakeBinding())
    monkeypatch.setattr(cli, "system_one_binding_from_env", lambda: None)
    monkeypatch.setattr(cli, "system_one_policy_from_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "build_agent", lambda binding, **kwargs: fake)


def embed_result(*vectors: list[float], model: str = "bge-m3") -> EmbeddingsResult:
    return EmbeddingsResult(
        model=model,
        vectors=list(vectors),
        usage=UsageInfo(input_tokens=2, output_tokens=0),
    )


def test_embed_human_output(monkeypatch, capsys):
    patch_config(monkeypatch, {"embed": [FakeBinding()]})
    seen: list[tuple] = []

    async def fake_embed(*, texts, binding):
        seen.append((texts, binding))
        return embed_result([0.0, 1.0], [1.0, 0.0])

    monkeypatch.setattr(cli, "embed", fake_embed)

    assert cli.main(["embed", "hello", "world"]) == 0

    out = capsys.readouterr().out
    assert seen[0][0] == ["hello", "world"]
    assert "model=bge-m3  vectors=2  dim=2" in out
    assert "[0] |v|=1.000000  first5=[0, 1]" in out
    assert "[1] |v|=1.000000  first5=[1, 0]" in out


def test_embed_json_is_one_object(monkeypatch, capsys):
    patch_config(monkeypatch, {"embed": [FakeBinding()]})

    async def fake_embed(*, texts, binding):
        return embed_result([0.5, -0.25], [0.0, 1.0])

    monkeypatch.setattr(cli, "embed", fake_embed)

    assert cli.main(["embed", "hello", "world", "--json"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "model": "bge-m3",
        "dim": 2,
        "vectors": [[0.5, -0.25], [0.0, 1.0]],
        "usage": {"input_tokens": 2, "output_tokens": 0, "cache_read_input_tokens": None},
    }


def test_embed_reads_stdin_lines(monkeypatch, capsys):
    patch_config(monkeypatch, {"embed": [FakeBinding()]}, stdin=PipedStdin("first\n\nsecond\n"))
    seen: list[list[str]] = []

    async def fake_embed(*, texts, binding):
        seen.append(texts)
        return embed_result([0.0], [0.0])

    monkeypatch.setattr(cli, "embed", fake_embed)

    assert cli.main(["embed", "--json"]) == 0

    assert seen == [["first", "second"]]


def test_embed_combines_positional_and_text_file(monkeypatch, tmp_path, capsys):
    text_file = tmp_path / "texts.txt"
    text_file.write_text("from file\n\nsecond file line\n", encoding="utf-8")
    patch_config(monkeypatch, {"embed": [FakeBinding()]}, stdin=TtyStdin(""))
    seen: list[list[str]] = []

    async def fake_embed(*, texts, binding):
        seen.append(texts)
        return embed_result([0.0])

    monkeypatch.setattr(cli, "embed", fake_embed)

    assert cli.main(["embed", "from arg", "--text-file", str(text_file)]) == 0

    assert seen == [["from arg", "from file", "second file line"]]


def test_embed_combines_text_file_and_stdin(monkeypatch, tmp_path):
    text_file = tmp_path / "texts.txt"
    text_file.write_text("from file\n", encoding="utf-8")
    patch_config(monkeypatch, {"embed": [FakeBinding()]}, stdin=PipedStdin("from stdin\n"))
    seen: list[list[str]] = []

    async def fake_embed(*, texts, binding):
        seen.append(texts)
        return embed_result([0.0])

    monkeypatch.setattr(cli, "embed", fake_embed)

    assert cli.main(["embed", "--text-file", str(text_file), "--json"]) == 0

    assert seen == [["from file", "from stdin"]]


def test_embed_works_without_an_llm_binding(monkeypatch, capsys):
    patch_config(monkeypatch, {"embed": [FakeBinding()]})

    def unexpected(*args, **kwargs):
        raise AssertionError("embed must not need a chat model")

    monkeypatch.setattr(cli, "llm_binding_from_env", unexpected)
    monkeypatch.setattr(cli, "build_agent", unexpected)
    monkeypatch.setattr(cli, "create_mcp_client", unexpected)

    async def fake_embed(*, texts, binding):
        return embed_result([0.0])

    monkeypatch.setattr(cli, "embed", fake_embed)

    assert cli.main(["embed", "hello"]) == 0
    assert "dim=1" in capsys.readouterr().out


def test_rerank_human_output_and_top_k(monkeypatch, capsys):
    patch_config(monkeypatch, {"rerank": [FakeRerankBinding()]})
    seen: list[tuple] = []

    async def fake_rerank(*, query, documents, binding, top_k=None):
        seen.append((query, documents, binding, top_k))
        return [
            RerankItem(index=0, relevance_score=0.998267, document=documents[0]),
            RerankItem(index=2, relevance_score=0.021839, document="line one\nline two\x00"),
        ]

    monkeypatch.setattr(cli, "rerank", fake_rerank)

    assert (
        cli.main(
            [
                "rerank",
                "法国的首都是哪里？",
                "巴黎是法国的首都。",
                "柏林是德国的首都。",
                "第三段。",
                "--top-k",
                "2",
            ]
        )
        == 0
    )

    out = capsys.readouterr().out
    assert seen[0][0] == "法国的首都是哪里？"
    assert seen[0][1] == ["巴黎是法国的首都。", "柏林是德国的首都。", "第三段。"]
    assert seen[0][3] == 2
    assert "model=bge-reranker-v2-m3  documents=3  top_k=2" in out
    assert "#0  score=0.998267  巴黎是法国的首都。" in out
    assert "#2  score=0.021839  line one\\nline two\\x00" in out
    assert out.count("\n") == 3


def test_rerank_passes_none_when_top_k_is_omitted(monkeypatch):
    patch_config(monkeypatch, {"rerank": [FakeRerankBinding()]})
    seen: list[object] = []

    async def fake_rerank(*, query, documents, binding, top_k=None):
        seen.append(top_k)
        return []

    monkeypatch.setattr(cli, "rerank", fake_rerank)

    assert cli.main(["rerank", "q", "a", "b"]) == 0

    assert seen == [None]


def test_rerank_doc_file_json_array_and_jsonl(monkeypatch, tmp_path):
    patch_config(monkeypatch, {"rerank": [FakeRerankBinding()]})
    seen: list[list[str]] = []

    async def fake_rerank(*, query, documents, binding, top_k=None):
        seen.append(documents)
        return []

    monkeypatch.setattr(cli, "rerank", fake_rerank)
    array_file = tmp_path / "docs.json"
    array_file.write_text(json.dumps(["a", "b"]), encoding="utf-8")
    jsonl_file = tmp_path / "docs.jsonl"
    jsonl_file.write_text('"c"\n\n"d"\n', encoding="utf-8")

    assert cli.main(["rerank", "q", "--doc-file", str(array_file)]) == 0
    assert cli.main(["rerank", "q", "--doc-file", str(jsonl_file)]) == 0

    assert seen == [["a", "b"], ["c", "d"]]


def test_embed_json_and_out_carry_the_same_payload(monkeypatch, tmp_path, capsys):
    patch_config(monkeypatch, {"embed": [FakeBinding()]})

    async def fake_embed(*, texts, binding):
        return embed_result([0.5, -0.25])

    monkeypatch.setattr(cli, "embed", fake_embed)

    assert cli.main(["embed", "hello", "--json"]) == 0
    from_stdout = json.loads(capsys.readouterr().out)

    out_file = tmp_path / "embedded.json"
    assert cli.main(["embed", "hello", "--out", str(out_file)]) == 0
    human = capsys.readouterr().out
    assert "model=bge-m3" in human
    assert json.loads(out_file.read_text(encoding="utf-8")) == from_stdout


@pytest.mark.parametrize("command", ["embed", "rerank"])
def test_missing_purpose_exits_2_with_the_config_hint(monkeypatch, tmp_path, capsys, command):
    config = CLIConfig(models={}, paths=(), config_dir=tmp_path)
    monkeypatch.setattr(cli, "load_environment", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "load_config", lambda **kwargs: config)
    argv = [command, "hello"] if command == "embed" else [command, "query", "doc"]

    with pytest.raises(SystemExit) as excinfo:
        cli.main(argv)

    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert f"no {command} model configured" in err
    assert f'add "{command}" under "models"' in err
    assert str(tmp_path / "config.json") in err
    assert "Traceback" not in err


def test_embed_provider_error_exits_1_with_endpoint(monkeypatch, capsys):
    patch_config(monkeypatch, {"embed": [FakeBinding()]})

    async def fake_embed(*, texts, binding):
        raise ProviderError("HTTP 401: invalid key")

    monkeypatch.setattr(cli, "embed", fake_embed)

    assert cli.main(["embed", "hello"]) == 1

    err = capsys.readouterr().err
    assert "cliver: error: HTTP 401: invalid key" in err
    assert "endpoint: https://example.test/v1 (openai protocol)" in err


def test_chat_still_escapes_a_prompt_that_starts_with_embed(monkeypatch, capsys):
    fake = FakeAgent("the answer")
    patch_chat(monkeypatch, fake)

    assert cli.main(["chat", "embed", "hello", "--yes"]) == 0

    assert fake.calls == [("stream", "embed hello")]
    assert "the answer" in capsys.readouterr().out


def test_embed_requires_a_text(monkeypatch):
    patch_config(monkeypatch, {"embed": [FakeBinding()]}, stdin=TtyStdin(""))

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["embed"])

    assert excinfo.value.code == 2


def test_rerank_requires_documents(monkeypatch):
    patch_config(monkeypatch, {"rerank": [FakeRerankBinding()]})

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["rerank", "query"])

    assert excinfo.value.code == 2


def test_rerank_rejects_a_non_positive_top_k(monkeypatch):
    patch_config(monkeypatch, {"rerank": [FakeRerankBinding()]})

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["rerank", "query", "doc", "--top-k", "0"])

    assert excinfo.value.code == 2
