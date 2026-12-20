"""``web.search`` / ``web.fetch`` configuration and provider-bound tool building."""

from __future__ import annotations

import json

import pytest
from cliver.config import CLIConfig, WebProviderConfig, load_config
from cliver.web_tools import build_web_tools
from cliver_core import web as core_web


def _write(path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _load(tmp_path, data, env=None):
    config_dir = tmp_path / "conf"
    _write(config_dir / "config.json", data)
    return load_config(
        config_dir=config_dir,
        cwd=tmp_path / "project",
        home=tmp_path / "home",
        env={"DEEPSEEK_API_KEY": "deepseek-dummy", **(env or {})},
    )


def test_web_search_and_fetch_sections_load_with_provider_defaults(tmp_path):
    config = _load(
        tmp_path,
        {
            "web": {
                "search": {"provider": "deepseek", "base_url": "https://api.deepseek.com/v1", "timeout": 12},
                "fetch": {"provider": "deepseek"},
            }
        },
    )

    assert config.web_search == WebProviderConfig(
        provider="deepseek",
        api_key="deepseek-dummy",
        base_url="https://api.deepseek.com/v1",
        timeout=12.0,
    )
    assert config.web_fetch == WebProviderConfig(
        provider="deepseek", api_key="deepseek-dummy", base_url="", timeout=30.0
    )


def test_web_shared_provider_block_configures_both_when_supported(tmp_path):
    config = _load(
        tmp_path,
        {"web": {"provider": "deepseek", "api_key_env": "DEEPSEEK_API_KEY", "timeout": 8}},
    )
    assert config.web_search is not None and config.web_fetch is not None
    assert config.web_search.timeout == config.web_fetch.timeout == 8.0

    search_only = _load(tmp_path, {"web": {"provider": "brave", "api_key": "brave-dummy"}})
    assert search_only.web_search is not None
    assert search_only.web_search.provider == "brave"
    assert search_only.web_fetch is None

    disabled_fetch = _load(
        tmp_path,
        {"web": {"provider": "deepseek", "api_key": "dummy", "fetch": False}},
    )
    assert disabled_fetch.web_search is not None
    assert disabled_fetch.web_fetch is None


def test_omitted_web_fetch_reuses_web_search_when_fetch_capable(tmp_path):
    config = _load(tmp_path, {"web": {"search": {"provider": "deepseek"}}})
    assert config.web_search is not None
    assert config.web_fetch == config.web_search

    search_only = _load(tmp_path, {"web": {"search": {"provider": "brave", "api_key": "b"}}})
    assert search_only.web_search is not None
    assert search_only.web_fetch is None


def test_web_config_project_section_merges_over_user(tmp_path):
    config_dir = tmp_path / "conf"
    project = tmp_path / "project"
    _write(
        config_dir / "config.json",
        {
            "web": {
                "search": {
                    "provider": "deepseek",
                    "api_key": "user-dummy",
                    "base_url": "https://user.test",
                }
            }
        },
    )
    _write(
        project / ".cliver" / "config.json",
        {"web": {"search": {"base_url": "https://project.test"}, "fetch": {"provider": "tavily", "api_key": "t"}}},
    )

    config = load_config(config_dir=config_dir, cwd=project, home=tmp_path / "home", env={})

    assert config.web_search is not None
    assert config.web_search.provider == "deepseek"
    assert config.web_search.api_key == "user-dummy"
    assert config.web_search.base_url == "https://project.test"
    assert config.web_fetch == WebProviderConfig(provider="tavily", api_key="t", base_url="", timeout=30.0)


@pytest.mark.parametrize(
    ("web", "needle"),
    [
        ({"nope": {}}, "unknown web key"),
        ({"search": {"provider": "unknown", "api_key": "k"}}, "unknown web provider"),
        ({"fetch": {"provider": "brave", "api_key": "k"}}, "does not support fetch"),
        ({"search": {"provider": "deepseek", "api_key_env": "MISSING_KEY"}}, "MISSING_KEY"),
        ({"search": {"provider": "deepseek", "api_key": "k", "timeout": 0}}, "timeout"),
        ({"search": {"provider": "deepseek", "api_key": "k", "extra": 1}}, "unknown key"),
    ],
)
def test_web_config_rejects_invalid_settings(tmp_path, web, needle):
    config_dir = tmp_path / "conf"
    _write(config_dir / "config.json", {"web": web})

    with pytest.raises(ValueError, match=needle):
        load_config(config_dir=config_dir, cwd=tmp_path / "project", home=tmp_path / "home", env={})


def test_web_config_requires_a_key_for_the_provider(tmp_path):
    config_dir = tmp_path / "conf"
    _write(config_dir / "config.json", {"web": {"search": {"provider": "deepseek"}}})

    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        load_config(config_dir=config_dir, cwd=tmp_path / "project", home=tmp_path / "home", env={})


def test_build_web_tools_from_config_and_env(monkeypatch):
    config = CLIConfig(
        web_search=WebProviderConfig("deepseek", api_key="dummy"),
        web_fetch=WebProviderConfig("deepseek", api_key="dummy"),
    )
    tools = build_web_tools(config, env={})
    assert [tool.name for tool in tools] == ["WebSearch", "WebFetch"]

    env_only = build_web_tools(
        CLIConfig(),
        env={"CLIVER_SEARCH_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "dummy"},
    )
    assert [tool.name for tool in env_only] == ["WebSearch", "WebFetch"]

    search_only = build_web_tools(
        CLIConfig(),
        env={"CLIVER_SEARCH_PROVIDER": "brave", "BRAVE_API_KEY": "dummy"},
    )
    assert [tool.name for tool in search_only] == ["WebSearch"]

    fetch_only = build_web_tools(
        CLIConfig(),
        env={"CLIVER_FETCH_PROVIDER": "tavily", "TAVILY_API_KEY": "dummy"},
    )
    assert [tool.name for tool in fetch_only] == ["WebFetch"]

    with pytest.raises(ValueError, match="unknown web provider"):
        build_web_tools(
            CLIConfig(),
            env={"CLIVER_SEARCH_PROVIDER": "nope", "CLIVER_SEARCH_API_KEY": "dummy"},
        )


def test_build_web_tools_env_provider_overrides_config(monkeypatch):
    config = CLIConfig(web_search=WebProviderConfig("deepseek", api_key="config-dummy"))

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"results": [{"title": "T", "url": "https://t.test", "content": "S"}]}'

    seen = []

    def fake_urlopen(request, timeout=None):
        seen.append(request.full_url)
        return _Resp()

    monkeypatch.setattr(core_web.urllib.request, "urlopen", fake_urlopen)
    tools = build_web_tools(
        config,
        env={"CLIVER_SEARCH_PROVIDER": "tavily", "TAVILY_API_KEY": "tavily-dummy"},
    )

    assert [tool.name for tool in tools] == ["WebSearch", "WebFetch"]
    result = tools[0].execute(query="hello")
    assert "T" in result[0]["text"]
    assert seen == ["https://api.tavily.com/search"]


def test_web_providers_map_default_fallback_and_disabled(tmp_path):
    config = _load(
        tmp_path,
        {
            "web": {
                "default_provider": "tencent",
                "fallback": ["bocha", "deepseek"],
                "providers": {
                    "tencent": {"api_key_env": "TENCENT_SEARCH_API_KEY", "count": 10},
                    "bocha": {"api_key_env": "BOCHA_API_KEY", "count": 5},
                    "deepseek": {"api_key_env": "DEEPSEEK_API_KEY"},
                    "brave": {"enabled": False},
                },
            }
        },
        env={
            "TENCENT_SEARCH_API_KEY": "tencent-dummy",
            "BOCHA_API_KEY": "bocha-dummy",
            "DEEPSEEK_API_KEY": "deepseek-dummy",
        },
    )

    assert set(config.web_providers) == {"tencent", "bocha", "deepseek", "brave"}
    assert config.web_providers["tencent"] == WebProviderConfig(
        provider="tencent", api_key="tencent-dummy", base_url="", timeout=30.0, count=10
    )
    assert config.web_providers["bocha"].count == 5
    assert config.web_providers["brave"] == WebProviderConfig(provider="brave", enabled=False)
    assert config.web_default_provider == "tencent"
    assert config.web_fallback_providers == ("bocha", "deepseek")
    assert config.web_fetch is None  # tencent is search-only


def test_web_providers_default_fetch_provider_reuses_map_entry(tmp_path):
    config = _load(tmp_path, {"web": {"providers": {"deepseek": {"api_key_env": "DEEPSEEK_API_KEY"}}}})

    assert config.web_default_provider == "deepseek"
    assert config.web_fetch is not None
    assert config.web_fetch.provider == "deepseek"
    assert config.web_fetch.api_key == "deepseek-dummy"


@pytest.mark.parametrize(
    ("web", "needle"),
    [
        ({"providers": []}, "must be an object"),
        ({"providers": {"nope": {"api_key": "k"}}}, "unknown web provider"),
        ({"providers": {"tencent": {"api_key": "k", "extra": 1}}}, "unknown key"),
        ({"providers": {"tencent": {"api_key_env": "MISSING"}}}, "MISSING"),
        ({"providers": {"tencent": {"api_key": "k", "count": 0}}}, "count"),
        ({"providers": {"tencent": {"api_key": "k", "count": 51}}}, "between 1 and 50"),
        (
            {"default_provider": "tencent", "providers": {"bocha": {"api_key": "k"}}},
            "not an enabled configured provider",
        ),
        (
            {"default_provider": "brave", "providers": {"brave": {"enabled": False}}},
            "not an enabled configured provider",
        ),
        ({"fallback": ["tavily"], "providers": {"bocha": {"api_key": "k"}}}, "not an enabled configured provider"),
        ({"fallback": "bocha", "providers": {"bocha": {"api_key": "k"}}}, "must be a list"),
        ({"providers": {"bocha": {"enabled": "yes", "api_key": "k"}}}, "enabled must be a boolean"),
    ],
)
def test_web_provider_map_rejects_invalid_settings(tmp_path, web, needle):
    config_dir = tmp_path / "conf"
    _write(config_dir / "config.json", {"web": web})

    with pytest.raises(ValueError, match=needle):
        load_config(config_dir=config_dir, cwd=tmp_path / "project", home=tmp_path / "home", env={})


def test_build_web_tools_from_provider_map_selects_provider(monkeypatch):
    config = CLIConfig(
        web_providers={
            "tencent": WebProviderConfig("tencent", api_key="tencent-dummy"),
            "bocha": WebProviderConfig("bocha", api_key="bocha-dummy"),
        },
        web_default_provider="tencent",
        web_fallback_providers=("bocha",),
    )

    class _Resp:
        def __init__(self, payload):
            self._body = json.dumps(payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return self._body

    seen = []

    def fake_urlopen(request, timeout=None):
        seen.append(request.full_url)
        if "api.wsa.cloud.tencent.com" in request.full_url:
            return _Resp(
                {"Response": {"Pages": [json.dumps({"title": "T", "url": "https://t.test", "passage": "TS"})]}}
            )
        return _Resp(
            {"code": 200, "data": {"webPages": {"value": [{"name": "B", "url": "https://b.test", "snippet": "BS"}]}}}
        )

    monkeypatch.setattr(core_web.urllib.request, "urlopen", fake_urlopen)
    tools = build_web_tools(config, env={})

    assert [tool.name for tool in tools] == ["WebSearch"]
    default_result = tools[0].execute(query="hello")
    assert "Provider: tencent" in default_result[0]["text"]
    assert "https://t.test" in default_result[0]["text"]
    selected_result = tools[0].execute(query="hello", provider="bocha")
    assert "Provider: bocha" in selected_result[0]["text"]
    assert "https://b.test" in selected_result[0]["text"]
    assert seen == [
        "https://api.wsa.cloud.tencent.com/SearchPro",
        "https://api.bocha.cn/v1/web-search",
    ]


def test_build_web_tools_env_provider_overrides_default_provider_map(monkeypatch):
    config = CLIConfig(
        web_providers={
            "tencent": WebProviderConfig("tencent", api_key="tencent-dummy"),
            "bocha": WebProviderConfig("bocha", api_key="bocha-dummy"),
        },
        web_default_provider="tencent",
    )

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"code": 200, "data": {"webPages": {"value": [{"name": "B", "url": "https://b.test"}]}}}'

    seen = []

    def fake_urlopen(request, timeout=None):
        seen.append(request.full_url)
        return _Resp()

    monkeypatch.setattr(core_web.urllib.request, "urlopen", fake_urlopen)
    tools = build_web_tools(
        config,
        env={"CLIVER_SEARCH_PROVIDER": "bocha", "CLIVER_SEARCH_API_KEY": "env-bocha-key"},
    )

    result = tools[0].execute(query="hello")
    assert "Provider: bocha" in result[0]["text"]
    assert seen == ["https://api.bocha.cn/v1/web-search"]


def test_web_providers_tencent_secret_credentials_from_env(tmp_path):
    config = _load(
        tmp_path,
        {"web": {"providers": {"tencent": {}}}},
        env={"TENCENTCLOUD_SECRET_ID": "secret-id-dummy", "TENCENTCLOUD_SECRET_KEY": "secret-key-dummy"},
    )

    tencent = config.web_providers["tencent"]
    assert tencent.api_key == ""
    assert tencent.secret_id == "secret-id-dummy"
    assert tencent.secret_key == "secret-key-dummy"
    assert "secret-key-dummy" not in repr(tencent)


def test_web_providers_tencent_secret_env_fields_and_missing_pair(tmp_path):
    config = _load(
        tmp_path,
        {"web": {"providers": {"tencent": {"secret_id_env": "MY_SECRET_ID", "secret_key_env": "MY_SECRET_KEY"}}}},
        env={"MY_SECRET_ID": "my-id", "MY_SECRET_KEY": "my-key"},
    )
    assert config.web_providers["tencent"].secret_id == "my-id"
    assert config.web_providers["tencent"].secret_key == "my-key"

    config_dir = tmp_path / "missing"
    _write(config_dir / "config.json", {"web": {"providers": {"tencent": {"secret_id_env": "MY_SECRET_ID"}}}})
    with pytest.raises(ValueError, match="MY_SECRET_KEY|SECRET_KEY|secret_key"):
        load_config(
            config_dir=config_dir, cwd=tmp_path / "project", home=tmp_path / "home", env={"MY_SECRET_ID": "my-id"}
        )


def test_build_web_tools_tencent_tc3_uses_wsa_endpoint(monkeypatch):
    config = CLIConfig(
        web_providers={"tencent": WebProviderConfig("tencent", secret_id="AKIDtest", secret_key="secretkey")},
        web_default_provider="tencent",
    )

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"Response": {"Pages": ["{\\"title\\":\\"T\\",\\"url\\":\\"https://t.test\\"}"]}}'

    seen = []

    def fake_urlopen(request, timeout=None):
        seen.append(request)
        return _Resp()

    monkeypatch.setattr(core_web.urllib.request, "urlopen", fake_urlopen)
    tools = build_web_tools(config, env={})

    result = tools[0].execute(query="hello")

    assert "Provider: tencent" in result[0]["text"]
    assert "https://t.test" in result[0]["text"]
    assert seen[0].full_url == "https://wsa.tencentcloudapi.com/"
    assert any(
        key.lower() == "authorization" and val.startswith("TC3-HMAC-SHA256 ") for key, val in seen[0].header_items()
    )


def test_build_web_tools_generic_secret_env_pair_uses_tc3(monkeypatch):
    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"Response": {"Pages": ["{\\"title\\":\\"T\\",\\"url\\":\\"https://t.test\\"}"]}}'

    seen = []

    def fake_urlopen(request, timeout=None):
        seen.append(request)
        return _Resp()

    monkeypatch.setattr(core_web.urllib.request, "urlopen", fake_urlopen)
    tools = build_web_tools(
        CLIConfig(),
        env={
            "CLIVER_SEARCH_PROVIDER": "tencent",
            "CLIVER_SEARCH_SECRET_ID": "cliver-id",
            "CLIVER_SEARCH_SECRET_KEY": "cliver-key",
        },
    )

    result = tools[0].execute(query="hello")

    assert "Provider: tencent" in result[0]["text"]
    assert seen[0].full_url == "https://wsa.tencentcloudapi.com/"
    assert any(
        key.lower() == "authorization" and val.startswith("TC3-HMAC-SHA256 Credential=cliver-id/")
        for key, val in seen[0].header_items()
    )
