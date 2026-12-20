"""Live: search providers against real APIs (missing keys warn and skip)."""

from __future__ import annotations

import os

import pytest

from cliver_core.tests.live.support import (
    LIVE_OFF_REASON,
    live_enabled,
    load_env_file,
    skip_unless_keys,
    skip_with_warning,
)
from cliver_core.web import SearchOptions, create_web_provider

pytestmark = pytest.mark.skipif(not live_enabled(), reason=LIVE_OFF_REASON)


def _has_tencent_credentials() -> bool:
    load_env_file()
    if any(os.environ.get(name, "").strip() for name in ("TENCENT_SEARCH_API_KEY", "TENCENTCLOUD_WSA_APIKEY")):
        return True
    secret_pairs = (
        ("TENCENTCLOUD_SECRET_ID", "TENCENTCLOUD_SECRET_KEY"),
        ("TENCENT_SECRET_ID", "TENCENT_SECRET_KEY"),
    )
    return any(all(os.environ.get(name, "").strip() for name in pair) for pair in secret_pairs)


def _require_tencent_credentials() -> None:
    if not _has_tencent_credentials():
        skip_with_warning(
            "live verification skipped: set TENCENT_SEARCH_API_KEY (or TENCENTCLOUD_WSA_APIKEY), "
            "or TENCENTCLOUD_SECRET_ID and TENCENTCLOUD_SECRET_KEY"
        )


def test_tencent_search_live() -> None:
    _require_tencent_credentials()
    provider = create_web_provider("tencent", timeout=30)

    response = provider.search_response("人工智能发展现状", SearchOptions(count=3))

    assert response.provider == "tencent"
    assert response.results
    assert response.results[0].url.startswith(("http://", "https://"))


def test_tencent_tc3_search_live() -> None:
    load_env_file()
    secret_id = os.environ.get("TENCENTCLOUD_SECRET_ID", "").strip() or os.environ.get("TENCENT_SECRET_ID", "").strip()
    secret_key = (
        os.environ.get("TENCENTCLOUD_SECRET_KEY", "").strip() or os.environ.get("TENCENT_SECRET_KEY", "").strip()
    )
    if not (secret_id and secret_key):
        skip_with_warning(
            "live verification skipped: set TENCENTCLOUD_SECRET_ID and TENCENTCLOUD_SECRET_KEY for TC3 signing"
        )
    provider = create_web_provider("tencent", secret_id=secret_id, secret_key=secret_key, timeout=30)

    response = provider.search_response("人工智能发展现状", SearchOptions(count=3))

    assert response.provider == "tencent"
    assert response.results
    assert response.results[0].url.startswith(("http://", "https://"))


def test_bocha_search_live() -> None:
    skip_unless_keys("BOCHA_API_KEY")
    provider = create_web_provider("bocha", timeout=30)

    response = provider.search_response("人工智能发展现状", SearchOptions(count=3))

    assert response.provider == "bocha"
    assert response.results
    assert response.results[0].url.startswith(("http://", "https://"))


def test_deepseek_search_and_fetch_live() -> None:
    skip_unless_keys("DEEPSEEK_API_KEY")
    provider = create_web_provider("deepseek", timeout=30)

    search = provider.search_response("DeepSeek API documentation", SearchOptions(count=3))
    assert search.provider == "deepseek"
    assert search.results
    assert search.results[0].url.startswith(("http://", "https://"))

    page = provider.fetch(search.results[0].url)
    assert page.content
    assert page.url == search.results[0].url
