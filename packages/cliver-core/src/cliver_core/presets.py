"""Ready-made :class:`~cliver_core.bindings.ModelBinding` factories for well-known providers.

Each factory returns a **fresh** binding on every call — a binding owns the
provider it builds, and :meth:`~cliver_core.bindings.ModelBinding.aclose`
closes it; one shared binding across agents would let one agent close a
provider another is still streaming on.  The API key comes from the brand's
conventional environment variable(s) (:data:`API_KEY_ENV`) when set — read at
**call time**, after dotenv/config load, never at import — and is the empty
string otherwise; the first
:meth:`~cliver_core.bindings.ModelBinding.build_provider` then fails with a
message naming the exact variable to set.

``provider_name`` and ``protocol`` are pinned, and ``base_url`` stays empty so
the provider registry's ``default_base_url`` is the single source of truth for
each brand's endpoint.  The exception is a vendor identifier the endpoint
depends on: the Bailian presets compose the workspace-dedicated host from
``workspace_id`` / ``region`` when one is supplied, so core still receives
only the final URL.  Media presets likewise pin the endpoint ``path``
explicitly — ``minimax_image`` / ``minimax_tts`` / ``minimax_asr`` name
``/image_generation`` / ``/t2a_v2`` / ``/speech_to_text`` and ``seedance``
names the Ark task endpoint ``/contents/generations/tasks`` on the binding
instead of falling back to the provider's brand map (pass ``path=None`` to
defer to the brand map, or another path to override).
``**params`` become the binding's default call options
and fold through the matching per-purpose
:class:`~cliver_core.bindings.ModelBinding` factory (e.g. ``minimax_tts``
accepts ``voice=`` / ``response_format=``; ``minimax_asr`` accepts
``language=`` — sent as an HTTP header on MiniMax's speech-to-text — and
``response_format=``).  Every factory also accepts an
explicit ``api_key`` (wins over the environment, including ``""``) and a
``base_url`` override — for MiniMax media that is also how you reach the
other platform (``api.minimax.io``).

Usage::

    import cliver_core.presets as presets

    agent = AgentCore(ModelBindings(llm=presets.deepseek_anthropic()))
    ...
"""

from __future__ import annotations

import os
from typing import Any, Mapping, Sequence

from cliver_core.bindings import ModelBinding
from cliver_core.provider.providers import API_KEY_ENV

__all__ = [
    "bailian_system_one",
    "dashscope_background",
    "dashscope_image",
    "dashscope_video",
    "deepseek",
    "deepseek_anthropic",
    "deepseek_responses",
    "glm",
    "glm_anthropic",
    "glm_responses",
    "minimax_anthropic",
    "minimax_asr",
    "minimax_image",
    "minimax_responses",
    "minimax_tts",
    "qwen",
    "qwen_image",
    "qwen_responses",
    "seedance",
    "typesafe_system_one",
]


def _api_key(api_key: str | None, brand: str) -> str:
    """Explicit *api_key* wins (including ``""``); else the brand's env vars, read now."""
    if api_key is not None:
        return api_key
    for env_var in API_KEY_ENV.get(brand, ()):
        if os.environ.get(env_var):
            return os.environ[env_var]
    return ""


def _bailian_host(workspace_id: str, region: str, path: str) -> str:
    """Compose a workspace-dedicated Bailian host, or ``""`` for the shared one.

    Bailian API keys belong to a business workspace.  A workspace-scoped key
    can call the dedicated host ``https://{workspace_id}.{region}.maas.aliyuncs.com``;
    keys used on the shared ``dashscope.aliyuncs.com`` host need no workspace.
    The composition happens here, in the brand preset — core only ever
    receives the final URL through the binding's ``base_url``.
    """
    workspace = workspace_id.strip()
    if not workspace:
        return ""
    zone = region.strip() or "cn-beijing"
    if any(ch in workspace for ch in "/\\ \t\r\n"):
        raise ValueError(f"invalid Bailian workspace id {workspace_id!r}")
    if any(ch in zone for ch in "/\\ \t\r\n"):
        raise ValueError(f"invalid Bailian region {region!r}")
    return f"https://{workspace}.{zone}.maas.aliyuncs.com/{path}"


def deepseek(
    *,
    api_key: str | None = None,
    model: str = "deepseek-v4-flash",
    base_url: str = "",
    **params: Any,
) -> ModelBinding:
    """DeepSeek chat over its OpenAI-compatible endpoint."""
    return ModelBinding.llm(
        model=model,
        api_key=_api_key(api_key, "deepseek"),
        base_url=base_url,
        protocol="openai",
        provider_name="deepseek",
        **params,
    )


def deepseek_anthropic(
    *, api_key: str | None = None, model: str = "deepseek-v4-flash", base_url: str = "", **params: Any
) -> ModelBinding:
    """DeepSeek chat over its Anthropic-compatible endpoint."""
    return ModelBinding.llm(
        model=model,
        api_key=_api_key(api_key, "deepseek"),
        base_url=base_url,
        protocol="anthropic",
        provider_name="deepseek",
        **params,
    )


def deepseek_responses(
    *,
    api_key: str | None = None,
    model: str = "deepseek-v4-flash",
    base_url: str = "",
    hosted_tools: Sequence[Mapping[str, Any]] | None = None,
    **params: Any,
) -> ModelBinding:
    """DeepSeek chat over its stateless Responses-compatible endpoint."""
    return ModelBinding.llm(
        model=model,
        api_key=_api_key(api_key, "deepseek"),
        base_url=base_url,
        protocol="responses",
        provider_name="deepseek",
        hosted_tools=hosted_tools,
        **params,
    )


def minimax_anthropic(
    *, api_key: str | None = None, model: str = "MiniMax-M3", base_url: str = "", **params: Any
) -> ModelBinding:
    """MiniMax chat — the brand's only chat preset (its Anthropic-compatible endpoint)."""
    return ModelBinding.llm(
        model=model,
        api_key=_api_key(api_key, "minimax"),
        base_url=base_url,
        protocol="anthropic",
        provider_name="minimax",
        **params,
    )


def minimax_responses(
    *,
    api_key: str | None = None,
    model: str = "MiniMax-M4",
    base_url: str = "",
    hosted_tools: Sequence[Mapping[str, Any]] | None = None,
    **params: Any,
) -> ModelBinding:
    """MiniMax chat over its stateless Responses-compatible endpoint."""
    return ModelBinding.llm(
        model=model,
        api_key=_api_key(api_key, "minimax"),
        base_url=base_url,
        protocol="responses",
        provider_name="minimax",
        hosted_tools=hosted_tools,
        **params,
    )


def glm(*, api_key: str | None = None, model: str = "glm-5.3", base_url: str = "", **params: Any) -> ModelBinding:
    """GLM chat over Zhipu's OpenAI-compatible endpoint."""
    return ModelBinding.llm(
        model=model,
        api_key=_api_key(api_key, "glm"),
        base_url=base_url,
        protocol="openai",
        provider_name="glm",
        **params,
    )


def glm_anthropic(
    *,
    api_key: str | None = None,
    model: str = "glm-5.3",
    base_url: str = "",
    **params: Any,
) -> ModelBinding:
    """GLM chat over Zhipu's Anthropic-compatible endpoint."""
    return ModelBinding.llm(
        model=model,
        api_key=_api_key(api_key, "glm"),
        base_url=base_url,
        protocol="anthropic",
        provider_name="glm",
        **params,
    )


def glm_responses(
    *,
    api_key: str | None = None,
    model: str = "glm-5.4",
    base_url: str = "",
    hosted_tools: Sequence[Mapping[str, Any]] | None = None,
    **params: Any,
) -> ModelBinding:
    """GLM chat over Zhipu's stateless Responses-compatible endpoint."""
    return ModelBinding.llm(
        model=model,
        api_key=_api_key(api_key, "glm"),
        base_url=base_url,
        protocol="responses",
        provider_name="glm",
        hosted_tools=hosted_tools,
        **params,
    )


def qwen(
    *,
    api_key: str | None = None,
    model: str = "qwen-plus",
    base_url: str = "",
    workspace_id: str = "",
    region: str = "cn-beijing",
    **params: Any,
) -> ModelBinding:
    """Qwen chat over DashScope's OpenAI-compatible endpoint.

    ``workspace_id`` composes the workspace-dedicated Bailian host
    (``https://{workspace_id}.{region}.maas.aliyuncs.com/compatible-mode/v1``)
    for workspace-scoped keys; without it the shared DashScope endpoint
    applies.  An explicit ``base_url`` wins over both.  Keys are
    region-bound: a key from another region needs either a matching
    ``region`` with a workspace id or an explicit ``base_url`` override.
    """
    return ModelBinding.llm(
        model=model,
        api_key=_api_key(api_key, "qwen"),
        base_url=base_url or _bailian_host(workspace_id, region, "compatible-mode/v1"),
        protocol="openai",
        provider_name="qwen",
        **params,
    )


def qwen_responses(
    *,
    api_key: str | None = None,
    model: str = "qwen3.8-flash",
    base_url: str = "",
    workspace_id: str = "",
    region: str = "cn-beijing",
    hosted_tools: Sequence[Mapping[str, Any]] | None = None,
    **params: Any,
) -> ModelBinding:
    """Qwen chat over DashScope's stateless Responses-compatible endpoint."""
    return ModelBinding.llm(
        model=model,
        api_key=_api_key(api_key, "qwen"),
        base_url=base_url or _bailian_host(workspace_id, region, "compatible-mode/v1"),
        protocol="responses",
        provider_name="qwen",
        hosted_tools=hosted_tools,
        **params,
    )


def qwen_image(
    *,
    api_key: str | None = None,
    model: str = "qwen-image-3.0",
    base_url: str = "",
    workspace_id: str = "",
    region: str = "cn-beijing",
    path: str | None = "/services/aigc/multimodal-generation/generation",
    **params: Any,
) -> ModelBinding:
    """Qwen-Image generation — reference-aware and synchronous.

    The endpoint path (``/services/aigc/multimodal-generation/generation``)
    is pinned explicitly on the binding (``path=None`` defers to the
    provider's brand map).  The prompt is the instruction and each
    ``media`` image is a reference shown to the model (qwen-image-3.0
    accepts 1–3; the prompt can address them as "image 1", "image 2", …).
    Local bytes (base64 / ``data:``) pass straight through — this wire
    accepts them directly, no upload — and public ``http(s)`` URLs pass
    through.  Options (``size``, ``n``, ``negative_prompt``,
    ``prompt_extend``, ``seed`` …) ride ``parameters``; sizes may be
    written either ``x`` or ``*`` separated.  The result is returned in the
    same request (no task polling).  The binding pins the
    ``qwen_image_messages`` wire shape: every reference image rides the
    content array, with no fixed limit.

    ``workspace_id`` composes the workspace-dedicated Bailian native host
    (``https://{workspace_id}.{region}.maas.aliyuncs.com/api/v1``); without
    it the shared DashScope endpoint applies.  An explicit ``base_url``
    wins over both.  Keys are region-bound: a key from another region
    needs either a matching ``region`` with a workspace id or an explicit
    ``base_url`` override.
    """
    return ModelBinding.image(
        model=model,
        api_key=_api_key(api_key, "qwen-image"),
        base_url=base_url or _bailian_host(workspace_id, region, "api/v1"),
        protocol="openai",
        provider_name="qwen-image",
        path=path,
        wire_shape="qwen_image_messages",
        **params,
    )


def minimax_image(
    *,
    api_key: str | None = None,
    model: str = "image-01",
    base_url: str = "",
    path: str | None = "/image_generation",
    **params: Any,
) -> ModelBinding:
    """MiniMax image generation — the endpoint path (``/image_generation``) is
    pinned explicitly on the binding; ``path=None`` defers to the provider's
    brand map.

    Media posts ride the brand's chat leaf (its only provider class); a
    ``base_url`` override maps ``…/anthropic`` to the sibling ``…/v1``
    media root.  The binding pins the ``minimax_image`` wire shape, which
    accepts no reference media.
    """
    return ModelBinding.image(
        model=model,
        api_key=_api_key(api_key, "minimax"),
        base_url=base_url,
        protocol="anthropic",
        provider_name="minimax",
        path=path,
        wire_shape="minimax_image",
        **params,
    )


def minimax_tts(
    *,
    api_key: str | None = None,
    model: str = "speech-2.8-hd",
    base_url: str = "",
    path: str | None = "/t2a_v2",
    **params: Any,
) -> ModelBinding:
    """MiniMax speech synthesis — the endpoint path (``/t2a_v2``) is pinned
    explicitly on the binding (``path=None`` defers to the provider's brand
    map); ``voice`` / ``response_format`` are default params.

    Media posts ride the brand's chat leaf (its only provider class); a
    ``base_url`` override maps ``…/anthropic`` to the sibling ``…/v1``
    media root.  The binding pins the ``minimax_tts`` wire shape, which
    accepts no reference media.
    """
    return ModelBinding.tts(
        model=model,
        api_key=_api_key(api_key, "minimax"),
        base_url=base_url,
        protocol="anthropic",
        provider_name="minimax",
        path=path,
        wire_shape="minimax_tts",
        **params,
    )


def minimax_asr(
    *,
    api_key: str | None = None,
    model: str = "asr-1.0",
    base_url: str = "",
    path: str | None = "/speech_to_text",
    **params: Any,
) -> ModelBinding:
    """MiniMax speech-to-text — the endpoint path (``/speech_to_text``) is
    pinned explicitly on the binding (``path=None`` defers to the provider's
    brand map).

    Default params: ``language`` is a BCP-47 hint (``en``, ``zh``, ``yue``,
    …) sent as an HTTP header — omit it for mixed-language recognition;
    ``response_format`` selects ``json`` / ``verbose_json`` (transcript in
    ``.message.content``) or ``srt`` / ``vtt`` (timed text as plain text);
    ``timestamp_level`` (``sentence`` / ``word``) applies to the timed
    formats only.

    Media posts ride the brand's chat leaf (its only provider class); a
    ``base_url`` override maps ``…/anthropic`` to the sibling ``…/v1``
    media root — ``https://api.minimax.cn/anthropic`` reaches the CN
    platform (the brand default is the international ``api.minimaxi.com``).
    """
    return ModelBinding.asr(
        model=model,
        api_key=_api_key(api_key, "minimax"),
        base_url=base_url,
        protocol="anthropic",
        provider_name="minimax",
        path=path,
        **params,
    )


def seedance(
    *,
    api_key: str | None = None,
    model: str = "doubao-seedance-2-5-260628",
    base_url: str = "",
    path: str | None = "/contents/generations/tasks",
    **params: Any,
) -> ModelBinding:
    """Seedance (Volcano Engine Ark) video generation — the endpoint path
    (``/contents/generations/tasks``) is pinned explicitly on the binding
    (``path=None`` defers to the provider's brand map).

    Generation is asynchronous: the create call answers a task id and the
    provider polls until the video is ready.  Default params carry the Ark
    request fields (``duration`` 4–30 s, ``resolution`` 480p/720p/1080p,
    ``ratio``, ``watermark``, ``seed``, …) plus the poll knobs
    ``poll_interval`` (seconds between task reads, default 5) and
    ``poll_timeout`` (seconds to wait for the result, default 600;
    ``None`` waits without a deadline).  A ``base_url`` override retargets
    the endpoint (proxy or another Ark region).  The binding pins the
    ``seedance_video`` wire shape: at most two IMAGE references ride the
    task's ``content`` array.
    """
    return ModelBinding.video(
        model=model,
        api_key=_api_key(api_key, "seedance"),
        base_url=base_url,
        protocol="openai",
        provider_name="seedance",
        path=path,
        wire_shape="seedance_video",
        **params,
    )


def dashscope_image(
    *,
    api_key: str | None = None,
    model: str = "wanx2.1-t2i-turbo",
    base_url: str = "",
    workspace_id: str = "",
    region: str = "cn-beijing",
    path: str | None = "/services/aigc/text2image/image-synthesis",
    **params: Any,
) -> ModelBinding:
    """DashScope text-to-image — the endpoint path
    (``/services/aigc/text2image/image-synthesis``) is pinned explicitly on
    the binding (``path=None`` defers to the provider's brand map).

    Generation is asynchronous: the create call answers a task id and the
    provider polls until the image is ready.  Default params carry DashScope
    request fields (``size`` written either ``x`` or ``*`` separated, ``n``,
    ``negative_prompt``, ``prompt_extend``, ``seed``, …) plus the poll knobs
    ``poll_interval`` (seconds between task reads, default 3) and
    ``poll_timeout`` (seconds to wait for the result, default 600; ``None``
    waits without a deadline).  The binding pins the ``dashscope_image_t2i``
    wire shape, which accepts no reference media — ``media=[...]`` is
    rejected with :class:`~cliver_core.errors.MediaReferenceError`; use
    :func:`dashscope_background` (or :func:`qwen_image`) for reference
    images.

    ``workspace_id`` composes the workspace-dedicated Bailian native host
    (``https://{workspace_id}.{region}.maas.aliyuncs.com/api/v1``); without
    it the shared DashScope endpoint applies.  An explicit ``base_url``
    wins over both.
    """
    return ModelBinding.image(
        model=model,
        api_key=_api_key(api_key, "dashscope"),
        base_url=base_url or _bailian_host(workspace_id, region, "api/v1"),
        protocol="openai",
        provider_name="dashscope",
        path=path,
        wire_shape="dashscope_image_t2i",
        **params,
    )


def dashscope_background(
    *,
    api_key: str | None = None,
    model: str = "wanx-background-generation-v2",
    base_url: str = "",
    workspace_id: str = "",
    region: str = "cn-beijing",
    path: str | None = "/services/aigc/background-generation/generation",
    model_version: str = "v3",
    n: int | None = 1,
    **params: Any,
) -> ModelBinding:
    """DashScope product background generation — the endpoint path
    (``/services/aigc/background-generation/generation``) is pinned
    explicitly on the binding (``path=None`` defers to the provider's brand
    map, which serves text-to-image).

    The prompt becomes the scene instruction (``input.ref_prompt``); the
    first ``media`` image is the product photo (``input.base_image_url``),
    a second is a style reference (``input.ref_image_url``).  Local bytes
    (base64 / ``data:``) are uploaded to DashScope temporary storage and
    sent as ``oss://`` URLs automatically — public ``http(s)`` URLs pass
    through.  ``model_version="v3"`` and ``n=1`` are the documented
    defaults; more parameters (``ref_prompt_weight``, ``noise_level``, …)
    ride the request's ``parameters``.  Poll knobs as on
    :func:`dashscope_image`.  The binding pins the
    ``dashscope_image_background`` wire shape: up to two IMAGE references
    (``input.base_image_url`` + ``input.ref_image_url``).  ``workspace_id``
    composes the workspace-dedicated Bailian native host (``…/api/v1``); an
    explicit ``base_url`` wins.
    """
    return ModelBinding.image(
        model=model,
        api_key=_api_key(api_key, "dashscope"),
        base_url=base_url or _bailian_host(workspace_id, region, "api/v1"),
        protocol="openai",
        provider_name="dashscope",
        path=path,
        wire_shape="dashscope_image_background",
        n=n,
        model_version=model_version,
        **params,
    )


def dashscope_video(
    *,
    api_key: str | None = None,
    model: str = "wanx2.1-t2v-turbo",
    base_url: str = "",
    workspace_id: str = "",
    region: str = "cn-beijing",
    path: str | None = "/services/aigc/video-generation/video-synthesis",
    duration: int | None = 5,
    size: str | None = "1280*720",
    **params: Any,
) -> ModelBinding:
    """DashScope text/image-to-video — the endpoint path
    (``/services/aigc/video-generation/video-synthesis``) is pinned
    explicitly on the binding (``path=None`` defers to the provider's brand
    map).

    The prompt is the motion/scene instruction (``input.prompt``); the first
    ``media`` image is the start frame (``input.img_url``, local bytes are
    uploaded to ``oss://`` automatically).  Defaults: ``duration=5``
    seconds and ``size="1280*720"`` (``x`` is accepted too).  Poll knobs as
    on :func:`dashscope_image`.  The binding pins the ``dashscope_video``
    wire shape: one IMAGE reference (the start frame).  ``workspace_id`` composes the
    workspace-dedicated Bailian native host (``…/api/v1``); an explicit
    ``base_url`` wins.
    """
    return ModelBinding.video(
        model=model,
        api_key=_api_key(api_key, "dashscope"),
        base_url=base_url or _bailian_host(workspace_id, region, "api/v1"),
        protocol="openai",
        provider_name="dashscope",
        path=path,
        wire_shape="dashscope_video",
        duration=duration,
        size=size,
        **params,
    )


def dashscope_rerank(
    *,
    api_key: str | None = None,
    model: str = "gte-rerank-v2",
    base_url: str = "",
    workspace_id: str = "",
    region: str = "cn-beijing",
    path: str | None = "/services/rerank/text-rerank/text-rerank",
    **params: Any,
) -> ModelBinding:
    """DashScope native text rerank — the nested ``input``/``parameters`` wire.

    ``path=None`` defers to the provider's brand map.  ``gte-rerank-v2`` is
    the default model; ``top_k`` rides ``parameters.top_n``.  ``workspace_id``
    composes the workspace-dedicated Bailian host; an explicit ``base_url``
    wins over both.
    """
    return ModelBinding.rerank(
        model=model,
        api_key=_api_key(api_key, "dashscope"),
        base_url=base_url or _bailian_host(workspace_id, region, "api/v1"),
        protocol="openai",
        provider_name="dashscope",
        path=path,
        **params,
    )


def bailian_system_one(
    *,
    workspace_id: str = "",
    api_key: str | None = None,
    model: str = "decision-model-preview",
    region: str = "cn-beijing",
    base_url: str = "",
    path: str | None = "/v1/systemone",
    **params: Any,
) -> ModelBinding:
    """Aliyun Bailian decision model — the Jev-compatible System One wire.

    The workspace id is part of the hostname, so the endpoint is
    ``https://{workspace_id}.{region}.maas.aliyuncs.com/compatible-mode``
    and the provider appends ``/v1/systemone``.  Supported regions:
    ``cn-beijing`` and ``ap-southeast-1`` (Singapore).  The key comes from
    ``DASHSCOPE_API_KEY`` unless passed explicitly.

    ``workspace_id`` is required only when ``base_url`` is empty: an
    explicit base URL (a proxy, a private endpoint) already names the host.
    The composition is shared with the other Bailian presets
    (:func:`qwen`, :func:`qwen_image`, the ``dashscope_*`` media factories):
    workspace-scoped keys use the dedicated host, keys on the shared
    DashScope host need no workspace.

    The endpoint path is pinned explicitly on the binding (``path=None``
    defers to the provider's default).  ``**params`` become default call
    options (e.g. ``timeout=5``).
    """
    if not workspace_id.strip() and not base_url:
        raise ValueError("bailian_system_one requires workspace_id when base_url is empty")
    return ModelBinding.system_one(
        model=model,
        api_key=_api_key(api_key, "dashscope"),
        base_url=base_url or _bailian_host(workspace_id, region, "compatible-mode"),
        path=path,
        **params,
    )


def typesafe_system_one(
    *,
    api_key: str | None = None,
    model: str = "jev-latest",
    base_url: str = "",
    path: str | None = "/v1/systemone",
    **params: Any,
) -> ModelBinding:
    """TypeSafe Jev — the hosted System One decision model.

    The key comes from ``TYPESAFE_API_KEY`` unless passed explicitly.  The
    endpoint path is pinned explicitly on the binding (``path=None`` defers
    to the provider's default).  ``**params`` become default call options.
    """
    return ModelBinding.system_one(
        model=model,
        api_key=_api_key(api_key, "typesafe"),
        base_url=base_url or "https://api.typesafe.ai",
        path=path,
        **params,
    )
