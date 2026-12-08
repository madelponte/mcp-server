"""Tests for server.py wiring — tool registration and dynamic cap interpolation."""

import pytest
from fastmcp.exceptions import ToolError

from conftest import assert_result_matches_schema, run

EXPECTED_TOOLS = {
    "search_web",
    "fetch_page",
    "get_company_data",
    "query_wolfram_alpha",
    "find_nearby_places",
    "send_email",
}
TOOL_FLAG_ATTRS = {
    "search_web": "search_web_enabled",
    "fetch_page": "fetch_page_enabled",
    "get_company_data": "get_company_data_enabled",
    "query_wolfram_alpha": "query_wolfram_alpha_enabled",
    "find_nearby_places": "find_nearby_places_enabled",
    "send_email": "send_email_enabled",
}
READ_ONLY_TOOLS = EXPECTED_TOOLS - {"send_email"}


def _list_tools(server):
    return run(server.list_tools())


def test_all_expected_tools_registered(server):
    names = {t.name for t in _list_tools(server)}
    assert names == EXPECTED_TOOLS


@pytest.mark.parametrize(("tool_name", "flag_attr"), TOOL_FLAG_ATTRS.items())
def test_each_tool_can_be_disabled_independently(monkeypatch, tool_name, flag_attr):
    import server as server_mod

    # Keep this independent of the developer's local .env, where other tools
    # may also have been disabled for manual testing.
    for attr in TOOL_FLAG_ATTRS.values():
        monkeypatch.setattr(server_mod.tool_settings, attr, True)
    monkeypatch.setattr(server_mod.tool_settings, flag_attr, False)

    names = {t.name for t in _list_tools(server_mod.build_server())}
    assert names == EXPECTED_TOOLS - {tool_name}


def test_every_tool_has_a_description(server):
    for t in _list_tools(server):
        assert t.description and t.description.strip(), f"{t.name} has no description"


def test_every_tool_advertises_native_object_output(server):
    """Codemode should see payload fields, not ``{result: <JSON string>}``."""
    for tool in _list_tools(server):
        schema = tool.to_mcp_tool().output_schema
        assert schema is not None, tool.name
        assert schema.get("type") == "object", tool.name
        assert "x-fastmcp-wrap-result" not in schema, tool.name
        assert schema.get("properties"), tool.name


def test_tool_safety_annotations_match_effects(server):
    for tool in _list_tools(server):
        annotations = tool.to_mcp_tool().annotations
        assert annotations is not None
        assert annotations.open_world_hint is True
        assert annotations.destructive_hint is False
        if tool.name in READ_ONLY_TOOLS:
            assert annotations.read_only_hint is True
            assert annotations.idempotent_hint is True
        else:
            assert tool.name == "send_email"
            assert annotations.read_only_hint is False
            assert annotations.idempotent_hint is False


def test_tool_catalog_cache_hint_uses_server_settings(server):
    import server as server_mod

    hint = server._mcp_server.cache_hints["tools/list"]
    assert hint.ttl_ms == server_mod.server_settings.tool_catalog_cache_ttl_seconds * 1000
    assert hint.scope == server_mod.server_settings.tool_catalog_cache_scope


def test_zero_tool_catalog_cache_ttl_disables_hint(monkeypatch):
    import server as server_mod

    monkeypatch.setattr(server_mod.server_settings, "tool_catalog_cache_ttl_seconds", 0)
    built = server_mod.build_server()
    assert "tools/list" not in built._mcp_server.cache_hints


def test_fetch_page_description_explains_image_placeholders(server):
    desc = _tool_by_name(server, "fetch_page").description
    assert "[Image at this location: ...]" in desc
    assert "where the image appeared" in desc
    assert "not visual analysis" in desc
    assert "direct image" in desc


def test_fetch_page_description_explains_citation_anchors(server):
    desc = _tool_by_name(server, "fetch_page").description
    assert "{#anchor}" in desc
    assert "Source heading IDs" in desc
    assert "generated `cite-*` anchors" in desc
    assert "citation_url" in desc

    assert 'mode="structured"' in desc
    assert "enrich_results" not in desc
    assert "page_headings/page_toc" not in desc


def test_fetch_page_schema_exposes_query_window_controls(server):
    import tools.fetch_page as fp

    tool = _tool_by_name(server, "fetch_page").to_mcp_tool()
    props = tool.input_schema["properties"]
    assert str(fp.cfg.max_query_matches) in props["max_matches"]["description"]
    assert str(fp.cfg.max_query_context_lines) in props["context_lines"]["description"]
    assert "include_match_toc" in props


def test_search_web_documents_common_operators(server):
    tool = _tool_by_name(server, "search_web")
    examples = (
        "site:example.com",
        '"exact phrase"',
        "-exclude",
        "foo OR bar",
        "filetype:pdf",
        "intitle:word",
        "inbody:word",
        "lang:en",
        "loc:us",
    )
    for example in examples:
        assert example in tool.description

    query_desc = tool.to_mcp_tool().input_schema["properties"]["query"]["description"]
    for operator in (
        "site:",
        '"exact phrase"',
        "-exclude",
        " OR ",
        "filetype:",
        "intitle:",
        "inbody:",
        "lang:",
        "loc:",
    ):
        assert operator in query_desc
    assert "Brave LLM Context" in tool.description
    assert "provider" in tool.description
    assert "does not support result-page pagination or search categories" in tool.description
    assert "YYYY-MM-DD to YYYY-MM-DD" in tool.description
    time_range_desc = tool.to_mcp_tool().input_schema["properties"]["time_range"]["description"]
    assert "YYYY-MM-DD to YYYY-MM-DD" in time_range_desc


def test_search_web_schema_exposes_brave_caps(server):
    import tools.web_search as ws

    props = _tool_by_name(server, "search_web").to_mcp_tool().input_schema["properties"]
    assert str(ws.cfg.max_num_results) in props["num_results"]["description"]
    assert str(ws.cfg.max_context_tokens) in props["max_tokens"]["description"]
    assert "enrich_results" not in props
    description = _tool_by_name(server, "search_web").description
    assert 'mode="structured"' in description
    assert "page_headings" not in description
    assert "page_toc" not in description


def test_search_web_description_explains_evidence_limits(server):
    desc = _tool_by_name(server, "search_web").description
    for guidance in (
        "Answer directly from excerpts",
        "cite the result's URL",
        "not guaranteed hard constraints",
        "not exact matching",
        "not the date of events discussed",
        "not proof that something does not exist",
        "not independent corroboration",
        'context_threshold_mode="lenient"',
        "page_date",
        "date_source",
        "1-600 characters",
        "75 words",
    ):
        assert guidance in desc
    assert "published_date" not in desc


@pytest.mark.parametrize(
    ("configured_safesearch", "configured_threshold", "safe_default", "threshold_default"),
    [
        ("moderate", "lenient", "moderate", "lenient"),
        ("", "", "Brave endpoint default", "Brave calibrated default"),
    ],
)
def test_search_web_schema_and_calls_use_configured_defaults(
    monkeypatch, configured_safesearch, configured_threshold, safe_default, threshold_default
):
    import json
    import server as server_mod
    import tools.web_search as ws

    monkeypatch.setattr(server_mod.tool_settings, "search_web_enabled", True)
    monkeypatch.setattr(ws.cfg, "brave_api_key", "test-key")
    monkeypatch.setattr(ws.cfg, "brave_api_url", "https://api.example/context")
    monkeypatch.setattr(ws.cfg, "brave_country", "ca")
    monkeypatch.setattr(ws.cfg, "brave_search_lang", "FR")
    monkeypatch.setattr(ws.cfg, "brave_freshness", "pw")
    monkeypatch.setattr(ws.cfg, "brave_safesearch", configured_safesearch)
    monkeypatch.setattr(ws.cfg, "brave_context_threshold_mode", configured_threshold)
    tool = _tool_by_name(server_mod.build_server(), "search_web")
    # Inspect the actual serialized tools/list schema, not the source annotations.
    props = tool.to_mcp_tool().model_dump(by_alias=True)["inputSchema"]["properties"]
    for parameter, default in {
        "country": "CA",
        "search_lang": "fr",
        "time_range": "week",
        "safesearch": safe_default,
        "context_threshold_mode": threshold_default,
    }.items():
        assert f"Omit for configured default: {default}." in props[parameter]["description"]
    for parameter, choices in {
        "safesearch": ["off", "moderate", "strict"],
        "context_threshold_mode": ["strict", "balanced", "lenient", "disabled"],
    }.items():
        assert props[parameter]["anyOf"] == [
            {"enum": choices, "type": "string"}, {"type": "null"}
        ]
    assert "600 characters" in props["query"]["description"]
    assert "75 words" in props["query"]["description"]

    seen = {}

    async def fake_query(**kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(ws, "_brave_query", fake_query)
    result = run(tool.fn(query="test"))
    assert_result_matches_schema(tool, result)
    out = result.structured_content
    assert (seen["country"], seen["search_lang"], seen["freshness"]) == ("CA", "fr", "pw")
    assert seen["safesearch"] == configured_safesearch
    assert seen["context_threshold_mode"] == configured_threshold
    assert out["time_range"] == "week"
    assert out.get("safesearch", "") == configured_safesearch
    assert out.get("context_threshold_mode", "") == configured_threshold


def _tool_by_name(server, name):
    return next(t for t in _list_tools(server) if t.name == name)


def test_tool_prefix_does_not_rename_tools(monkeypatch):
    """MCP_TOOL_PREFIX must NOT rename the server's own tools — the client adds
    its own prefix, so renaming here would double it (mcp_mcp_fetch_page)."""
    import server as server_mod

    monkeypatch.setattr(server_mod.server_settings, "tool_prefix", "mcp_")
    built = server_mod.build_server()
    names = {t.name for t in run(built.list_tools())}
    assert names == EXPECTED_TOOLS


def test_tool_prefix_interpolated_into_cross_references(monkeypatch):
    """The configured prefix is spliced into the docstring cross-references so
    they match what the model sees once the client has prefixed the names."""
    import server as server_mod

    monkeypatch.setattr(server_mod.server_settings, "tool_prefix", "owui_")
    built = server_mod.build_server()
    assert "owui_fetch_page" in _tool_by_name(built, "search_web").description
    assert "owui_search_web" in _tool_by_name(built, "fetch_page").description


def test_blank_tool_prefix_yields_bare_cross_references(monkeypatch):
    import server as server_mod

    monkeypatch.setattr(server_mod.server_settings, "tool_prefix", "")
    built = server_mod.build_server()
    desc = _tool_by_name(built, "search_web").description
    assert "fetch_page" in desc
    assert "mcp_fetch_page" not in desc


def test_find_nearby_places_description_interpolates_caps(server):
    import tools.geocoding as geo

    tool = next(t for t in _list_tools(server) if t.name == "find_nearby_places")
    # The configured nearby-towns radius is rendered as a concrete number.
    assert str(geo.cfg.nearby_towns_radius_m) in tool.description
    assert "Every POI search also lists nearby towns" in tool.description
    props = (tool.to_mcp_tool().input_schema or {}).get("properties", {})
    assert "include_nearby_towns" not in props
    assert "nearby_towns_limit" in props


def test_get_company_data_schema_has_section_params(server):
    tool = next(t for t in _list_tools(server) if t.name == "get_company_data")
    mcp_tool = tool.to_mcp_tool()
    props = (mcp_tool.input_schema or {}).get("properties", {})
    for param in ("symbol", "sections", "statement", "period", "history_interval"):
        assert param in props


def test_stock_wolfram_email_descriptions_include_return_shape(server):
    stock = _tool_by_name(server, "get_company_data").description
    assert "Returns JSON" in stock
    assert "resolved_from?" in stock
    wolfram = _tool_by_name(server, "query_wolfram_alpha").description
    assert "Returns JSON" in wolfram
    assert "assumptions?" in wolfram
    email = _tool_by_name(server, "send_email").description
    assert "Returns JSON" in email
    assert "accepted_recipients" in email


def test_tool_run_returns_matching_text_and_structured_content(
    monkeypatch, server
):
    import tools.web_search as ws

    monkeypatch.setattr(ws.cfg, "brave_api_key", "test-key")

    async def fake_query(**kwargs):
        return [{"url": "https://example.com", "title": "Example", "snippets": []}]

    monkeypatch.setattr(ws, "_brave_query", fake_query)
    tool = run(server.get_tool("search_web"))
    result = run(tool.run({"query": "example"}))
    assert_result_matches_schema(tool, result)
    assert result.structured_content["results"][0]["url"] == "https://example.com"


def test_tool_run_invokes_the_function(server):
    """Exercise the full Tool.run() path once: an invalid argument trips the
    tool's own validation and raises ToolError (which the server layer would
    turn into an isError result for the client)."""
    tool = run(server.get_tool("query_wolfram_alpha"))
    with pytest.raises(ToolError):
        run(tool.run({"query": ""}))


def test_importing_server_has_no_module_level_mcp():
    """Importing server loads config/tool modules but must not construct and
    register a throwaway FastMCP instance before ``build_server`` is called."""
    import server as server_mod

    assert not hasattr(server_mod, "mcp")


def test_build_server_still_registers_every_tool():
    import server as server_mod

    names = {t.name for t in _list_tools(server_mod.build_server())}
    assert names == EXPECTED_TOOLS


# ---------------------------------------------------------------------------
# Lifespan cleanup (graceful shutdown of the tool modules' httpx client pools)
# ---------------------------------------------------------------------------


def _drive_lifespan(app, messages):
    """Drive one full lifespan exchange (startup + shutdown) against `app`."""

    async def scenario():
        queued = iter(messages)

        async def receive():
            return next(queued)

        sent = []

        async def send(message):
            sent.append(message)

        await app({"type": "lifespan"}, receive, send)
        return sent

    return run(scenario())


def test_lifespan_cleanup_runs_hooks_after_inner_app_shuts_down():
    from server import _LifespanCleanup

    order = []

    class Inner:
        async def __call__(self, scope, receive, send):
            startup = await receive()
            assert startup["type"] == "lifespan.startup"
            await send({"type": "lifespan.startup.complete"})
            shutdown = await receive()
            assert shutdown["type"] == "lifespan.shutdown"
            order.append("inner")
            await send({"type": "lifespan.shutdown.complete"})

    async def hook():
        order.append("hook")

    sent = _drive_lifespan(
        _LifespanCleanup(Inner(), hooks=(hook,)),
        [{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}],
    )
    assert order == ["inner", "hook"]
    assert [m["type"] for m in sent] == [
        "lifespan.startup.complete",
        "lifespan.shutdown.complete",
    ]


def test_lifespan_cleanup_passes_non_lifespan_scopes_through():
    from server import _LifespanCleanup

    seen = []

    async def inner(scope, receive, send):
        seen.append(scope["type"])
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"OK"})

    async def hook():
        raise AssertionError("hooks must not run for non-lifespan scopes")

    async def scenario():
        async def receive():
            return {"type": "http.request"}

        sent = []

        async def send(message):
            sent.append(message)

        await _LifespanCleanup(inner, hooks=(hook,))(  # noqa: B027
            {"type": "http", "headers": []}, receive, send
        )
        return sent

    sent = run(scenario())
    assert seen == ["http"]
    assert sent[0]["status"] == 200


def test_lifespan_cleanup_hook_failure_does_not_block_shutdown():
    """A broken cleanup hook is logged, not raised: the shutdown message still
    reaches the inner app so the server terminates cleanly."""
    from server import _LifespanCleanup

    delivered = []

    async def inner(scope, receive, send):
        startup = await receive()
        assert startup["type"] == "lifespan.startup"
        await send({"type": "lifespan.startup.complete"})
        shutdown = await receive()
        delivered.append(shutdown["type"])
        await send({"type": "lifespan.shutdown.complete"})

    async def bad_hook():
        raise RuntimeError("boom")

    _drive_lifespan(
        _LifespanCleanup(inner, hooks=(bad_hook,)),
        [{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}],
    )
    assert delivered == ["lifespan.shutdown"]


def test_http_auth_fails_closed_without_token(monkeypatch):
    import server as server_mod

    monkeypatch.setattr(server_mod.server_settings, "auth_tokens", [])
    monkeypatch.setattr(server_mod.server_settings, "auth_token", "")
    monkeypatch.setattr(server_mod.server_settings, "allow_unauthenticated", False)
    with pytest.raises(SystemExit, match="No bearer token is configured"):
        server_mod.configure_http_auth(object())


def test_http_auth_allows_explicit_unauthenticated(monkeypatch):
    import server as server_mod

    sentinel = object()
    monkeypatch.setattr(server_mod.server_settings, "auth_tokens", [])
    monkeypatch.setattr(server_mod.server_settings, "auth_token", "")
    monkeypatch.setattr(server_mod.server_settings, "allow_unauthenticated", True)
    assert server_mod.configure_http_auth(sentinel) is sentinel


def test_http_auth_wraps_app_when_token_set(monkeypatch):
    import server as server_mod
    from auth import BearerAuthMiddleware

    sentinel = object()
    monkeypatch.setattr(server_mod.server_settings, "auth_token", "s3cret")
    wrapped = server_mod.configure_http_auth(sentinel)
    assert isinstance(wrapped, BearerAuthMiddleware)
    assert wrapped.app is sentinel


def test_http_auth_installs_every_named_client(monkeypatch):
    """Each configured token must reach the middleware with its name intact."""
    import server as server_mod
    from config import AuthToken

    monkeypatch.setattr(server_mod.server_settings, "auth_token", "")
    monkeypatch.setattr(
        server_mod.server_settings,
        "auth_tokens",
        [AuthToken(name="open-webui", token="one"), AuthToken(name="agent", token="two")],
    )
    assert server_mod.configure_http_auth(object()).client_names == (
        "open-webui",
        "agent",
    )


@pytest.mark.parametrize(
    ("module_name", "pool_attr"),
    [
        ("web_fetch", "_fetch_clients"),
        ("web_search", "_brave_clients"),
        ("geocoding", "_http_clients"),
        ("wolfram_alpha", "_http_clients"),
        ("reddit", "_http_clients"),
        ("page_quality", "_http_clients"),
    ],
)
def test_close_clients_closes_every_client_and_clears_pool(module_name, pool_attr):
    """Each client-owning module exposes the close_clients() hook that
    server.run_http runs on lifespan shutdown."""
    import importlib

    mod = importlib.import_module(f"tools.{module_name}")
    pool = getattr(mod, pool_attr)

    class FakeClient:
        def __init__(self):
            self.closed = False

        async def aclose(self):
            self.closed = True

    fake = FakeClient()
    pool["test"] = fake
    run(mod.close_clients())
    assert fake.closed
    assert pool == {}


def test_build_server_quiets_httpx_request_logging():
    import logging
    import server

    server.build_server()
    assert logging.getLogger("httpx").level >= logging.WARNING


def test_lifespan_cleanup_runs_hooks_even_if_inner_raises_during_shutdown():
    """#45: Hooks still execute in finally if inner app fails after lifespan.shutdown."""
    from server import _LifespanCleanup

    ran = []

    async def crashing_inner(scope, receive, send):
        await receive()
        await send({"type": "lifespan.startup.complete"})
        await receive()
        raise RuntimeError("inner shutdown failed")

    async def hook():
        ran.append(True)

    with pytest.raises(RuntimeError, match="inner shutdown failed"):
        _drive_lifespan(
            _LifespanCleanup(crashing_inner, hooks=(hook,)),
            [{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}],
        )
    assert ran == [True]


def test_show_tool_json_without_tool_name_outputs_valid_json_list(capsys):
    """#42: scripts/show_tool.py --json with no tool name prints a JSON array of all tools."""
    import importlib.util
    import json
    from pathlib import Path

    script = Path(__file__).resolve().parent.parent / "scripts" / "show_tool.py"
    spec = importlib.util.spec_from_file_location("show_tool_script", script)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rc = run(mod._run(None, as_json=True))
    assert rc == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert isinstance(data, list) and len(data) >= 1
    assert all("name" in item and "inputSchema" in item for item in data)
