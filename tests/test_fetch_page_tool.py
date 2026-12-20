"""Integration tests for the fetch_page tool's _fetch_one logic.

The acquisition layer (`_acquire_page`), the YouTube transcript helper, and
Tika extraction are monkeypatched so the routing/formatting logic is exercised
offline. FlareSolverr and Firecrawl fallbacks are disabled unless a test needs them.
"""

import asyncio
import json
from base64 import b64encode

import httpx
import pytest
from fastmcp.exceptions import ToolError

import tools.fetch_page as fp
import tools.reddit as rd
import tools.page_acquire as pa
from conftest import run


@pytest.fixture(autouse=True)
def disable_fallbacks_and_truncation(monkeypatch):
    monkeypatch.setattr(fp.cfg, "flaresolverr_url", "")
    monkeypatch.setattr(fp.cfg, "firecrawl_api_key", "")
    monkeypatch.setattr(fp.cfg, "markdown", True)
    monkeypatch.setattr(fp.cfg, "max_page_chars", 100000)
    monkeypatch.setattr(fp.cfg, "reddit_client_id", "")
    monkeypatch.setattr(fp.cfg, "reddit_client_secret", "")
    monkeypatch.setattr(fp.cfg, "reddit_user_agent", "")
    monkeypatch.setattr(fp.cfg, "reddit_request_delay_seconds", 0)
    monkeypatch.setattr(rd, "_reddit_access_token", None)
    monkeypatch.setattr(rd, "_reddit_access_token_expires_at", 0.0)
    monkeypatch.setattr(rd, "_reddit_access_token_credentials", None)
    # Brave and the Arctic Shift archive are opt-in per test (the archive would
    # otherwise reach the real network); the archive cache and freshness
    # observations start clean so no test inherits another's state.
    monkeypatch.setattr(fp.cfg, "brave_api_key", "")
    monkeypatch.setattr(fp.cfg, "reddit_search_fallback", True)
    monkeypatch.setattr(fp.cfg, "reddit_archive_api_url", "")
    monkeypatch.setattr(rd, "_archive_freshness", {})
    monkeypatch.setattr(rd, "_archive_freshness_locks", {})
    monkeypatch.setattr(fp.cfg, "reddit_archive_freshness_check_seconds", 900)
    monkeypatch.setattr(fp.cfg, "reddit_archive_lag_warning_seconds", 21600)
    monkeypatch.setattr(fp.cfg, "reddit_archive_freshness_timeout_seconds", 5)
    monkeypatch.setattr(rd, "_reddit_archive_cache", rd.TTLCache(0, 8))
    monkeypatch.setattr(rd, "_reddit_oauth_cache", rd.TTLCache(0, 8))
    monkeypatch.setattr(rd, "_ARCHIVE_TIMEOUT_RETRY_SECONDS", 0)


@pytest.fixture(autouse=True)
def inline_fetch_page_thread_offloads(monkeypatch):
    """Run fetch_page CPU offload targets inline for deterministic unit tests.

    These tests patch the network layer and assert routing/formatting behavior;
    they do not need real worker threads. The local Python 3.13 test environment
    can hang during thread cleanup, so keep this file focused on fetch_page logic.
    """
    async def run_sync(func, *args, **kwargs):
        kwargs.pop("abandon_on_cancel", None)
        kwargs.pop("cancellable", None)
        kwargs.pop("limiter", None)
        return func(*args, **kwargs)

    async def to_thread(func, /, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(fp.anyio.to_thread, "run_sync", run_sync)
    monkeypatch.setattr(asyncio, "to_thread", to_thread)


def _fetched(text=None, *, status=200, content_type="text/html",
             body=None, via="direct", blocked=False, url=None):
    return {
        "url": url,
        "status": status,
        "content_type": content_type,
        "text": text,
        "bytes": body,
        "via": via,
        "blocked_detected": blocked,
    }


def _patch_fetch(monkeypatch, result):
    async def fake_fetch(url):
        out = result if not callable(result) else result(url)
        if isinstance(out, dict) and out.get("url") is None:
            return {**out, "url": url}
        return out

    monkeypatch.setattr(fp, "_acquire_page", fake_fetch)


# --------------------------- input validation ---------------------------

def test_invalid_url_raises(tool_fns):
    with pytest.raises(ToolError):
        run(tool_fns["fetch_page"](url="ftp://example.com/x"))


def test_missing_url_raises(tool_fns):
    with pytest.raises(ToolError):
        run(tool_fns["fetch_page"](url="   "))


def test_invalid_mode_raises(monkeypatch, tool_fns):
    _patch_fetch(monkeypatch, _fetched(text="<p>x</p>"))
    with pytest.raises(ToolError):
        run(tool_fns["fetch_page"](url="https://example.com", mode="weird"))


# --------------------------- text / markdown ---------------------------

def test_text_mode_markdown(monkeypatch, tool_fns):
    html = "<html><head><title>My Title</title></head><body><article><h1>Heading</h1><p>Body text here.</p></article></body></html>"
    _patch_fetch(monkeypatch, _fetched(text=html))
    out = json.loads(run(tool_fns["fetch_page"](url="https://example.com")))
    assert out["format"] == "markdown"
    assert out["title"] == "My Title"
    assert "# Heading {#cite-heading}" in out["content"]
    assert "Body text here." in out["content"]


def test_text_mode_offset_echoes_continuation_anchor(monkeypatch, tool_fns):
    html = (
        "<html><body><article><h1>First</h1><p>" + "alpha " * 40 + "</p>"
        "<h2>Second</h2><p>" + "beta " * 40 + "</p></article></body></html>"
    )
    _patch_fetch(monkeypatch, _fetched(text=html))
    full = json.loads(run(tool_fns["fetch_page"](url="https://example.com")))["content"]
    offset = full.index("{#cite-second}") + len("{#cite-second}") + 5

    monkeypatch.setattr(fp.cfg, "max_page_chars", 20)
    out = json.loads(
        run(tool_fns["fetch_page"](url="https://example.com", offset=offset))
    )
    # The continuation names the nearest heading anchor before the offset, so a
    # model paging mid-page still knows which section it is reading.
    assert out["offset"] == offset
    assert out["continuation_anchor"] == "cite-second"
    assert out["truncated"] is True
    assert out["next_offset"] == offset + 20


def test_text_mode_marks_prominent_image_in_place(monkeypatch, tool_fns):
    html = (
        '<article><p>Before image.</p><img src="/chart.png" '
        'alt="Revenue rose each quarter"><p>After image.</p></article>'
    )
    _patch_fetch(monkeypatch, _fetched(text=html))
    out = json.loads(run(tool_fns["fetch_page"](url="https://example.com/report")))
    marker = "[Image at this location: Revenue rose each quarter]"
    assert marker in out["content"]
    assert out["content"].index("Before image.") < out["content"].index(marker)
    assert out["content"].index(marker) < out["content"].index("After image.")


def test_firecrawl_metadata_title_overrides_body_widget_title(monkeypatch, tool_fns):
    fetched = _fetched(
        text=(
            "<html><body><div><title>reCAPTCHA</title></div>"
            "<main><h1>ASUS Zenbook A14</h1><p>Recovered product details.</p></main>"
            "</body></html>"
        ),
        via="firecrawl",
    )
    fetched["title"] = "ASUS Zenbook A14 - Best Buy"
    _patch_fetch(monkeypatch, fetched)

    out = json.loads(run(tool_fns["fetch_page"](url="https://example.com/product")))

    assert out["via"] == "firecrawl"
    assert out["title"] == "ASUS Zenbook A14 - Best Buy"
    assert out["content"].startswith("ASUS Zenbook A14 - Best Buy")
    assert "Recovered product details." in out["content"]


# --------------------------- structured mode ---------------------------

def test_structured_mode(monkeypatch, tool_fns):
    html = '<html><head><title>T</title><meta name="description" content="D"></head><body><h1>H1</h1></body></html>'
    _patch_fetch(monkeypatch, _fetched(text=html))
    out = json.loads(run(tool_fns["fetch_page"](url="https://example.com", mode="structured")))
    assert out["format"] == "structured"
    assert out["content"]["title"] == "T"
    assert out["content"]["description"] == "D"


def test_structured_mode_includes_image_description_and_placeholder_note(monkeypatch, tool_fns):
    html = '<main><img src="hero.jpg" alt="Snow-covered mountain"></main>'
    _patch_fetch(monkeypatch, _fetched(text=html))
    out = json.loads(
        run(tool_fns["fetch_page"](url="https://example.com", mode="structured"))
    )
    image = out["content"]["images"][0]
    assert image["replaces_image"] is True
    assert image["description"] == "Snow-covered mountain"
    assert "not visual analysis" in out["content"]["image_note"]


def test_structured_mode_prefers_firecrawl_metadata_title(monkeypatch, tool_fns):
    fetched = _fetched(
        text=(
            "<html><body><div><title>reCAPTCHA</title></div>"
            "<main><h1>ASUS Zenbook A14</h1></main></body></html>"
        ),
        via="firecrawl",
    )
    fetched["title"] = "ASUS Zenbook A14 - Best Buy"
    _patch_fetch(monkeypatch, fetched)

    out = json.loads(
        run(tool_fns["fetch_page"](url="https://example.com/product", mode="structured"))
    )

    assert out["content"]["title"] == "ASUS Zenbook A14 - Best Buy"


def test_structured_mode_with_section_scopes_headings(monkeypatch, tool_fns):
    html = (
        "<body><h1>Top</h1>"
        "<h2>Alpha</h2><p>a</p>"
        "<h2>Beta</h2><p>b</p><h3>Beta-1</h3><p>b1</p>"
        "<h2>Gamma</h2><p>g</p></body>"
    )
    _patch_fetch(monkeypatch, _fetched(text=html))
    out = json.loads(
        run(tool_fns["fetch_page"](url="https://example.com", mode="structured", section="Beta"))
    )
    assert out["format"] == "structured"
    # Only the Beta subtree, not the whole page's headings.
    assert out["content"]["section"] == "Beta"
    assert [h["text"] for h in out["content"]["headings"]] == ["Beta", "Beta-1"]
    assert "Alpha" not in (out["content"].get("toc") or [])


def test_structured_mode_section_not_found_raises(monkeypatch, tool_fns):
    html = "<body><h2>Alpha</h2><p>a</p></body>"
    _patch_fetch(monkeypatch, _fetched(text=html))
    with pytest.raises(ToolError) as exc:
        run(tool_fns["fetch_page"](url="https://example.com", mode="structured", section="Nope"))
    assert "Available headings" in str(exc.value)


# --------------------------- section extraction ---------------------------

SECTION_HTML = (
    "<body><h2>Intro</h2><p>intro text</p>"
    "<h2>Details</h2><p>the detail paragraph</p>"
    "<h2>End</h2><p>ending</p></body>"
)


def test_section_extraction(monkeypatch, tool_fns):
    _patch_fetch(monkeypatch, _fetched(text=SECTION_HTML))
    out = json.loads(run(tool_fns["fetch_page"](url="https://example.com", section="Details")))
    assert out["format"] == "section"
    assert out["matched_heading"] == "Details"
    assert out["anchor"] == "cite-details"
    assert out["content"].startswith("# Details {#cite-details}")
    assert "the detail paragraph" in out["content"]
    assert "ending" not in out["content"]


def test_section_exposes_source_native_citation_url(monkeypatch, tool_fns):
    html = '<h2 id="methods">Methods</h2><p>Method details.</p><h2>End</h2>'
    _patch_fetch(monkeypatch, _fetched(text=html))
    out = json.loads(
        run(
            tool_fns["fetch_page"](
                url="https://example.com/paper", section="Methods"
            )
        )
    )
    assert out["anchor"] == "methods"
    assert out["source_fragment"] == "methods"
    assert out["citation_url"] == "https://example.com/paper#methods"
    assert out["content"].startswith("# Methods {#methods}")


def test_section_not_found_raises_with_available(monkeypatch, tool_fns):
    _patch_fetch(monkeypatch, _fetched(text=SECTION_HTML))
    with pytest.raises(ToolError) as exc:
        run(tool_fns["fetch_page"](url="https://example.com", section="Nonexistent"))
    assert "Available headings" in str(exc.value)


# --------------------------- query filtering ---------------------------

def test_query_filters_matching_passages(monkeypatch, tool_fns):
    html = "<body><article><p>The cat sat.</p><p>The dog ran fast.</p><p>Birds fly.</p></article></body>"
    _patch_fetch(monkeypatch, _fetched(text=html))
    out = json.loads(run(tool_fns["fetch_page"](url="https://example.com", query="dog")))
    assert out["query"] == "dog"
    assert out["match_count"] >= 1
    assert "dog ran fast" in out["content"]
    assert out["line_numbering"] == "1-based nonblank lines in searched content"
    assert out["match_metadata"][0]["match_lines"] == [2]
    assert out["match_metadata"][0]["match_quality"] == "literal_substring"
    assert "note" not in out


def test_query_result_keeps_nearest_heading_anchor(monkeypatch, tool_fns):
    html = (
        '<article><h2 id="results">Results</h2>'
        '<p>Context one.</p><p>Context two.</p><p>The target value is 42.</p>'
        '</article>'
    )
    _patch_fetch(monkeypatch, _fetched(text=html))
    out = json.loads(
        run(
            tool_fns["fetch_page"](
                url="https://example.com/paper",
                query="target",
                context_lines=0,
                include_match_toc=True,
            )
        )
    )
    assert "## Results {#results}" in out["content"]
    assert "The target value is 42" in out["content"]
    assert out["context_lines"] == 0
    assert out["match_metadata"][0]["heading"] == {
        "level": 2,
        "text": "Results",
        "anchor": "results",
        "source_fragment": "results",
        "citation_url": "https://example.com/paper#results",
        "line": 1,
    }
    assert out["matching_toc"] == [{
        "label": "Results",
        "anchor": "results",
        "citation_url": "https://example.com/paper#results",
        "match_count": 1,
        "windows": [1],
    }]


def test_query_controls_max_match_windows(monkeypatch, tool_fns):
    monkeypatch.setattr(fp.cfg, "max_query_matches", 3)
    monkeypatch.setattr(fp.cfg, "max_query_context_lines", 4)
    html = "<article>" + "".join(
        f"<p>{text}</p>"
        for text in (
            "target one", "a", "b", "target two", "c", "d", "target three"
        )
    ) + "</article>"
    _patch_fetch(monkeypatch, _fetched(text=html))
    out = json.loads(
        run(
            tool_fns["fetch_page"](
                url="https://example.com",
                query="target",
                max_matches=1,
                context_lines=0,
            )
        )
    )
    assert out["sections"] == 1
    assert len(out["match_metadata"]) == 1
    assert out["match_count"] == 3
    assert "showing the first 1" in out["note"]


def test_query_no_match_returns_empty_result(monkeypatch, tool_fns):
    html = "<body><article><p>Only this paragraph.</p></article></body>"
    _patch_fetch(monkeypatch, _fetched(text=html))
    out = json.loads(
        run(tool_fns["fetch_page"](url="https://example.com", query="zebra"))
    )
    assert out["query"] == "zebra"
    assert out["match_count"] == 0
    assert out["sections"] == 0
    assert out["match_metadata"] == []
    assert "Only this paragraph" not in out.get("content", "")
    assert "empty result" in out["note"]
    assert "not a fetch failure" in out["note"]
    assert "matching query 'zebra'" in out["note"]


def test_query_timeout_surfaces_as_tool_error(monkeypatch, tool_fns):
    monkeypatch.setattr(fp, "_QUERY_MATCH_BUDGET_SECONDS", 0.01)
    html = f"<body><article><p>{'a' * 10_000}!</p></article></body>"
    _patch_fetch(monkeypatch, _fetched(text=html))
    with pytest.raises(ToolError) as exc:
        run(
            tool_fns["fetch_page"](
                url="https://example.com", query=r"(a|aa)+$"
            )
        )
    assert "took too long" in str(exc.value)


# --------------------------- document (Tika) ---------------------------

def test_document_routed_to_tika(monkeypatch, tool_fns):
    _patch_fetch(monkeypatch, _fetched(content_type="application/pdf", body=b"%PDF-1.4..."))
    monkeypatch.setattr(fp.cfg, "tika_ocr_strategy", "no_ocr")
    monkeypatch.setattr(fp.cfg, "tika_ocr_retry", True)

    def extract(data, url, **kw):
        assert kw["ocr_strategy"] == "no_ocr"
        assert kw["ocr_retry"] is True
        return "# Extracted PDF\n\n- Text"

    monkeypatch.setattr(fp, "_tika_extract", extract)
    out = json.loads(run(tool_fns["fetch_page"](url="https://example.com/report.pdf")))
    assert out["format"] == "document_text"
    assert out["content_format"] == "markdown"
    assert out["content"] == "# Extracted PDF\n\n- Text"


def test_document_query_matching_toc_uses_line_ranges(monkeypatch, tool_fns):
    _patch_fetch(
        monkeypatch,
        _fetched(content_type="application/pdf", body=b"%PDF-1.4..."),
    )
    monkeypatch.setattr(
        fp, "_tika_extract", lambda data, url, **kw: "intro\nnotes\ntarget result\nend"
    )
    out = json.loads(
        run(
            tool_fns["fetch_page"](
                url="https://example.com/report.pdf",
                query="target",
                context_lines=0,
                include_match_toc=True,
            )
        )
    )
    assert out["match_metadata"][0]["match_lines"] == [3]
    assert out["matching_toc"] == [{
        "label": "Lines 3-3",
        "match_count": 1,
        "windows": [1],
    }]


def test_firecrawl_recovered_document_text_skips_tika(monkeypatch, tool_fns):
    fetched = _fetched(text="Recovered protected PDF content.", via="firecrawl")
    fetched["resource_kind"] = "document_text"
    fetched["content_type"] = "text/markdown"
    _patch_fetch(monkeypatch, fetched)
    monkeypatch.setattr(
        fp, "_tika_extract", lambda *a, **k: pytest.fail("Tika should not run")
    )
    out = json.loads(run(tool_fns["fetch_page"](url="https://example.com/report.pdf")))
    assert out["format"] == "document_text"
    assert out["via"] == "firecrawl"
    assert out["content"] == "Recovered protected PDF content."


def test_document_no_content_raises(monkeypatch, tool_fns):
    _patch_fetch(monkeypatch, _fetched(content_type="application/pdf", body=None, text=None))
    with pytest.raises(ToolError):
        run(tool_fns["fetch_page"](url="https://example.com/report.pdf"))


def test_document_extraction_failure_raises(monkeypatch, tool_fns):
    _patch_fetch(monkeypatch, _fetched(content_type="application/pdf", body=b"%PDF-1.4..."))

    def fail_extract(*args, **kwargs):
        raise RuntimeError("Tika unavailable")

    monkeypatch.setattr(fp, "_tika_extract", fail_extract)
    with pytest.raises(ToolError) as exc:
        run(tool_fns["fetch_page"](url="https://example.com/report.pdf"))
    assert "document extraction failed" in str(exc.value).lower()


def test_error_html_at_document_url_is_not_extracted(monkeypatch, tool_fns):
    """A `.pdf` URL that returns an HTTP error with an HTML body (e.g. a bot wall
    that slipped past block detection) must raise, not be Tika-extracted into
    bogus document_text."""
    _patch_fetch(
        monkeypatch,
        _fetched(
            status=403,
            content_type="text/html",
            text="Enable JavaScript and cookies to continue",
            body=b"Enable JavaScript and cookies to continue",
        ),
    )
    # Tika should never be reached; make it loud if it is.
    monkeypatch.setattr(
        fp, "_tika_extract", lambda *a, **k: pytest.fail("Tika ran on an error page")
    )
    with pytest.raises(ToolError):
        run(tool_fns["fetch_page"](url="https://example.com/report.pdf"))


def test_mislabeled_pdf_sniffed_to_tika(monkeypatch, tool_fns):
    """A PDF served as octet-stream from an extensionless URL is routed by magic bytes."""
    _patch_fetch(
        monkeypatch,
        _fetched(content_type="application/octet-stream", body=b"%PDF-1.5\n%binary", text=None),
    )
    monkeypatch.setattr(fp, "_tika_extract", lambda data, url, **kw: "Sniffed PDF text.")
    out = json.loads(run(tool_fns["fetch_page"](url="https://example.com/download?id=42")))
    assert out["format"] == "document_text"
    assert out["content"] == "Sniffed PDF text."


# --------------------------- direct-resource HTTP errors ---------------------------

def test_direct_resource_http_error_raises(monkeypatch, tool_fns):
    _patch_fetch(
        monkeypatch,
        _fetched(text='{"error":"not found"}', content_type="application/json", status=404),
    )
    with pytest.raises(ToolError) as exc:
        run(tool_fns["fetch_page"](url="https://example.com/api"))
    assert "HTTP 404" in str(exc.value)


# --------------------------- Reddit / JSON ---------------------------

def test_reddit_oauth_json_compacted(monkeypatch, tool_fns, patch_httpx):
    reddit_json = json.dumps([
        {"data": {"children": [{"data": {"title": "Post Title", "author": "u", "selftext": "hi"}}]}},
        {"data": {"children": [{"kind": "t1", "data": {"author": "c", "score": 3, "body": "a comment"}}]}},
    ])
    monkeypatch.setattr(fp.cfg, "reddit_client_id", "client-id")
    monkeypatch.setattr(fp.cfg, "reddit_client_secret", "client-secret")
    monkeypatch.setattr(fp.cfg, "reddit_user_agent", "linux:mcp-server:1.0 (by /u/tester)")
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path == "/api/v1/access_token":
            return rd.httpx.Response(
                200,
                json={"access_token": "token", "expires_in": 3600},
                request=request,
            )
        return rd.httpx.Response(
            200,
            text=reddit_json,
            headers={"content-type": "application/json"},
            request=request,
        )

    patch_httpx(handler)
    out = json.loads(run(tool_fns["fetch_page"](url="https://www.reddit.com/r/x/comments/abc/title")))
    assert out["format"] == "json"
    assert out["via"] == "reddit_oauth"
    assert out["reddit_source"] == "oauth"
    assert out["reddit_coverage"] == "thread"
    content = json.loads(out["content"])
    assert content["post"]["title"] == "Post Title"
    assert content["comments"][0]["body"] == "a comment"
    assert requests[0].headers["authorization"].startswith("Basic ")
    assert requests[1].headers["authorization"] == "Bearer token"
    assert requests[1].url.host == "oauth.reddit.com"
    assert requests[1].url.params["raw_json"] == "1"


def test_reddit_never_requests_rss(monkeypatch, tool_fns):
    calls = []
    monkeypatch.setattr(fp.server_settings, "debug", False)

    async def acquire(url):
        calls.append(url)
        return _oembed_fetched()

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    for url in (
        "https://www.reddit.com/r/python/comments/abc/title",
        "https://www.reddit.com/r/python/comments/abc/title/.rss",
    ):
        out = json.loads(run(tool_fns["fetch_page"](url=url)))
        assert out["reddit_coverage"] == "metadata_only"
    with pytest.raises(ToolError):
        run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/"))
    assert calls and all("/oembed?" in url for url in calls)
    assert not any(".rss" in url.split("?")[0] for url in calls)
    assert not hasattr(rd, "_reddit_rss_url")
    assert not hasattr(rd, "_compact_reddit_rss")


def test_reddit_debug_note_traces_and_redacts_fallbacks(monkeypatch, tool_fns):
    secret = "super-secret-reddit-value"
    monkeypatch.setattr(fp.server_settings, "debug", True)
    monkeypatch.setattr(fp.cfg, "reddit_client_id", "client-id")
    monkeypatch.setattr(fp.cfg, "reddit_client_secret", secret)
    monkeypatch.setattr(
        fp.cfg, "reddit_user_agent", "linux:mcp-server:1.0 (by /u/tester)"
    )
    async def oauth_failure(url):
        raise RuntimeError(f"credential {secret} was rejected")

    async def acquire(url):
        return _oembed_fetched()

    monkeypatch.setattr(rd, "_fetch_reddit_oauth", oauth_failure)
    monkeypatch.setattr(rd, "_acquire_page", acquire)
    out = json.loads(
        run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/comments/abc/title"))
    )
    assert "Reddit fallback trace:" in out["note"]
    assert "OAuth JSON failed (credential REDACTED was rejected)" in out["note"]
    assert "oEmbed metadata succeeded" in out["note"]
    assert "RSS" not in out["note"]
    assert secret not in out["note"]


def _oembed_fetched(title="Oembed title", author="poster"):
    return _fetched(
        text=json.dumps({"title": title, "author_name": author, "provider_name": "reddit"}),
        content_type="application/json",
    )


def _enable_brave(monkeypatch, results):
    """Configure Brave and replace the LLM Context call with canned results."""
    monkeypatch.setattr(fp.cfg, "brave_api_key", "brave-key")
    monkeypatch.setattr(fp.cfg, "brave_api_url", "https://brave.test/llm/context")
    queries = []

    async def brave_query(**kwargs):
        queries.append(kwargs)
        return results

    monkeypatch.setattr(rd, "_brave_query", brave_query)
    return queries


def test_reddit_failures_use_oembed_last(monkeypatch, tool_fns):
    calls = []

    async def acquire(url):
        calls.append(url)
        if "/oembed?" not in url:
            raise RuntimeError("blocked")
        return _fetched(
            text=json.dumps({"title": "Fallback title", "provider_name": "reddit"}),
            content_type="application/json",
        )

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    out = json.loads(
        run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/comments/abc/title"))
    )
    assert len(calls) == 1
    assert "/oembed?" in calls[0]
    assert json.loads(out["content"])["title"] == "Fallback title"
    assert out["reddit_source"] == "oembed"
    assert out["reddit_coverage"] == "metadata_only"
    assert "without the post body or comments" in out["note"]


def test_reddit_brave_excerpts_after_oembed(monkeypatch, tool_fns):
    calls = []

    async def acquire(url):
        calls.append(url)
        return _oembed_fetched(title="Exact post title")

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    queries = _enable_brave(monkeypatch, [
        {
            "url": "https://www.reddit.com/r/python/comments/zzz/other/",
            "title": "Unrelated thread",
            "snippets": ["unrelated text"],
        },
        {
            "url": "https://www.reddit.com/r/python/comments/abc/title/",
            "title": "r/python on Reddit: Exact post title",
            "snippets": ["post body excerpt", "## commenter\ncomment excerpt"],
            "page_date": "2026-09-30T17:37:11Z",
        },
        {
            "url": "https://www.reddit.com/r/python/comments/ABC/title/def456/",
            "title": "comment permalink",
            "snippets": ["post body excerpt", "deep comment excerpt"],
        },
    ])
    out = json.loads(
        run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/comments/abc/title"))
    )
    assert len(calls) == 1 and "/oembed?" in calls[0]
    assert queries[0]["query"] == "site:reddit.com r/python Exact post title"
    assert queries[0]["freshness"] == ""
    assert out["url"] == "https://www.reddit.com/r/python/comments/abc/title/"
    assert out["via"] == "brave_llm_context"
    assert out["reddit_source"] == "brave"
    assert out["reddit_coverage"] == "excerpts"
    content = json.loads(out["content"])
    assert content["post"] == {
        "title": "Exact post title",
        "author": "poster",
        "subreddit": "python",
        "permalink": "https://www.reddit.com/r/python/comments/abc/title",
    }
    # Only same-submission results, deduplicated, in result order.
    assert content["excerpts"] == [
        "post body excerpt",
        "## commenter\ncomment excerpt",
        "deep comment excerpt",
    ]
    assert content["complete"] is False
    assert content["page_date"] == "2026-09-30T17:37:11Z"
    assert "search-index excerpts" in out["note"]


def test_reddit_brave_uses_slug_when_oembed_fails(monkeypatch, tool_fns):
    async def acquire(url):
        raise RuntimeError("blocked")

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    queries = _enable_brave(monkeypatch, [{
        "url": "https://www.reddit.com/r/python/comments/abc/my_post_title/",
        "title": "My post title",
        "snippets": ["excerpt"],
    }])
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/my_post_title/"
    )))
    assert queries[0]["query"] == "site:reddit.com r/python my post title"
    content = json.loads(out["content"])
    assert content["post"]["title"] == "My post title"
    assert "author" not in content["post"]


def test_reddit_brave_without_matching_post_returns_oembed(monkeypatch, tool_fns):
    monkeypatch.setattr(fp.server_settings, "debug", True)

    async def acquire(url):
        if "/oembed?" in url:
            return _oembed_fetched()
        raise RuntimeError("blocked")

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    _enable_brave(monkeypatch, [{
        "url": "https://www.reddit.com/r/python/comments/zzz/similar_title/",
        "title": "Similar",
        "snippets": ["wrong thread"],
    }])
    out = json.loads(
        run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/comments/abc/title"))
    )
    assert json.loads(out["content"])["title"] == "Oembed title"
    assert "without the post body or comments" in out["note"]
    assert "Brave excerpts failed (search index returned no excerpts for post abc)" in out["note"]
    assert "brave-key" not in out["note"]


def test_reddit_search_fallback_can_be_disabled(monkeypatch, tool_fns):
    monkeypatch.setattr(fp.server_settings, "debug", True)

    async def acquire(url):
        if "/oembed?" in url:
            return _oembed_fetched()
        raise RuntimeError("blocked")

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    queries = _enable_brave(monkeypatch, [])
    monkeypatch.setattr(fp.cfg, "reddit_search_fallback", False)
    out = json.loads(
        run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/comments/abc/title"))
    )
    assert queries == []
    assert json.loads(out["content"])["title"] == "Oembed title"
    assert "reddit_search_fallback disabled" in out["note"]


def test_reddit_listing_without_sources_points_to_search(monkeypatch, tool_fns):
    calls = []

    async def acquire(url):
        calls.append(url)
        raise AssertionError("listing fallbacks should not fetch anything")

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    with pytest.raises(ToolError) as exc:
        run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/"))
    assert calls == []
    assert "site:reddit.com/r/<subreddit>" in str(exc.value)


def test_reddit_post_fails_when_every_source_fails(monkeypatch, tool_fns):
    async def acquire(url):
        raise RuntimeError("blocked")

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    with pytest.raises(ToolError) as exc:
        run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/comments/abc/title"))
    message = str(exc.value)
    assert "RSS" not in message
    assert "oEmbed failed (blocked)" in message
    assert "Brave Search not configured" in message


def test_reddit_developer_docs_use_normal_page_fetch(monkeypatch, tool_fns):
    calls = []

    async def acquire(url):
        calls.append(url)
        return _fetched(text="<html><head><title>Docs</title></head><body><h1>Migrate</h1><p>Guide text.</p></body></html>")

    monkeypatch.setattr(fp, "_acquire_page", acquire)
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://developers.reddit.com/docs/guides/migrate/public-api"
    )))
    assert calls == ["https://developers.reddit.com/docs/guides/migrate/public-api"]
    assert out["format"] != "json"
    assert "Guide text." in out["content"]


def test_reddit_oembed_reports_rate_limit_on_richer_source(monkeypatch, tool_fns):
    monkeypatch.setattr(fp.server_settings, "debug", False)

    async def acquire(url):
        return _fetched(
            text=json.dumps({"title": "Fallback title", "provider_name": "reddit"}),
            content_type="application/json",
        )

    async def brave_query(**kwargs):
        raise RuntimeError("Brave returned HTTP 429")

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    monkeypatch.setattr(fp.cfg, "brave_api_key", "brave-key")
    monkeypatch.setattr(fp.cfg, "brave_api_url", "https://brave.test/llm/context")
    monkeypatch.setattr(rd, "_brave_query", brave_query)
    out = json.loads(
        run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/comments/abc/title"))
    )
    assert out["reddit_coverage"] == "metadata_only"
    assert "HTTP 429" in out["note"]
    assert "Retry later" in out["note"]


def test_reddit_rate_limit_on_poorer_source_does_not_suggest_retry():
    acquisition = rd.RedditAcquisition(
        {}, {"post": {}, "comments": []}, "archive",
        ["OAuth JSON skipped (not configured)", "Archive succeeded",
         "oEmbed failed (HTTP 429)"],
    )
    assert not any("Retry later" in n for n in rd.reddit_notes(acquisition))
    acquisition = acquisition._replace(
        source="oembed", trace=["Archive failed (HTTP 429)"],
    )
    assert any("Retry later" in n for n in rd.reddit_notes(acquisition))


# --------------------------- Reddit / Arctic Shift archive ---------------------------

_ARCHIVE = "https://archive.test/api"


def _archive_post(**overrides):
    post = {
        "id": "abc", "title": "Archived title", "author": "poster",
        "subreddit": "python", "score": 12, "num_comments": 2,
        "permalink": "/r/python/comments/abc/title/",
        "url": "https://www.reddit.com/r/python/comments/abc/title/",
        "selftext": "Archived body", "created_utc": 1700000000,
        "retrieved_on": 1700000020, "_meta": {"retrieved_2nd_on": 1700100000},
        "removed_by_category": None,
    }
    post.update(overrides)
    return post


def _archive_tree(n=2, more=0):
    children = [
        {"kind": "t1", "data": {"author": f"c{i}", "score": i, "body": f"comment {i}"}}
        for i in range(n)
    ]
    if more:
        children.append({"kind": "more", "data": {"count": more, "children": ["x"] * more}})
    return children


def _enable_archive(monkeypatch, patch_httpx, routes, *, forbid_acquire=True):
    """Point the archive at a mock; routes maps API path -> response or callable."""
    monkeypatch.setattr(fp.cfg, "reddit_archive_api_url", _ARCHIVE)
    requests = []

    def handler(request):
        requests.append(request)
        assert request.url.host == "archive.test"
        route = routes[request.url.path.removeprefix("/api")]
        if callable(route):
            return route(request)
        return rd.httpx.Response(200, json=route, request=request)

    patch_httpx(handler)
    if forbid_acquire:
        async def acquire(url):
            raise AssertionError(f"unexpected Reddit/oEmbed fetch: {url}")

        monkeypatch.setattr(rd, "_acquire_page", acquire)
    return requests


def test_reddit_archive_post_hit(monkeypatch, tool_fns, patch_httpx):
    monkeypatch.setattr(fp.server_settings, "debug", False)
    monkeypatch.setattr(fp.cfg, "reddit_archive_max_comments", 123)
    queries = _enable_brave(monkeypatch, [])
    requests = _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post()]},
        "/comments/tree": {"data": _archive_tree(2)},
    })
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title/?context=3"
    )))
    assert queries == []
    params = {r.url.path: dict(r.url.params) for r in requests}
    assert params["/api/posts/ids"] == {"ids": "abc"}  # no fields= whitelist
    assert params["/api/comments/tree"] == {"link_id": "t3_abc", "limit": "123"}
    assert out["format"] == "json"
    assert out["via"] == "arctic_shift"
    assert out["url"].startswith(_ARCHIVE + "/posts/ids?")
    content = json.loads(out["content"])
    assert content["post"]["title"] == "Archived title"
    assert content["post"]["permalink"] == "https://www.reddit.com/r/python/comments/abc/title/"
    assert "removed_by_category" not in content["post"]
    assert content["archived_at"] == "2023-11-16T02:00:00Z"
    assert [c["body"] for c in content["comments"]] == ["comment 0", "comment 1"]
    assert content["comments_incomplete"] is False
    assert "archived_at" in out["note"]
    assert "Arctic Shift" in out["note"]


def test_reddit_archive_credentials_are_not_in_provenance_or_partial_errors(
    monkeypatch, tool_fns, patch_httpx
):
    monkeypatch.setattr(fp.server_settings, "debug", False)
    requests = _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post()]},
        "/comments/tree": {
            "error": "Bad password mock:p@ss or mock%3Ap%40ss",
        },
    })
    monkeypatch.setattr(
        fp.cfg, "reddit_archive_api_url", "https://archive-user:mock%3Ap%40ss@archive.test/api"
    )
    raw = run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title/"
    ))
    out = json.loads(raw)
    assert out["url"] == _ARCHIVE + "/posts/ids?ids=abc"
    assert len(requests) == 2
    for request in requests:
        assert not request.url.userinfo
        assert request.headers["authorization"] == (
            "Basic " + b64encode(b"archive-user:mock:p@ss").decode("ascii")
        )
    assert "archive-user" not in raw
    assert "mock:p@ss" not in raw
    assert "mock%3Ap%40ss" not in raw
    assert "Bad password REDACTED or REDACTED" in json.loads(out["content"])["comments_unavailable"]


def test_reddit_archive_credentials_are_redacted_from_tool_error(monkeypatch, tool_fns, patch_httpx):
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/search": {"error": "Could not authenticate with archive-user:private-pass"},
    })
    monkeypatch.setattr(
        fp.cfg, "reddit_archive_api_url", "https://archive-user:private-pass@archive.test/api"
    )
    with pytest.raises(ToolError, match="Could not authenticate with REDACTED") as exc:
        run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/search/?q=asyncio"))
    assert "private-pass" not in str(exc.value)
    assert "archive-user" not in str(exc.value)


def test_reddit_archive_more_nodes_mark_incomplete(monkeypatch, tool_fns, patch_httpx):
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post(num_comments=5)]},
        "/comments/tree": {"data": _archive_tree(2, more=3)},
    })
    content = json.loads(json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title"
    )))["content"])
    assert content["more_children"] == 3
    assert content["comments_incomplete"] is True
    assert content["comments_reported"] == 5


def test_reddit_archive_fresh_snapshot_counts_are_not_trusted(monkeypatch, tool_fns, patch_httpx):
    # First-ingest snapshot: no _meta yet and num_comments still 0.
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post(num_comments=0, _meta=None)]},
        "/comments/tree": {"data": _archive_tree(1)},
    })
    content = json.loads(json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title"
    )))["content"])
    assert content["archived_at"] == "2023-11-14T22:13:40Z"  # retrieved_on
    assert "comments_reported" not in content
    assert content["comments_incomplete"] is None


def test_reddit_archive_removed_post_is_served_and_flagged(monkeypatch, tool_fns, patch_httpx):
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post(removed_by_category="moderator")]},
        "/comments/tree": {"data": []},
    })
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title"
    )))
    content = json.loads(out["content"])
    assert content["post"]["selftext"] == "Archived body"
    assert content["post"]["removed_by_category"] == "moderator"
    assert "removed_by_category: moderator" in out["note"]


def test_reddit_archive_removed_placeholder_note_says_only_title_survives(
    monkeypatch, tool_fns, patch_httpx
):
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post(selftext="[removed]", removed_by_category="moderator")]},
        "/comments/tree": {"data": _archive_tree(1)},
    })
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title"
    )))
    assert json.loads(out["content"])["post"]["title"] == "Archived title"
    assert "before the archive captured its text" in out["note"]
    assert "the content shown is the archived copy" not in out["note"]


def test_reddit_archive_copy_without_content_reports_deleted(monkeypatch, tool_fns, patch_httpx):
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post(title="[deleted]", selftext="[removed]")]},
        "/comments/tree": {"data": []},
    })
    with pytest.raises(ToolError) as exc:
        run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/comments/abc/title"))
    assert "deleted or removed" in str(exc.value)


def test_reddit_archive_miss_falls_through_to_oembed(monkeypatch, tool_fns, patch_httpx):
    monkeypatch.setattr(fp.server_settings, "debug", True)
    now = 1_800_000_000.0
    monkeypatch.setattr(rd, "_utc_now", lambda: now)
    requests = _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": []},
        "/comments/tree": {"data": []},
        # The global newest post is current: the archive is healthy.
        "/posts/search": {"data": [{"id": "z", "created_utc": now - 60}]},
    }, forbid_acquire=False)
    calls = []

    async def acquire(url):
        calls.append(url)
        return _oembed_fetched()

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title"
    )))
    assert len(calls) == 1 and "/oembed?" in calls[0]
    assert out["reddit_source"] == "oembed"
    assert out["reddit_coverage"] == "metadata_only"
    assert "Archive failed (archive has no copy of post abc)" in out["note"]
    assert "not evidence the post was deleted" in out["note"]
    assert "behind real time" not in out["note"]
    freshness = [r for r in requests if r.url.path == "/api/posts/search"]
    assert len(freshness) == 1
    assert dict(freshness[0].url.params) == {
        "sort": "desc", "limit": "3", "fields": "id,created_utc",
    }


@pytest.mark.parametrize("failure, detail", [
    (lambda r: rd.httpx.Response(429, headers={"x-ratelimit-reset": "42"}, request=r),
     "HTTP 429, rate limit resets in 42s"),
    (lambda r: rd.httpx.Response(500, request=r), "HTTP 500"),
    (lambda r: rd.httpx.Response(
        200, json={"data": None, "error": "Timeout. Maybe slow down a bit"}, request=r),
     "archive error: Timeout. Maybe slow down a bit"),
])
def test_reddit_archive_failure_falls_through_to_brave(
    monkeypatch, tool_fns, patch_httpx, failure, detail
):
    monkeypatch.setattr(fp.server_settings, "debug", True)
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": failure,
        "/comments/tree": {"data": []},
    }, forbid_acquire=False)

    async def acquire(url):
        return _oembed_fetched()

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    _enable_brave(monkeypatch, [{
        "url": "https://www.reddit.com/r/python/comments/abc/title/",
        "title": "t", "snippets": ["excerpt"],
    }])
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title"
    )))
    assert out["via"] == "brave_llm_context"
    assert out["reddit_coverage"] == "excerpts"
    assert f"Archive failed ({detail})" in out["note"]
    # Only an archive 429 (a source richer than excerpts) suggests a retry.
    assert ("Retry later" in out["note"]) is ("HTTP 429" in detail)
    # An archive error is not a miss; no freshness probe and no miss note.
    assert "no copy of this post" not in out["note"]


def test_reddit_archive_timeout_is_retried_once(monkeypatch, tool_fns, patch_httpx):
    attempts = []

    def posts(request):
        attempts.append(request)
        if len(attempts) == 1:
            return rd.httpx.Response(
                422, json={"data": None, "error": "Timeout. Maybe slow down a bit"},
                request=request,
            )
        return rd.httpx.Response(200, json={"data": [_archive_post()]}, request=request)

    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": posts,
        "/comments/tree": {"data": []},
    })
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title"
    )))
    assert len(attempts) == 2
    assert out["via"] == "arctic_shift"


def test_reddit_archive_error_body_on_http_error_is_reported(monkeypatch, tool_fns, patch_httpx):
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/search": lambda r: rd.httpx.Response(
            400, json={"data": None, "error": "'x' is not a valid field"}, request=r),
    })
    with pytest.raises(ToolError) as exc:
        run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/"))
    assert "HTTP 400, archive error: 'x' is not a valid field" in str(exc.value)


def test_reddit_archive_comment_tree_failure_keeps_post(monkeypatch, tool_fns, patch_httpx):
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post()]},
        "/comments/tree": lambda r: rd.httpx.Response(502, request=r),
    })
    content = json.loads(json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title"
    )))["content"])
    assert content["post"]["selftext"] == "Archived body"
    assert content["comments"] == []
    assert content["comments_incomplete"] is True
    assert "HTTP 502" in content["comments_unavailable"]


@pytest.mark.parametrize("invalid", [{}, {"data": None}, {"data": {"unexpected": "shape"}}])
def test_reddit_malformed_archive_tree_is_unavailable_and_not_cached(
    monkeypatch, tool_fns, patch_httpx, invalid
):
    monkeypatch.setattr(rd, "_reddit_archive_cache", rd.TTLCache(300, 8))
    trees = iter([invalid, {"data": []}])
    requests = _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post(num_comments=0)]},
        "/comments/tree": lambda r: rd.httpx.Response(200, json=next(trees), request=r),
    })
    url = "https://www.reddit.com/r/python/comments/abc/title"
    first = json.loads(json.loads(run(tool_fns["fetch_page"](url=url)))["content"])
    assert first["post"]["selftext"] == "Archived body"
    assert first["comments"] == []
    assert first["comments_incomplete"] is True
    assert "expected an array" in first["comments_unavailable"]

    second = json.loads(json.loads(run(tool_fns["fetch_page"](url=url)))["content"])
    assert second["comments"] == []
    assert second["comments_incomplete"] is False
    assert "comments_unavailable" not in second
    assert sum(r.url.path == "/api/comments/tree" for r in requests) == 2


def test_reddit_archive_download_cap(monkeypatch, tool_fns, patch_httpx):
    monkeypatch.setattr(fp.server_settings, "debug", True)
    monkeypatch.setattr(fp.cfg, "max_download_bytes", 64)
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post(selftext="x" * 500)]},
        "/comments/tree": {"data": []},
    }, forbid_acquire=False)

    async def acquire(url):
        if "/oembed?" in url:
            return _oembed_fetched()
        raise RuntimeError("blocked")

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title"
    )))
    assert json.loads(out["content"])["title"] == "Oembed title"
    assert "Archive failed (Archive response exceeds the 64-byte" in out["note"]


def test_reddit_archive_disabled_is_traced(monkeypatch, tool_fns):
    monkeypatch.setattr(fp.server_settings, "debug", True)

    async def acquire(url):
        if "/oembed?" in url:
            return _oembed_fetched()
        raise RuntimeError("blocked")

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title"
    )))
    assert "Archive skipped (not configured)" in out["note"]


def test_reddit_archive_subreddit_listing(monkeypatch, tool_fns, patch_httpx):
    monkeypatch.setattr(fp.cfg, "reddit_archive_max_listing", 10)
    requests = _enable_archive(monkeypatch, patch_httpx, {
        "/posts/search": {"data": [
            {"id": "p1", "title": "Older", "subreddit": "python", "created_utc": 100},
            {"id": "p2", "title": "Newer", "subreddit": "python", "created_utc": 200,
             "selftext": "body", "url": "https://example.com/a"},
        ]},
    })
    out = json.loads(run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/top/")))
    assert dict(requests[0].url.params)["subreddit"] == "python"
    content = json.loads(out["content"])
    assert content["listing"] == "r/python"
    assert content["sort"] == "newest_first"
    assert [i["title"] for i in content["items"]] == ["Newer", "Older"]
    assert content["items"][0]["permalink"] == "https://www.reddit.com/r/python/comments/p2/"
    assert content["items"][0]["url"] == "https://example.com/a"
    assert "type" not in content["items"][0]
    assert "newest first" in out["note"]
    assert "hot/top ranking is not available" in out["note"]


def test_reddit_archive_listing_marks_removed_text(monkeypatch, tool_fns, patch_httpx):
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/search": {"data": [
            {"id": "p1", "title": "Gone", "subreddit": "python", "selftext": "[removed]"},
        ]},
    })
    out = json.loads(run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/")))
    item = json.loads(out["content"])["items"][0]
    assert "text" not in item
    assert item["text_removed"] is True
    assert "text_removed marks items" in out["note"]


def test_reddit_cached_archive_result_skips_quiet_period(monkeypatch, tool_fns, patch_httpx):
    monkeypatch.setattr(rd, "_reddit_archive_cache", rd.TTLCache(300, 8))
    monkeypatch.setattr(fp.cfg, "reddit_request_delay_seconds", 5)
    monkeypatch.setattr(rd, "_reddit_request_queue", rd._RedditRequestQueue())
    sleeps = []

    async def sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(fp.anyio, "sleep", sleep)
    requests = _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post()]},
        "/comments/tree": {"data": _archive_tree(1)},
    })
    url = "https://www.reddit.com/r/python/comments/abc/title"
    first = json.loads(run(tool_fns["fetch_page"](url=url)))["content"]
    for variant in (url, url + "/?context=3", url + "?share_id=x"):
        assert json.loads(run(tool_fns["fetch_page"](url=variant)))["content"] == first
    assert len(requests) == 2  # post + tree, once
    assert sleeps == []


def test_reddit_archive_cache_does_not_preempt_oauth(monkeypatch):
    monkeypatch.setattr(rd, "_reddit_archive_cache", rd.TTLCache(300, 8))
    monkeypatch.setattr(fp.cfg, "reddit_archive_api_url", _ARCHIVE)
    rd._reddit_archive_cache.set(rd._archive_post_cache_key("abc"), ({}, {"post": {}}))
    url = "https://www.reddit.com/r/python/comments/abc/title"
    assert rd._reddit_archive_cached(url)[2] == "archive"
    monkeypatch.setattr(fp.cfg, "reddit_client_id", "client-id")
    assert rd._reddit_archive_cached(url) is None


def test_reddit_query_returns_matching_comments(monkeypatch, tool_fns, patch_httpx):
    tree = [
        {"kind": "t1", "data": {"id": "c1", "author": "alice", "score": 5,
                                 "body": "I would ride the horse."}},
        {"kind": "t1", "data": {"author": "bob", "score": 2, "body": "Call animal control."}},
        {"kind": "t1", "data": {"author": "carol", "score": 1, "body": "Offer the horse a carrot."}},
    ]
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post(selftext="A horse walks in.")]},
        "/comments/tree": {"data": tree},
    })
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title", query="horse",
        context_lines=0,
    )))
    assert out["format"] == "text"
    assert out["match_count"] == 3
    assert "Call animal control" not in out["content"]
    assert "## Comment 1 (u/alice, score 5) {#comment-1}" in out["content"]
    assert "Offer the horse a carrot." in out["content"]
    headings = [m["heading"]["anchor"] for m in out["match_metadata"]]
    assert headings == ["post", "comment-1", "comment-3"]
    assert out["match_metadata"][0]["heading"]["citation_url"] == (
        "https://www.reddit.com/r/python/comments/abc/title/"
    )
    assert out["match_metadata"][1]["heading"]["citation_url"] == (
        "https://www.reddit.com/r/python/comments/abc/title/c1/"
    )
    assert "citation_url" not in out["match_metadata"][2]["heading"]  # no id


def test_reddit_query_does_not_match_bylines_or_subreddit(monkeypatch, tool_fns, patch_httpx):
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/search": {"data": [
            {"id": "p1", "title": "Packaging help", "author": "pythonfan",
             "subreddit": "Python", "selftext": "setuptools question"},
            {"id": "p2", "title": "Why Python 3.15?", "author": "other",
             "subreddit": "Python"},
        ]},
    })
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/Python/", query="python",
    )))
    assert out["match_count"] == 1
    assert [m["heading"]["anchor"] for m in out["match_metadata"]] == ["item-2"]
    assert "Packaging help" not in out["content"]
    # A comment-header-only query (author, score) finds nothing.
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/Python/", query="pythonfan",
    )))
    assert out["match_count"] == 0
    assert "Arctic Shift" in out["note"]


def test_reddit_query_without_matches_is_empty_result(monkeypatch, tool_fns, patch_httpx):
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post()]},
        "/comments/tree": {"data": _archive_tree(2)},
    })
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title", query="zebra",
    )))
    assert out["match_count"] == 0
    assert out["content"] == ""
    assert "empty result" in out["note"]


def test_reddit_query_on_listing_and_oembed(monkeypatch, tool_fns, patch_httpx):
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/search": {"data": [
            {"id": "p1", "title": "asyncio tips", "subreddit": "python"},
            {"id": "p2", "title": "packaging", "subreddit": "python"},
        ]},
    })
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/", query="asyncio", include_match_toc=True,
    )))
    assert out["match_count"] == 1
    assert "packaging" not in out["content"]
    assert out["matching_toc"][0]["citation_url"] == "https://www.reddit.com/r/python/comments/p1/"

    monkeypatch.setattr(fp.cfg, "reddit_archive_api_url", "")

    async def acquire(url):
        if "/oembed?" in url:
            return _oembed_fetched(title="Oembed horse")
        raise RuntimeError("blocked")

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title", query="horse",
    )))
    assert out["match_count"] == 1
    assert "Oembed horse" in out["content"]


def test_reddit_truncated_json_suggests_query(monkeypatch, tool_fns, patch_httpx):
    monkeypatch.setattr(fp.cfg, "max_page_chars", 200)
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post()]},
        "/comments/tree": {"data": _archive_tree(20)},
    })
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title"
    )))
    assert out["truncated"] is True
    assert "retry with `query=`" in out["note"]


def test_reddit_archive_subreddit_search_listing(monkeypatch, tool_fns, patch_httpx):
    requests = _enable_archive(monkeypatch, patch_httpx, {
        "/posts/search": {"data": [{"id": "p1", "title": "asyncio tips", "subreddit": "python"}]},
    })
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/search/?q=asyncio&restrict_sr=1"
    )))
    assert dict(requests[0].url.params)["title"] == "asyncio"
    assert "post titles only" in out["note"]


def test_reddit_archive_search_with_no_matches_succeeds(monkeypatch, tool_fns, patch_httpx):
    _enable_archive(monkeypatch, patch_httpx, {"/posts/search": {"data": []}})
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/search/?q=nomatch"
    )))
    assert out["via"] == "arctic_shift"
    content = json.loads(out["content"])
    assert content["match"] == "title"
    assert content["items"] == []
    assert content["items_returned"] == 0


def test_reddit_archive_search_with_invalid_data_fails(monkeypatch, tool_fns, patch_httpx):
    _enable_archive(monkeypatch, patch_httpx, {"/posts/search": {"data": None}})
    with pytest.raises(ToolError, match="expected an array in archive listing data"):
        run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/search/?q=asyncio"))


@pytest.mark.parametrize("suffix", ["comments", "comments/"])
def test_reddit_archive_user_comments_view(monkeypatch, tool_fns, patch_httpx, suffix):
    requests = _enable_archive(monkeypatch, patch_httpx, {
        "/comments/search": {"data": [
            {"id": "c1", "body": "Comment", "subreddit": "s", "link_id": "t3_p9",
             "created_utc": 200},
        ]},
    })
    out = json.loads(run(tool_fns["fetch_page"](
        url=f"https://www.reddit.com/user/someone/{suffix}"
    )))
    listing = [r for r in requests if r.url.params.get("author")]
    assert [r.url.path for r in listing] == ["/api/comments/search"]
    assert listing[0].url.params["author"] == "someone"
    # A 1970 newest item triggers one global comment freshness check.
    assert [r.url.path for r in requests if not r.url.params.get("author")] == [
        "/api/comments/search"
    ]
    assert json.loads(out["content"])["items"][0]["text"] == "Comment"


def test_reddit_archive_user_listing_merges_posts_and_comments(monkeypatch, tool_fns, patch_httpx):
    monkeypatch.setattr(fp.cfg, "reddit_archive_max_listing", 2)
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/search": {"data": [
            {"id": "p1", "title": "Post", "subreddit": "s", "created_utc": 300},
            {"id": "p0", "title": "Old post", "subreddit": "s", "created_utc": 50},
        ]},
        "/comments/search": {"data": [
            {"id": "c1", "body": "Comment", "subreddit": "s", "link_id": "t3_p9",
             "created_utc": 200},
        ]},
    })
    content = json.loads(json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/user/someone/"
    )))["content"])
    assert content["listing"] == "u/someone"
    assert [i["type"] for i in content["items"]] == ["post", "comment"]
    assert content["items_returned"] == 2


def test_reddit_listing_all_sources_fail_points_to_search(monkeypatch, tool_fns, patch_httpx):
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/search": lambda r: rd.httpx.Response(503, request=r),
    })
    with pytest.raises(ToolError) as exc:
        run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/"))
    message = str(exc.value)
    assert "Archive failed (HTTP 503)" in message
    assert "RSS" not in message
    assert "site:reddit.com/r/<subreddit>" in message


def test_reddit_search_listing_without_archive_fetches_nothing(monkeypatch, tool_fns):
    async def acquire(url):
        raise AssertionError("no Reddit listing source should be fetched")

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    with pytest.raises(ToolError) as exc:
        run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/search/?q=x"))
    assert "site:reddit.com/r/<subreddit>" in str(exc.value)


@pytest.mark.parametrize("oembed", [
    _fetched(status=404, text="not found", content_type="text/plain"),
    _fetched(text=json.dumps({"title": "[deleted]", "author_name": ""}),
             content_type="application/json"),
])
def test_reddit_oembed_deleted_post_reports_deleted(monkeypatch, tool_fns, oembed):
    queries = _enable_brave(monkeypatch, [])

    async def acquire(url):
        return oembed

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    with pytest.raises(ToolError) as exc:
        run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/comments/abc/title"))
    assert "deleted" in str(exc.value)
    assert queries == []


def test_json_content_returned_as_json(monkeypatch, tool_fns):
    _patch_fetch(monkeypatch, _fetched(text='{"key": "value"}', content_type="application/json"))
    out = json.loads(run(tool_fns["fetch_page"](url="https://example.com/api")))
    assert out["format"] == "json"
    assert json.loads(out["content"]) == {"key": "value"}


# --------------------------- blocked / contentless ---------------------------

def test_contentless_accepted_artifact_still_raises(monkeypatch, tool_fns):
    _patch_fetch(monkeypatch, _fetched(text="<html><body>; ;</body></html>"))
    with pytest.raises(ToolError) as exc:
        run(tool_fns["fetch_page"](url="https://example.com"))
    assert "no extractable text" in str(exc.value)


def test_standalone_raster_image_returns_explicit_placeholder(monkeypatch, tool_fns):
    fetched = _fetched(
        content_type="image/png", body=b"\x89PNG\r\n\x1a\nbinary", text=None
    )
    fetched["resource_kind"] = "image"
    _patch_fetch(monkeypatch, fetched)
    out = json.loads(
        run(tool_fns["fetch_page"](url="https://example.com/photo.png"))
    )
    assert out["format"] == "image"
    assert out["media_type"] == "image/png"
    assert out["filename"] == "photo.png"
    assert "[Image at this location:" in out["content"]
    assert "no alt text, caption, or embedded description" in out["content"]
    assert "in place of the image" in out["note"]
    assert "not visual analysis" in out["note"]


def test_standalone_svg_returns_embedded_description(monkeypatch, tool_fns):
    svg = "<svg><title>Network diagram</title><desc>Three connected nodes</desc></svg>"
    fetched = _fetched(content_type="image/svg+xml", text=svg, body=None)
    fetched["resource_kind"] = "image"
    _patch_fetch(monkeypatch, fetched)
    out = json.loads(
        run(tool_fns["fetch_page"](url="https://example.com/network.svg"))
    )
    assert out["format"] == "image"
    assert out["description"] == "Network diagram — Three connected nodes"
    assert out["description_source"] == "embedded SVG title+description"
    assert out["content"] == (
        "[Image at this location: Network diagram — Three connected nodes]"
    )


def test_unsupported_binary_media_raises_actionable_error(monkeypatch, tool_fns):
    _patch_fetch(
        monkeypatch,
        _fetched(content_type="audio/mpeg", body=b"ID3binary", text=None),
    )
    with pytest.raises(ToolError) as exc:
        run(tool_fns["fetch_page"](url="https://example.com/audio.mp3"))
    msg = str(exc.value)
    assert "cannot extract that media type" in msg
    assert "audio/mpeg" in msg
    assert "direct download" in msg


# --------------------------- YouTube routing ---------------------------

def test_youtube_url_returns_transcript(monkeypatch, tool_fns):
    async def fake_transcript(url, force_timestamps=False):
        return "Transcript for YouTube video abc\n---\nhello world"

    monkeypatch.setattr(fp, "fetch_transcript", fake_transcript)
    out = json.loads(run(tool_fns["fetch_page"](url="https://www.youtube.com/watch?v=dQw4w9WgXcQ")))
    assert out["format"] == "youtube_transcript"
    assert "hello world" in out["content"]


def test_youtube_query_matching_toc_uses_timestamps(monkeypatch, tool_fns):
    async def fake_transcript(url, force_timestamps=False):
        assert force_timestamps is True
        return (
            "Transcript for YouTube video abc\n---\n"
            "[0:10] introduction\n[1:25] target phrase\n[2:00] ending"
        )

    monkeypatch.setattr(fp, "fetch_transcript", fake_transcript)
    out = json.loads(
        run(
            tool_fns["fetch_page"](
                url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                query="target",
                context_lines=0,
                include_match_toc=True,
            )
        )
    )
    assert out["match_metadata"][0]["match_lines"] == [2]
    assert out["matching_toc"] == [{
        "label": "Transcript at 1:25",
        "timestamp": "1:25",
        "match_count": 1,
        "windows": [1],
    }]


def test_youtube_transcript_uses_truncation(monkeypatch, tool_fns):
    monkeypatch.setattr(fp.cfg, "max_page_chars", 10)

    async def fake_transcript(url, force_timestamps=False):
        return "0123456789ABCDEFGHIJ"

    monkeypatch.setattr(fp, "fetch_transcript", fake_transcript)
    out = json.loads(run(tool_fns["fetch_page"](url="https://www.youtube.com/watch?v=dQw4w9WgXcQ")))
    assert out["format"] == "youtube_transcript"
    assert out["content"].startswith("0123456789")
    assert "truncated at 10 chars" in out["content"]
    assert out["truncated"] is True
    assert out["next_offset"] == 10
    assert "query=" in out["note"]


def test_youtube_transcript_respects_offset(monkeypatch, tool_fns):
    monkeypatch.setattr(fp.cfg, "max_page_chars", 10)

    async def fake_transcript(url, force_timestamps=False):
        return "0123456789ABCDEFGHIJ"

    monkeypatch.setattr(fp, "fetch_transcript", fake_transcript)
    out = json.loads(
        run(
            tool_fns["fetch_page"](
                url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                offset=10,
            )
        )
    )
    assert out["format"] == "youtube_transcript"
    assert out["content"] == "ABCDEFGHIJ"
    assert out["offset"] == 10
    assert "truncated" not in out


# --------------------------- Reddit OAuth & archive redirects / token (#11) ---------------------------

def test_reddit_token_rejects_null_access_token(monkeypatch, patch_httpx):
    rd._invalidate_reddit_token()
    monkeypatch.setattr(rd.cfg, "reddit_client_id", "cid")
    monkeypatch.setattr(rd.cfg, "reddit_client_secret", "csec")
    monkeypatch.setattr(rd.cfg, "reddit_user_agent", "test-ua/1.0")
    patch_httpx(lambda req: httpx.Response(200, json={"access_token": None, "expires_in": 3600}))
    with pytest.raises(RuntimeError, match="empty access token"):
        run(rd._reddit_token())
    assert rd._reddit_access_token is None


def test_reddit_oauth_follows_redirect_and_invalidates_token_on_401(monkeypatch, patch_httpx):
    rd._invalidate_reddit_token()
    monkeypatch.setattr(rd.cfg, "reddit_client_id", "cid")
    monkeypatch.setattr(rd.cfg, "reddit_client_secret", "csec")
    monkeypatch.setattr(rd.cfg, "reddit_user_agent", "test-ua/1.0")
    rd._reddit_access_token = "tok-1"
    rd._reddit_access_token_expires_at = rd.time.monotonic() + 3600
    rd._reddit_access_token_credentials = ("cid", "csec")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/comments/abc":
            return httpx.Response(
                302,
                headers={"location": "/r/python/comments/abc/title"},
            )
        if request.url.path == "/comments/revoked":
            return httpx.Response(401, text="Unauthorized")
        return httpx.Response(200, json=[{"kind": "Listing"}, {"kind": "Listing"}])

    patch_httpx(handler)
    out = run(rd._fetch_reddit_oauth("https://www.reddit.com/comments/abc"))
    assert out["status"] == 200
    assert out["url"].endswith("/r/python/comments/abc/title")

    # HTTP 401 must purge the cached token so the next call refreshes.
    with pytest.raises(RuntimeError, match="HTTP 401"):
        run(rd._fetch_reddit_oauth("https://www.reddit.com/comments/revoked"))
    assert rd._reddit_access_token is None


def test_reddit_archive_follows_same_host_redirect_and_blocks_cross_host(monkeypatch, patch_httpx):
    monkeypatch.setattr(rd.cfg, "reddit_archive_api_url", "https://archive.example/api")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("ids") == "evil":
            return httpx.Response(302, headers={"location": "https://evil.other/leak"})
        if request.url.path == "/api/posts/search":
            return httpx.Response(301, headers={"location": "https://archive.example/v2/posts/search"})
        return httpx.Response(200, json={"data": [{"id": "abc"}]})

    patch_httpx(handler)
    _url, data = run(rd._reddit_archive_get_once("/posts/search", {"ids": "abc"}))
    assert data == [{"id": "abc"}]

    with pytest.raises(RuntimeError, match="unexpected host"):
        run(rd._reddit_archive_get_once("/posts/search", {"ids": "evil"}))


@pytest.mark.parametrize("base, location, allowed", [
    ("https://user:pass@archive.example/api", "http://archive.example/v2", False),
    ("https://user:pass@archive.example/api", "https://archive.example:8443/v2", False),
    ("http://user:pass@archive.example:8080/api", "https://archive.example/v2", False),
    ("https://user:pass@archive.example/api", "https://archive.example:443/v2", True),
    ("http://user:pass@archive.example/api", "https://archive.example/v2", True),
    # Without credentials there is nothing to leak, so same-host hops still work.
    ("https://archive.example/api", "http://archive.example/v2", True),
])
def test_reddit_archive_redirect_never_leaks_credentials(
    monkeypatch, patch_httpx, base, location, allowed
):
    """Basic auth must not be resent over cleartext http or to another port."""
    monkeypatch.setattr(rd.cfg, "reddit_archive_api_url", base)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/v2":
            return httpx.Response(200, json={"data": [{"id": "abc"}]})
        return httpx.Response(302, headers={"location": location})

    patch_httpx(handler)
    if allowed:
        _url, data = run(rd._reddit_archive_get_once("/posts/search", {"ids": "abc"}))
        assert data == [{"id": "abc"}]
        assert len(seen) == 2
        assert ("authorization" in seen[1].headers) == ("@" in base)
    else:
        with pytest.raises(RuntimeError, match="resend credentials"):
            run(rd._reddit_archive_get_once("/posts/search", {"ids": "abc"}))
        assert len(seen) == 1
        assert "authorization" in seen[0].headers


def test_reddit_oauth_redirect_never_resends_bearer_to_another_port(monkeypatch, patch_httpx):
    async def fake_token():
        return "tok-1"

    monkeypatch.setattr(rd, "_reddit_token", fake_token)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(302, headers={"location": "https://oauth.reddit.com:8443/x"})

    patch_httpx(handler)
    with pytest.raises(RuntimeError, match="resend credentials"):
        run(rd._fetch_reddit_oauth("https://www.reddit.com/comments/abc"))
    assert len(seen) == 1


def test_reddit_oauth_listing_is_compacted_and_cached_across_offsets(monkeypatch, tool_fns):
    """#28: OAuth listings support query= and reuse cache when paging with offset=."""
    monkeypatch.setattr(rd.cfg, "reddit_client_id", "cid")
    monkeypatch.setattr(rd.cfg, "reddit_client_secret", "csec")
    monkeypatch.setattr(rd.cfg, "reddit_user_agent", "ua/1.0")
    monkeypatch.setattr(rd, "_reddit_oauth_cache", rd.TTLCache(300, 8))
    monkeypatch.setattr(fp.cfg, "max_page_chars", 80)

    calls = 0

    async def fake_oauth(url):
        nonlocal calls
        calls += 1
        listing = {
            "kind": "Listing",
            "data": {
                "children": [
                    {
                        "kind": "t3",
                        "data": {
                            "id": "p1",
                            "title": "AsyncIO deep dive",
                            "author": "alice",
                            "subreddit": "Python",
                            "score": 100,
                            "permalink": "/r/Python/comments/p1/asyncio/",
                            "selftext": "Event loop internals and structured concurrency.",
                        },
                    }
                ]
            },
        }
        return {
            "url": "https://oauth.reddit.com/r/Python/hot",
            "status": 200,
            "content_type": "application/json",
            "text": json.dumps(listing),
            "bytes": None,
            "via": "reddit_oauth",
            "blocked_detected": False,
        }

    monkeypatch.setattr(rd, "_fetch_reddit_oauth", fake_oauth)
    page1 = json.loads(run(tool_fns["fetch_page"](url="https://www.reddit.com/r/Python/")))
    assert page1["truncated"] is True
    page2 = json.loads(
        run(
            tool_fns["fetch_page"](
                url="https://www.reddit.com/r/Python/",
                offset=page1["next_offset"],
            )
        )
    )
    assert calls == 1  # second page served from OAuth cache
    assert page2["offset"] == page1["next_offset"]

    # Query matching works on compacted OAuth listings too.
    monkeypatch.setattr(fp.cfg, "max_page_chars", 10000)
    q = json.loads(
        run(
            tool_fns["fetch_page"](
                url="https://www.reddit.com/r/Python/",
                query="concurrency",
            )
        )
    )
    assert q["match_count"] == 1
    assert calls == 1


def test_youtube_max_characters_does_not_block_query_and_sets_truncated(monkeypatch, tool_fns):
    """#28: youtube.max_characters truncates via _set_content AFTER query= filtering."""
    monkeypatch.setattr(fp.youtube_settings, "max_characters", 40)
    monkeypatch.setattr(fp.cfg, "max_page_chars", 100000)

    async def fake_transcript(url, force_timestamps=False):
        return (
            "Transcript for YouTube video abc\n---\n"
            + ("filler words " * 20)
            + "\n[5:00] secret needle at the end"
        )

    monkeypatch.setattr(fp, "fetch_transcript", fake_transcript)
    # Without query: truncated to youtube.max_characters with next_offset set.
    full = json.loads(run(tool_fns["fetch_page"](url="https://www.youtube.com/watch?v=dQw4w9WgXcQ")))
    assert full["truncated"] is True
    assert full["next_offset"] == 40
    assert "query=" in full["note"]

    # With query: finds needle past char 40, and does NOT contradictorily suggest query=.
    found = json.loads(
        run(
            tool_fns["fetch_page"](
                url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                query="needle",
            )
        )
    )
    assert found["match_count"] == 1
    assert "query=" not in (found.get("note") or "")


def test_truncation_hints_do_not_suggest_unsupported_or_active_params(monkeypatch, tool_fns):
    """#28: Documents never suggest section=; active section=/query= aren't re-suggested."""
    monkeypatch.setattr(fp.cfg, "max_page_chars", 40)

    # Document without query: suggests query=, NOT section=.
    fetched_doc = _fetched(content_type="application/pdf", body=b"%PDF-1.4")
    _patch_fetch(monkeypatch, fetched_doc)
    monkeypatch.setattr(fp, "_tika_extract", lambda data, url, **kw: "A" * 200)
    doc_out = json.loads(run(tool_fns["fetch_page"](url="https://example.com/a.pdf")))
    assert doc_out["truncated"] is True
    assert "query=" in doc_out["note"]
    assert "section=" not in doc_out["note"]

    # Document with query: suggests neither query= nor section=.
    doc_q = json.loads(run(tool_fns["fetch_page"](url="https://example.com/a.pdf", query="A")))
    assert doc_q["truncated"] is True
    assert "query=" not in doc_q["note"]
    assert "section=" not in doc_q["note"]

    # HTML section without query: suggests query=, NOT section=.
    html = "<article><h2>Overview</h2><p>" + ("Long sentence. " * 20) + "</p></article>"
    _patch_fetch(monkeypatch, _fetched(text=html))
    sec_out = json.loads(run(tool_fns["fetch_page"](url="https://example.com/p", section="Overview")))
    assert sec_out["truncated"] is True
    assert "query=" in sec_out["note"]
    assert "section=" not in sec_out["note"]

    # HTML with query: suggests section=, NOT query=.
    q_out = json.loads(run(tool_fns["fetch_page"](url="https://example.com/p", query="Long")))
    assert q_out["truncated"] is True
    assert "query=" not in q_out["note"]
    assert "section=" in q_out["note"]


def test_structured_and_section_modes_skip_full_markdown_render(monkeypatch, tool_fns):
    """#44: Structured and section modes must parse HTML once without calling _render_text_mode."""
    html = (
        "<html><head><title>Doc</title></head><body><article>"
        "<h1>Intro</h1><p>Intro body text here.</p>"
        "<h2>Details</h2><p>Detailed body text here.</p>"
        "</article></body></html>"
    )
    _patch_fetch(monkeypatch, _fetched(text=html))

    def forbidden_render(*args, **kwargs):
        raise AssertionError("_render_text_mode should not run for structured/section modes")

    monkeypatch.setattr(fp, "_render_text_mode", forbidden_render)

    structured = json.loads(
        run(tool_fns["fetch_page"](url="https://example.com/doc", mode="structured"))
    )
    assert structured["format"] == "structured"
    assert structured["content"]["title"] == "Doc"

    section = json.loads(
        run(tool_fns["fetch_page"](url="https://example.com/doc", section="Details"))
    )
    assert section["format"] == "section"
    assert "Detailed body text here." in section["content"]


def test_structured_mode_respects_max_enrich_headings_above_40(monkeypatch, tool_fns):
    """#46: max_enrich_headings > 40 must not be silently truncated at 40 in web_extract."""
    headings = "".join(f"<h2>Heading {i}</h2><p>Body {i}.</p>" for i in range(1, 51))
    html = f"<html><body><article>{headings}</article></body></html>"
    _patch_fetch(monkeypatch, _fetched(text=html))
    monkeypatch.setattr(fp.cfg, "max_enrich_headings", 50)

    out = json.loads(
        run(tool_fns["fetch_page"](url="https://example.com/many", mode="structured"))
    )
    assert len(out["content"]["headings"]) == 50
    assert len(out["content"]["toc"]) == 50


def test_reddit_archive_cache_enforces_max_item_bytes(monkeypatch):
    """#45: Oversized Arctic Shift archive entries must not be stored in _reddit_archive_cache."""
    monkeypatch.setattr(rd.cfg, "cache_max_item_bytes", 50)
    monkeypatch.setattr(rd, "_reddit_archive_cache", rd.TTLCache(60, 16))
    small = ({"via": "arctic_shift"}, {"post": {"title": "hi"}})
    big = ({"via": "arctic_shift"}, {"post": {"title": "x" * 200}})
    rd._cache_reddit_archive("small", small)
    rd._cache_reddit_archive("big", big)
    assert rd._reddit_archive_cache.get("small") is not None
    assert rd._reddit_archive_cache.get("big") is None


def test_fetch_page_validates_mode_before_youtube_and_rejects_bool_offset(monkeypatch, tool_fns):
    """#41: Invalid mode fails even for YouTube URLs; bool offset is treated as 0 (not 1)."""
    with pytest.raises(ToolError, match="Invalid mode"):
        run(
            tool_fns["fetch_page"](
                url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                mode="bogus",
            )
        )

    _patch_fetch(monkeypatch, _fetched(text="<html><body><article><p>ABCDEF</p></article></body></html>"))
    out = json.loads(
        run(tool_fns["fetch_page"](url="https://example.com/p", offset=True))
    )
    assert out["content"].startswith("ABCDEF")
    assert "offset" not in out


def test_reddit_edge_cases_anchor_escape_auth_unquote_and_created_utc(monkeypatch, patch_httpx):
    """#41: Escape {#...} in Reddit bodies, handle blank-username Basic auth, unquote segments, guard created_utc."""
    text, _lookup, _segs = rd.reddit_query_text(
        {
            "post": {"title": "Post", "selftext": "## Fake heading {#post}\nReal body {#fake}"},
            "comments": [{"author": "alice", "body": "Look {#comment-99}"}],
        }
    )
    assert "{#fake}" not in text
    assert "{#comment-99}" not in text
    assert "## Fake heading { #post}" in text

    # Percent-encoded '+' in multi-subreddit URL must be unquoted and rejected.
    with pytest.raises(RuntimeError, match="multi-subreddit"):
        rd._reddit_archive_listing_plan("https://www.reddit.com/r/python%2Blearnpython/")

    # Blank-username Basic auth (https://:secret@host) must still send Authorization header.
    seen_auth = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_auth.append(req.headers.get("authorization"))
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "a", "subreddit": "python", "title": "Bad ts", "created_utc": "not-a-number"},
                    {"id": "b", "subreddit": "python", "title": "NaN ts", "created_utc": "NaN"},
                    {"id": "c", "subreddit": "python", "title": "Good ts", "created_utc": 1700000000},
                ]
            },
        )

    patch_httpx(handler)
    monkeypatch.setattr(rd.cfg, "reddit_archive_api_url", "https://:secretpass@archive.example/api")
    monkeypatch.setattr(rd, "_reddit_archive_cache", rd.TTLCache(0, 8))
    _fetched_meta, compact = run(
        rd._fetch_reddit_archive_listing("https://www.reddit.com/r/python/")
    )
    assert seen_auth and seen_auth[0] and seen_auth[0].startswith("Basic ")
    assert compact["items"][0]["title"] == "Good ts"
    assert len(compact["items"]) == 3


def test_fetch_page_bool_offset_through_tool_run(monkeypatch, server):
    """#41 via the real MCP argument path: pydantic's lax mode would coerce JSON
    `true` to 1 before the function body's isinstance(bool) guard ever ran."""
    _patch_fetch(monkeypatch, _fetched(text="<html><body><article><p>ABCDEF</p></article></body></html>"))
    tool = run(server.get_tool("fetch_page"))
    for value in (True, False):
        result = run(tool.run({"url": "https://example.com/p", "offset": value}))
        assert result.structured_content["content"].startswith("ABCDEF")
        assert "offset" not in result.structured_content
    result = run(tool.run({"url": "https://example.com/p", "offset": 2}))
    assert result.structured_content["content"].startswith("CDEF")


@pytest.mark.parametrize("short", [
    "https://redd.it/ABC",
    "https://redd.it/abc/",
    "http://www.redd.it/abc?utm_source=share",
])
def test_reddit_shortlink_routes_through_reddit_chain(monkeypatch, tool_fns, patch_httpx, short):
    """redd.it/<id> 301s to www.reddit.com HTML (a bot challenge), so it must be
    expanded locally and served by the Reddit source chain, never the browser."""
    async def no_browser(url):
        raise AssertionError(f"redd.it shortlink reached page acquisition: {url}")

    monkeypatch.setattr(fp, "_acquire_page", no_browser)
    monkeypatch.setattr(rd, "_reddit_archive_cache", rd.TTLCache(0, 0))
    requests = _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post()]},
        "/comments/tree": {"data": _archive_tree(1)},
    })
    out = json.loads(run(tool_fns["fetch_page"](url=short)))
    assert out["original_url"] == short
    assert out["via"] == "arctic_shift"
    assert json.loads(out["content"])["post"]["title"]
    assert any("ids=abc" in str(r.url) for r in requests)


@pytest.mark.parametrize("bad", [
    "https://redd.it/",
    "https://redd.it/abc/def",
    "https://redd.it/r/python",
])
def test_reddit_shortlink_without_post_id_is_an_error(monkeypatch, tool_fns, bad):
    async def no_browser(url):
        raise AssertionError(f"redd.it shortlink reached page acquisition: {url}")

    monkeypatch.setattr(fp, "_acquire_page", no_browser)
    with pytest.raises(ToolError, match="Unsupported Reddit shortlink"):
        run(tool_fns["fetch_page"](url=bad))


# --------------------------- Reddit coverage fields ---------------------------

def test_reddit_coverage_on_thread_query_and_offset(monkeypatch, tool_fns, patch_httpx):
    monkeypatch.setattr(fp.cfg, "max_page_chars", 200)
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post()]},
        "/comments/tree": {"data": _archive_tree(20)},
    })
    url = "https://www.reddit.com/r/python/comments/abc/title"
    first = json.loads(run(tool_fns["fetch_page"](url=url)))
    assert (first["reddit_source"], first["reddit_coverage"]) == ("archive", "thread")
    assert first["format"] == "json"
    nxt = json.loads(run(tool_fns["fetch_page"](url=url, offset=first["next_offset"])))
    assert (nxt["reddit_source"], nxt["reddit_coverage"]) == ("archive", "thread")
    q = json.loads(run(tool_fns["fetch_page"](url=url, query="comment 3")))
    assert q["format"] == "text"
    assert (q["reddit_source"], q["reddit_coverage"]) == ("archive", "thread")
    # A complete thread needs no "what was searched" caveat.
    assert "were not searched" not in (q.get("note") or "")


def test_reddit_listing_coverage(monkeypatch, tool_fns, patch_httpx):
    now = 1_800_000_000.0
    monkeypatch.setattr(rd, "_utc_now", lambda: now)
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/search": {"data": [
            {"id": "p1", "title": "Fresh", "subreddit": "python", "created_utc": now - 60},
        ]},
    })
    out = json.loads(run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/")))
    assert out["reddit_coverage"] == "listing"


def test_reddit_link_only_post_is_a_thread(monkeypatch, tool_fns, patch_httpx):
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post(
            selftext="", url="https://example.com/article", num_comments=0,
        )]},
        "/comments/tree": {"data": []},
    })
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title"
    )))
    assert out["reddit_coverage"] == "thread"
    content = json.loads(out["content"])
    assert content["post"]["url"] == "https://example.com/article"
    assert content["comments_incomplete"] is False


def test_reddit_query_on_incomplete_thread_says_what_was_searched(
    monkeypatch, tool_fns, patch_httpx
):
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post(num_comments=9)]},
        "/comments/tree": {"data": _archive_tree(2)},
    })
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title", query="zebra",
    )))
    assert out["match_count"] == 0
    assert out["reddit_coverage"] == "thread"
    assert "the 2 comments retrieved" in out["note"]
    assert "were not searched" in out["note"]


def test_reddit_metadata_only_query_does_not_claim_thread_search(monkeypatch, tool_fns):
    async def acquire(url):
        return _oembed_fetched(title="Oembed title")

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title", query="body phrase",
    )))
    assert out["match_count"] == 0
    assert out["reddit_coverage"] == "metadata_only"
    assert out["reddit_source"] == "oembed"
    assert "searched only the post's oEmbed metadata" in out["note"]
    assert "does not mean the thread lacks that text" in out["note"]


def test_reddit_excerpt_query_scope_note(monkeypatch, tool_fns):
    async def acquire(url):
        return _oembed_fetched()

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    _enable_brave(monkeypatch, [{
        "url": "https://www.reddit.com/r/python/comments/abc/title/",
        "title": "t", "snippets": ["an excerpt about horses"],
    }])
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title", query="horses",
    )))
    assert out["match_count"] == 1
    assert out["reddit_coverage"] == "excerpts"
    assert "searched only the search-index excerpts" in out["note"]


# --------------------------- Reddit archive freshness ---------------------------

_NOW = 1_800_000_000.0  # 2027-01-15T08:00:00Z


def _freshness_env(monkeypatch, patch_httpx, *, newest_post, newest_comment=None,
                   listing=None, global_status=200, clock=None):
    """Archive mock with a controllable global-newest record and clocks."""
    clock = clock if clock is not None else [0.0]
    monkeypatch.setattr(rd, "_utc_now", lambda: _NOW)
    monkeypatch.setattr(rd, "_freshness_clock", lambda: clock[0])
    state = {"newest_post": newest_post, "newest_comment": newest_comment,
             "global_status": global_status}

    def search(kind):
        def handler(request):
            params = dict(request.url.params)
            if params.get("fields") == "id,created_utc" and "subreddit" not in params \
                    and "author" not in params:
                if state["global_status"] != 200:
                    return rd.httpx.Response(state["global_status"], request=request)
                stamp = state[f"newest_{kind}"]
                return rd.httpx.Response(
                    200, json={"data": [{"id": "g", "created_utc": stamp}]},
                    request=request,
                )
            return rd.httpx.Response(200, json={"data": listing or []}, request=request)
        return handler

    requests = _enable_archive(monkeypatch, patch_httpx, {
        "/posts/search": search("post"),
        "/comments/search": search("comment"),
        "/posts/ids": {"data": []},
        "/comments/tree": {"data": []},
    }, forbid_acquire=False)

    async def acquire(url):
        return _oembed_fetched()

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    return requests, state, clock


def _global_checks(requests, kind="posts"):
    return [
        r for r in requests
        if r.url.path == f"/api/{kind}/search"
        and r.url.params.get("fields") == "id,created_utc"
    ]


def test_reddit_stale_archive_miss_warns_with_timestamp(monkeypatch, tool_fns, patch_httpx):
    stalled = _NOW - 3 * 86400
    _freshness_env(monkeypatch, patch_httpx, newest_post=stalled)
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title"
    )))
    assert out["reddit_coverage"] == "metadata_only"
    assert "not evidence the post was deleted" in out["note"]
    assert "2027-01-12T08:00:00Z" in out["note"]
    assert "about 3 days ago" in out["note"]
    assert "behind real time" in out["note"]


def test_reddit_stale_listing_warns_and_keeps_warning_on_cache_hit(
    monkeypatch, tool_fns, patch_httpx
):
    monkeypatch.setattr(rd, "_reddit_archive_cache", rd.TTLCache(300, 8))
    stalled = _NOW - 2 * 86400
    requests, _state, _clock = _freshness_env(
        monkeypatch, patch_httpx, newest_post=stalled,
        listing=[{"id": "p1", "title": "Old", "subreddit": "python",
                  "created_utc": stalled - 100}],
    )
    url = "https://www.reddit.com/r/python/new/"
    out = json.loads(run(tool_fns["fetch_page"](url=url)))
    assert out["reddit_coverage"] == "listing"
    assert "2027-01-13T08:00:00Z" in out["note"]
    assert "newer posts may be missing from this listing" in out["note"]
    before = len(requests)
    cached = json.loads(run(tool_fns["fetch_page"](url=url)))
    assert len(requests) == before  # cache hit: no network, not even a probe
    assert "newer posts may be missing from this listing" in cached["note"]


def test_reddit_quiet_subreddit_on_healthy_archive_has_no_warning(
    monkeypatch, tool_fns, patch_httpx
):
    requests, _state, _clock = _freshness_env(
        monkeypatch, patch_httpx, newest_post=_NOW - 30,
        listing=[{"id": "p1", "title": "Ancient", "subreddit": "quiet",
                  "created_utc": _NOW - 90 * 86400}],
    )
    out = json.loads(run(tool_fns["fetch_page"](url="https://www.reddit.com/r/quiet/")))
    assert len(_global_checks(requests)) == 1
    assert "behind real time" not in out["note"]


def test_reddit_fresh_listing_skips_freshness_probe(monkeypatch, tool_fns, patch_httpx):
    requests, _state, _clock = _freshness_env(
        monkeypatch, patch_httpx, newest_post=_NOW - 3 * 86400,
        listing=[{"id": "p1", "title": "New", "subreddit": "python",
                  "created_utc": _NOW - 600}],
    )
    out = json.loads(run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/")))
    assert _global_checks(requests) == []
    assert "behind real time" not in out["note"]


def test_reddit_failed_freshness_probe_is_unknown(monkeypatch, tool_fns, patch_httpx):
    requests, _state, _clock = _freshness_env(
        monkeypatch, patch_httpx, newest_post=None, global_status=503,
    )
    url = "https://www.reddit.com/r/python/comments/abc/title"
    out = json.loads(run(tool_fns["fetch_page"](url=url)))
    assert "not evidence the post was deleted" in out["note"]
    assert "behind real time" not in out["note"]
    # The unknown result is cached too: no re-probe within the check interval.
    run(tool_fns["fetch_page"](url=url))
    assert len(_global_checks(requests)) == 1


def test_reddit_freshness_probe_timeout_is_unknown(monkeypatch):
    monkeypatch.setattr(fp.cfg, "reddit_archive_api_url", _ARCHIVE)
    monkeypatch.setattr(fp.cfg, "reddit_archive_freshness_timeout_seconds", 0.01)

    async def slow(path, params):
        await rd.anyio.sleep(1)

    monkeypatch.setattr(rd, "_reddit_archive_get_once", slow)
    observation = run(rd._check_archive_freshness("posts"))
    assert observation is not None and observation.latest_utc is None
    assert not rd._archive_is_stale(observation)


def test_reddit_freshness_recovery_clears_warning(monkeypatch, tool_fns, patch_httpx):
    requests, state, clock = _freshness_env(
        monkeypatch, patch_httpx, newest_post=_NOW - 2 * 86400,
    )
    url = "https://www.reddit.com/r/python/comments/abc/title"
    assert "behind real time" in json.loads(run(tool_fns["fetch_page"](url=url)))["note"]
    state["newest_post"] = _NOW - 30
    # Within the interval the stale observation stands.
    clock[0] += 899
    assert "behind real time" in json.loads(run(tool_fns["fetch_page"](url=url)))["note"]
    clock[0] += 2
    out = json.loads(run(tool_fns["fetch_page"](url=url)))
    assert "behind real time" not in out["note"]
    assert len(_global_checks(requests)) == 2


def test_reddit_freshness_checks_are_coalesced(monkeypatch):
    monkeypatch.setattr(fp.cfg, "reddit_archive_api_url", _ARCHIVE)
    calls = []

    async def probe(path, params):
        calls.append(path)
        await rd.anyio.sleep(0.01)
        return "u", [{"id": "g", "created_utc": 123.0}]

    monkeypatch.setattr(rd, "_reddit_archive_get_once", probe)

    async def many():
        results = []

        async def one():
            results.append(await rd._check_archive_freshness("posts"))

        async with rd.anyio.create_task_group() as tg:
            for _ in range(5):
                tg.start_soon(one)
        return results

    results = run(many())
    assert calls == ["/posts/search"]
    assert {r.latest_utc for r in results} == {123.0}


def test_reddit_freshness_disabled_makes_no_probe(monkeypatch, tool_fns, patch_httpx):
    monkeypatch.setattr(fp.cfg, "reddit_archive_freshness_check_seconds", 0)
    requests, _state, _clock = _freshness_env(
        monkeypatch, patch_httpx, newest_post=_NOW - 9 * 86400,
    )
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title"
    )))
    assert _global_checks(requests) == []
    assert "behind real time" not in out["note"]


def test_reddit_archived_thread_uses_comment_freshness(monkeypatch, tool_fns, patch_httpx):
    """A served thread warns about missing newer comments only when a comment
    observation is already current; it never probes on its own."""
    monkeypatch.setattr(rd, "_utc_now", lambda: _NOW)
    monkeypatch.setattr(rd, "_freshness_clock", lambda: 0.0)
    requests = _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post()]},
        "/comments/tree": {"data": _archive_tree(1)},
    })
    url = "https://www.reddit.com/r/python/comments/abc/title"
    out = json.loads(run(tool_fns["fetch_page"](url=url)))
    assert out["reddit_coverage"] == "thread"
    assert "behind real time" not in out["note"]
    assert {r.url.path for r in requests} == {"/api/posts/ids", "/api/comments/tree"}
    monkeypatch.setattr(
        rd, "_archive_freshness",
        {(_ARCHIVE, "comments"): rd._FreshnessObservation(0.0, _NOW - 86400)},
    )
    out = json.loads(run(tool_fns["fetch_page"](url=url)))
    assert "newer comments may be missing from this thread" in out["note"]
    assert "2027-01-14T08:00:00Z" in out["note"]


def test_reddit_live_fresh_listing_clears_contradicted_stale_observation(
    monkeypatch, tool_fns, patch_httpx
):
    """A live listing item newer than the cached stale observation clears it
    rather than emitting a self-contradictory lag warning."""
    listing_items: list[dict] = []
    requests, _state, _clock = _freshness_env(
        monkeypatch, patch_httpx, newest_post=_NOW - 3 * 86400,
        listing=listing_items,
    )
    # Seed a stale observation via an archive miss.
    miss = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title"
    )))
    assert "behind real time" in miss["note"]
    assert len(_global_checks(requests)) == 1

    # Ingestion recovers and a live listing returns a post from 30s ago.
    listing_items.append({
        "id": "p2", "title": "Just posted", "subreddit": "python",
        "created_utc": _NOW - 30,
    })
    out = json.loads(run(tool_fns["fetch_page"](url="https://www.reddit.com/r/python/new/")))
    assert out["reddit_coverage"] == "listing"
    assert "behind real time" not in out["note"]
    assert len(_global_checks(requests)) == 1
    assert rd._current_archive_freshness("posts") is None


def test_reddit_live_fresh_comment_clears_contradicted_stale_observation(
    monkeypatch, tool_fns, patch_httpx
):
    monkeypatch.setattr(rd, "_utc_now", lambda: _NOW)
    monkeypatch.setattr(rd, "_freshness_clock", lambda: 0.0)
    monkeypatch.setattr(
        rd, "_archive_freshness",
        {(_ARCHIVE, "comments"): rd._FreshnessObservation(0.0, _NOW - 2 * 86400)},
    )
    tree = [{
        "kind": "t1",
        "data": {"author": "c0", "score": 1, "body": "fresh", "created_utc": _NOW - 60},
    }]
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": [_archive_post(created_utc=_NOW - 3600)]},
        "/comments/tree": {"data": tree},
    })
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title"
    )))
    assert "behind real time" not in out["note"]
    assert rd._current_archive_freshness("comments") is None


@pytest.mark.parametrize("bad_data", [None, "unexpected", [123]])
def test_reddit_malformed_archive_post_data_is_not_a_miss(
    monkeypatch, tool_fns, patch_httpx, bad_data
):
    requests = _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": {"data": bad_data},
        "/comments/tree": {"data": []},
    }, forbid_acquire=False)

    async def acquire(url):
        return _oembed_fetched()

    monkeypatch.setattr(rd, "_acquire_page", acquire)
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title"
    )))
    assert out["reddit_coverage"] == "metadata_only"
    assert "not evidence the post was deleted" not in out["note"]
    assert _global_checks(requests) == []


def test_reddit_query_scope_notes_for_unavailable_unknown_and_more_children(
    monkeypatch, tool_fns, patch_httpx
):
    stage = {"mode": "unavailable"}

    def post_handler(request):
        post = (
            _archive_post()
            if stage["mode"] == "unavailable"
            else _archive_post(num_comments=0, _meta=None)
        )
        return rd.httpx.Response(200, json={"data": [post]}, request=request)

    def tree_handler(request):
        if stage["mode"] == "unavailable":
            return rd.httpx.Response(503, request=request)
        return rd.httpx.Response(200, json={"data": _archive_tree(1)}, request=request)

    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/ids": post_handler,
        "/comments/tree": tree_handler,
    })

    # 1. Comment tree failed: comments_unavailable -> says only the post was searched.
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title", query="zebra",
    )))
    assert "searched only the post; comments could not be retrieved" in out["note"]

    # 2. First-ingest snapshot (comments_incomplete is None): warns completeness is unknown.
    stage["mode"] = "unknown"
    out = json.loads(run(tool_fns["fetch_page"](
        url="https://www.reddit.com/r/python/comments/abc/title", query="zebra",
    )))
    assert "the 1 comment retrieved" in out["note"]
    assert "unarchived comments is unknown" in out["note"]

    # 3. OAuth thread with more_children even without num_comments.
    acquisition = rd.RedditAcquisition(
        {}, {"post": {"title": "T"}, "comments": [], "comments_returned": 0, "more_children": 5},
        "oauth", ["OAuth JSON succeeded"],
    )
    notes = rd.reddit_notes(acquisition, query=True)
    assert any("were not searched" in n for n in notes)


def test_reddit_describe_lag_singular_and_plural():
    assert rd._describe_lag(1800) == "about 1 hour"
    assert rd._describe_lag(3600) == "about 1 hour"
    assert rd._describe_lag(7200) == "about 2 hours"
    assert rd._describe_lag(48 * 3600) == "about 2 days"


def test_reddit_partial_user_overview_skips_stale_note_for_failed_kind(
    monkeypatch, tool_fns, patch_httpx
):
    monkeypatch.setattr(rd, "_utc_now", lambda: _NOW)
    monkeypatch.setattr(rd, "_freshness_clock", lambda: 0.0)
    monkeypatch.setattr(
        rd, "_archive_freshness",
        {(_ARCHIVE, "comments"): rd._FreshnessObservation(0.0, _NOW - 2 * 86400)},
    )
    _enable_archive(monkeypatch, patch_httpx, {
        "/posts/search": {"data": [
            {"id": "p1", "title": "Fresh post", "subreddit": "python",
             "created_utc": _NOW - 60},
        ]},
        "/comments/search": lambda r: rd.httpx.Response(503, request=r),
    })
    out = json.loads(run(tool_fns["fetch_page"](url="https://www.reddit.com/user/someone/")))
    assert out["reddit_coverage"] == "listing"
    assert "comments" in json.loads(out["content"])["unavailable"]
    assert "newer comments may be missing" not in out["note"]
