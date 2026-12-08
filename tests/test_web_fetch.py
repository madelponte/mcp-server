"""Tests for tools/web_fetch.py — transport, Tika routing, SSRF guard."""

import json
import socket

import httpx
import pytest

import tools.web_fetch as web_fetch
from tools.cache import TTLCache
from tools.web_fetch import (
    _chromium_network_error_code,
    _is_image_resource,
    _is_tika_document,
    _sniff_document_bytes,
    _decode_body,
    _parse_allowlist,
    _ip_of,
    _addr_is_blocked,
    _assert_url_allowed,
    BrowserRenderError,
    DownloadTooLargeError,
    SSRFError,
)
from conftest import run


# --------------------------- browser navigation errors ---------------------------

def test_chromium_navigation_error_is_detected():
    html = """
    <html><body>
      <div id="main-frame-error" class="interstitial-wrapper">
        <h1>This site can\u2019t be reached</h1>
        <div class="error-code">ERR_HTTP2_PROTOCOL_ERROR</div>
      </div>
    </body></html>
    """
    assert _chromium_network_error_code(html) == "ERR_HTTP2_PROTOCOL_ERROR"


def test_page_discussing_chromium_error_is_not_misclassified():
    html = (
        "<html><article><h1>How to fix ERR_HTTP2_PROTOCOL_ERROR</h1>"
        "<p>This troubleshooting article explains several possible causes.</p>"
        "</article></html>"
    )
    assert _chromium_network_error_code(html) is None


# --------------------------- Tika document detection ---------------------------

@pytest.mark.parametrize(
    "ctype,url",
    [
        ("application/pdf", "https://e.com/x"),
        ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", "https://e.com/x"),
        ("application/vnd.oasis.opendocument.text", "https://e.com/x"),
        ("application/epub+zip", "https://e.com/x"),
        ("application/octet-stream", "https://e.com/report.pdf"),  # extension fallback
        ("", "https://e.com/sheet.xlsx"),
    ],
)
def test_is_tika_document_true(ctype, url):
    assert _is_tika_document(ctype, url) is True


@pytest.mark.parametrize(
    "ctype,url",
    [
        ("text/html", "https://e.com/page"),
        ("application/json", "https://e.com/api"),
        ("text/plain", "https://e.com/file.txt"),
    ],
)
def test_is_tika_document_false(ctype, url):
    assert _is_tika_document(ctype, url) is False


# --------------------------- image resource detection ---------------------------

@pytest.mark.parametrize(
    ("ctype", "url", "body"),
    [
        ("image/png", "https://e.com/download", None),
        ("application/octet-stream", "https://e.com/photo.jpg", None),
        ("application/octet-stream", "https://e.com/download", b"\x89PNG\r\n\x1a\nrest"),
        ("image/svg+xml", "https://e.com/vector", b"<svg></svg>"),
    ],
)
def test_is_image_resource_true(ctype, url, body):
    assert _is_image_resource(ctype, url, body) is True


def test_generic_xml_is_not_mistaken_for_image():
    body = b'<?xml version="1.0"?><feed><title>News</title></feed>'
    assert _is_image_resource("application/octet-stream", "https://e.com/feed", body) is False


def test_non_image_content_type_wins_over_image_extension_without_magic():
    assert _is_image_resource(
        "application/json", "https://e.com/photo.jpg", b'{"error":"not an image"}'
    ) is False


# --------------------------- magic-byte document sniffing ---------------------------

def test_sniff_pdf_magic():
    assert _sniff_document_bytes(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3 rest") is True


def test_sniff_rtf_magic():
    assert _sniff_document_bytes(rb"{\rtf1\ansi hello}") is True


def test_sniff_ole2_legacy_office():
    assert _sniff_document_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 32) is True


def test_sniff_ooxml_zip_is_document():
    # A ZIP whose entries name an OOXML part (word/) is a docx, not a bare archive.
    body = b"PK\x03\x04" + b"\x00" * 20 + b"[Content_Types].xml word/document.xml"
    assert _sniff_document_bytes(body) is True


def test_sniff_epub_zip_is_document():
    body = b"PK\x03\x04" + b"\x00" * 20 + b"mimetypeapplication/epub+zip"
    assert _sniff_document_bytes(body) is True


def test_sniff_plain_zip_is_not_document():
    # A generic ZIP with no Office/ODF/EPUB marker must NOT be routed to Tika.
    body = b"PK\x03\x04" + b"\x00" * 20 + b"notes.txt photos/cat.png"
    assert _sniff_document_bytes(body) is False


def test_sniff_html_is_not_document():
    assert _sniff_document_bytes(b"<!doctype html><html><body>hi</body></html>") is False


def test_sniff_empty_or_none():
    assert _sniff_document_bytes(b"") is False
    assert _sniff_document_bytes(None) is False


# --------------------------- charset-aware decoding ---------------------------

def test_decode_uses_content_type_charset():
    body = "Привет мир".encode("windows-1251")
    assert _decode_body(body, "text/html; charset=windows-1251") == "Привет мир"


def test_decode_uses_meta_charset_when_header_silent():
    body = (
        b"<html><head><meta charset='shift_jis'></head><body>"
        + "こんにちは".encode("shift_jis")
        + b"</body></html>"
    )
    assert "こんにちは" in _decode_body(body, "text/html")


def test_decode_detects_when_undeclared():
    # No header charset, no <meta>: detection (UnicodeDammit) should still avoid
    # the all-replacement-glyph garble a blind UTF-8 decode produces.
    body = "café résumé".encode("windows-1252")
    out = _decode_body(body, "text/html")
    assert "�" not in out
    assert "caf" in out and "sum" in out


def test_decode_plain_utf8_roundtrips():
    assert _decode_body("héllo".encode("utf-8"), "text/html; charset=utf-8") == "héllo"


def test_decode_bogus_charset_falls_back_to_utf8():
    # An unknown/garbage charset name must not raise; UTF-8 bytes still decode.
    assert _decode_body("hi".encode("utf-8"), "text/html; charset=totally-bogus") == "hi"


def test_decode_empty_body():
    assert _decode_body(b"", "text/html") == ""


def test_direct_resource_probe_identifies_octet_stream_html(monkeypatch, patch_httpx):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=b"<!doctype html><html><body>Page</body></html>",
            headers={"content-type": "application/octet-stream"},
        )

    patch_httpx(handler)
    status, _headers, body, ctype, is_html, final_url = run(
        web_fetch._direct_resource_fetch(
            "https://example.com/generic", 5, "t", False
        )
    )
    assert status == 200
    assert body == b""
    assert ctype == "text/html"
    assert is_html is True
    assert final_url == "https://example.com/generic"


def test_direct_resource_probe_keeps_json(monkeypatch, patch_httpx):
    patch_httpx(lambda request: httpx.Response(
        200, content=b'{"ok":true}', headers={"content-type": "application/octet-stream"}
    ))
    _status, _headers, body, ctype, is_html, final_url = run(
        web_fetch._direct_resource_fetch(
            "https://example.com/api", 5, "t", False
        )
    )
    assert body == b'{"ok":true}'
    assert ctype == "application/json"
    assert is_html is False
    assert final_url == "https://example.com/api"


def test_direct_resource_probe_keeps_binary(monkeypatch, patch_httpx):
    png = b"\x89PNG\r\n\x1a\nimage"
    patch_httpx(lambda request: httpx.Response(
        200, content=png, headers={"content-type": "image/png"}
    ))
    _status, _headers, body, ctype, is_html, final_url = run(
        web_fetch._direct_resource_fetch(
            "https://example.com/image.png", 5, "t", False
        )
    )
    assert body == png
    assert ctype == "image/png"
    assert is_html is False
    assert final_url == "https://example.com/image.png"


# --------------------------- download size cap ---------------------------

def test_download_cap_aborts_oversized_body(patch_httpx):
    """A body past max_bytes raises DownloadTooLargeError instead of buffering it."""
    big = b"x" * 5000

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=big, headers={"content-type": "text/plain"})

    patch_httpx(handler)
    with pytest.raises(DownloadTooLargeError):
        run(
            web_fetch._httpx_fetch(
                "https://example.com/big", timeout=5, user_agent="t",
                verify_ssl=False, max_bytes=1000,
            )
        )


def test_download_cap_allows_within_limit(patch_httpx):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"small", headers={"content-type": "text/plain"})

    patch_httpx(handler)
    status, _headers, body, ctype, _final_url = run(
        web_fetch._httpx_fetch(
            "https://example.com/ok", timeout=5, user_agent="t",
            verify_ssl=False, max_bytes=1000,
        )
    )
    assert status == 200 and body == b"small"


def test_download_cap_zero_is_unbounded(patch_httpx):
    big = b"y" * 100000

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=big, headers={"content-type": "text/plain"})

    patch_httpx(handler)
    _status, _headers, body, _ctype, _final_url = run(
        web_fetch._httpx_fetch(
            "https://example.com/big", timeout=5, user_agent="t",
            verify_ssl=False, max_bytes=0,
        )
    )
    assert len(body) == 100000


def test_flaresolverr_rendered_body_obeys_download_cap(patch_httpx):
    payload = {
        "status": "ok",
        "solution": {"status": 200, "headers": {}, "response": "x" * 100},
    }
    patch_httpx(lambda request: httpx.Response(200, content=json.dumps(payload).encode()))
    with pytest.raises(DownloadTooLargeError):
        run(
            web_fetch._flaresolverr_fetch(
                "https://example.com",
                "http://flaresolverr:8191",
                max_timeout_ms=1000,
                http_timeout=5,
                max_bytes=10,
            )
        )


def test_flaresolverr_rejects_chromium_navigation_error(patch_httpx):
    """A FlareSolverr API success must not turn Chrome's error page into data."""
    browser_error_html = (
        '<html><body><div id="main-frame-error">'
        '<h1>This site can\u2019t be reached</h1>'
        '<div class="error-code">ERR_HTTP2_PROTOCOL_ERROR</div>'
        '</div></body></html>'
    )
    payload = {
        "status": "ok",
        "solution": {
            "status": 200,
            "headers": {"content-type": "text/html"},
            "response": browser_error_html,
        },
    }
    patch_httpx(lambda request: httpx.Response(200, content=json.dumps(payload).encode()))

    with pytest.raises(BrowserRenderError, match="ERR_HTTP2_PROTOCOL_ERROR"):
        run(
            web_fetch._flaresolverr_fetch(
                "https://example.com",
                "http://flaresolverr:8191",
                max_timeout_ms=1000,
                http_timeout=5,
            )
        )


def test_firecrawl_fetch_uses_v2_scrape_contract(patch_httpx):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers["authorization"]
        seen["payload"] = json.loads(request.content)
        payload = {
            "success": True,
            "data": {
                "html": "<html><body><article>Rendered content.</article></body></html>",
                "metadata": {
                    "statusCode": 200,
                    "contentType": "text/html; charset=utf-8",
                    "title": "Canonical page title",
                },
            },
        }
        return httpx.Response(200, json=payload)

    patch_httpx(handler)
    status, ctype, html, title, final_url = run(
        web_fetch._firecrawl_fetch(
            "https://example.com/page",
            api_url="https://api.firecrawl.dev/v2/scrape",
            api_key="fc-test",
            timeout_seconds=60,
            max_bytes=10000,
        )
    )
    assert seen["url"] == "https://api.firecrawl.dev/v2/scrape"
    assert seen["authorization"] == "Bearer fc-test"
    assert seen["payload"] == {
        "url": "https://example.com/page",
        "formats": ["html"],
        "onlyMainContent": False,
        "timeout": 60000,
    }
    assert status == 200
    assert ctype == "text/html; charset=utf-8"
    assert "Rendered content." in html
    assert title == "Canonical page title"
    assert final_url == "https://example.com/page"


def test_firecrawl_fetch_can_request_markdown_for_document(patch_httpx):
    seen = {}

    def handler(request: httpx.Request):
        seen["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {
                    "markdown": "Extracted protected PDF text.",
                    "metadata": {"statusCode": 200, "title": "Report"},
                },
            },
        )

    patch_httpx(handler)
    status, ctype, text, title, final_url = run(
        web_fetch._firecrawl_fetch(
            "https://example.com/report.pdf",
            api_url="https://api.firecrawl.dev/v2/scrape",
            api_key="fc-test",
            timeout_seconds=60,
            output_format="markdown",
        )
    )
    assert seen["payload"]["formats"] == ["markdown"]
    assert status == 200
    assert ctype == "text/markdown"
    assert text == "Extracted protected PDF text."
    assert title == "Report"
    assert final_url == "https://example.com/report.pdf"


def test_firecrawl_fetch_surfaces_api_error(patch_httpx):
    patch_httpx(
        lambda request: httpx.Response(
            429, json={"success": False, "error": "Request rate limit exceeded."}
        )
    )
    with pytest.raises(RuntimeError, match="HTTP 429"):
        run(
            web_fetch._firecrawl_fetch(
                "https://example.com/page",
                api_url="https://api.firecrawl.dev/v2/scrape",
                api_key="fc-test",
                timeout_seconds=60,
            )
        )


def test_firecrawl_rendered_body_obeys_download_cap(patch_httpx):
    payload = {
        "success": True,
        "data": {"html": "x" * 100, "metadata": {"statusCode": 200}},
    }
    patch_httpx(lambda request: httpx.Response(200, json=payload))
    with pytest.raises(DownloadTooLargeError):
        run(
            web_fetch._firecrawl_fetch(
                "https://example.com/page",
                api_url="https://api.firecrawl.dev/v2/scrape",
                api_key="fc-test",
                timeout_seconds=60,
                max_bytes=10,
            )
        )


def test_tika_output_obeys_download_cap(monkeypatch):
    class Response:
        status_code = 200
        encoding = "utf-8"

        def raise_for_status(self):
            return None

        def iter_bytes(self):
            yield b"1234"
            yield b"5678"

    class Stream:
        def __enter__(self):
            return Response()

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(web_fetch.httpx, "stream", lambda *args, **kwargs: Stream())
    with pytest.raises(DownloadTooLargeError):
        web_fetch._tika_extract(
            b"%PDF",
            "http://tika:9998",
            max_output_bytes=5,
        )


def test_page_cache_skips_oversized_entry(monkeypatch):
    cache = TTLCache(60, 8)
    monkeypatch.setattr(web_fetch, "_page_cache", cache)
    monkeypatch.setattr(web_fetch.cfg, "cache_max_item_bytes", 5)
    web_fetch._cache_page(
        "https://example.com/large",
        {"text": "123456", "bytes": None},
    )
    assert cache.get("https://example.com/large") is None


def test_page_cache_keeps_entry_within_item_limit(monkeypatch):
    cache = TTLCache(60, 8)
    monkeypatch.setattr(web_fetch, "_page_cache", cache)
    monkeypatch.setattr(web_fetch.cfg, "cache_max_item_bytes", 6)
    fetched = {"text": "123456", "bytes": None}
    web_fetch._cache_page("https://example.com/small", fetched)
    assert cache.get("https://example.com/small") is fetched


# --------------------------- allowlist parsing ---------------------------

def test_parse_allowlist_separates_hosts_and_nets():
    _parse_allowlist.cache_clear()
    hosts, nets = _parse_allowlist("localhost, 10.0.0.0/8 example.com 192.168.1.5")
    assert "localhost" in hosts
    assert "example.com" in hosts
    assert len(nets) == 2  # the CIDR and the bare IP both parse as networks


def test_parse_allowlist_empty():
    _parse_allowlist.cache_clear()
    hosts, nets = _parse_allowlist("")
    assert hosts == frozenset()
    assert nets == ()


# --------------------------- IP parsing ---------------------------

def test_ip_of_ipv4():
    ip = _ip_of("8.8.8.8")
    assert str(ip) == "8.8.8.8"


def test_ip_of_unwraps_ipv4_mapped_ipv6():
    ip = _ip_of("::ffff:169.254.169.254")
    assert str(ip) == "169.254.169.254"


def test_ip_of_unwraps_nat64_well_known_prefix():
    assert str(_ip_of("64:ff9b::169.254.169.254")) == "169.254.169.254"
    assert str(_ip_of("64:ff9b::8.8.8.8")) == "8.8.8.8"


def test_ip_of_strips_scope_id():
    ip = _ip_of("fe80::1%eth0")
    assert ip is not None


def test_ip_of_invalid_returns_none():
    assert _ip_of("not-an-ip") is None


# --------------------------- addr blocking ---------------------------

def test_public_ip_not_blocked():
    assert _addr_is_blocked("8.8.8.8") is False


def test_private_ip_blocked():
    assert _addr_is_blocked("192.168.1.1") is True


def test_loopback_blocked():
    assert _addr_is_blocked("127.0.0.1") is True


def test_metadata_ip_blocked():
    assert _addr_is_blocked("169.254.169.254") is True


def test_unparseable_addr_blocked():
    assert _addr_is_blocked("garbage") is True


def test_allowlisted_net_not_blocked():
    import ipaddress

    net = ipaddress.ip_network("10.0.0.0/8")
    assert _addr_is_blocked("10.1.2.3", (net,)) is False
    assert _addr_is_blocked("64:ff9b::10.1.2.3", (net,)) is False


def test_nat64_ipv4_compatible_and_multicast_blocked():
    # NAT64-embedded private/metadata IPv4 must be blocked, while NAT64-embedded
    # public IPv4 remains reachable on DNS64/NAT64 networks.
    assert _addr_is_blocked("64:ff9b::169.254.169.254") is True
    assert _addr_is_blocked("64:ff9b::10.0.0.1") is True
    assert _addr_is_blocked("64:ff9b::8.8.8.8") is False
    # Deprecated IPv4-compatible IPv6 (reserved) must be blocked.
    assert _addr_is_blocked("::127.0.0.1") is True
    assert _addr_is_blocked("::169.254.169.254") is True
    # IPv4 and IPv6 multicast must be blocked.
    assert _addr_is_blocked("224.0.0.1") is True
    assert _addr_is_blocked("239.255.255.250") is True
    assert _addr_is_blocked("ff02::1") is True
    assert _addr_is_blocked("ff0e::1") is True
    # Global unicast IPv6 remains allowed.
    assert _addr_is_blocked("2606:4700:4700::1111") is False


# --------------------------- _assert_url_allowed (async) ---------------------------

def _clear_allowlist(monkeypatch, value=""):
    _parse_allowlist.cache_clear()
    monkeypatch.setattr(web_fetch.cfg, "ssrf_allowlist", value)


def test_assert_url_rejects_non_http(monkeypatch):
    _clear_allowlist(monkeypatch)
    with pytest.raises(SSRFError):
        run(_assert_url_allowed("ftp://example.com/x"))


def test_assert_url_rejects_no_host(monkeypatch):
    _clear_allowlist(monkeypatch)
    with pytest.raises(SSRFError):
        run(_assert_url_allowed("http:///nohost"))


@pytest.mark.parametrize(
    "url",
    [
        r"http://169.254.169.254\@example.com/",
        r"http://169.254.169.254\latest\meta-data\@example.com/",
        r"https://example.com\path",
        "http://169.254.169.254\t@example.com/",
        "http://169.254.169.254\n@example.com/",
        "https://example.com/a\r\nb",
        "http://169.254.169.254 @example.com/",
        "http://user@169.254.169.254@example.com/",
        "http://[::1/",
        "http://example.com:99999/",
    ],
)
def test_assert_url_rejects_ambiguous_or_malformed_authority(monkeypatch, url):
    _clear_allowlist(monkeypatch)
    monkeypatch.setattr(
        web_fetch.socket, "getaddrinfo",
        lambda host, port: [(socket.AF_INET, None, None, "", ("93.184.216.34", 0))],
    )
    with pytest.raises(SSRFError):
        run(_assert_url_allowed(url))


def test_assert_url_allows_backslash_in_query(monkeypatch):
    _clear_allowlist(monkeypatch)
    monkeypatch.setattr(
        web_fetch.socket, "getaddrinfo",
        lambda host, port: [(socket.AF_INET, None, None, "", ("93.184.216.34", 0))],
    )
    run(_assert_url_allowed(r"https://example.com/search?q=a\b"))


def test_assert_url_allows_public_host(monkeypatch):
    _clear_allowlist(monkeypatch)
    # Resolve to a public address.
    monkeypatch.setattr(
        web_fetch.socket, "getaddrinfo",
        lambda host, port: [(socket.AF_INET, None, None, "", ("93.184.216.34", 0))],
    )
    # Should not raise.
    run(_assert_url_allowed("https://example.com/page"))


def test_assert_url_blocks_private_resolution(monkeypatch):
    _clear_allowlist(monkeypatch)
    monkeypatch.setattr(
        web_fetch.socket, "getaddrinfo",
        lambda host, port: [(socket.AF_INET, None, None, "", ("192.168.0.10", 0))],
    )
    with pytest.raises(SSRFError):
        run(_assert_url_allowed("https://intranet.example.com/secret"))


def test_assert_url_blocks_metadata_endpoint(monkeypatch):
    _clear_allowlist(monkeypatch)
    monkeypatch.setattr(
        web_fetch.socket, "getaddrinfo",
        lambda host, port: [(socket.AF_INET, None, None, "", ("169.254.169.254", 0))],
    )
    with pytest.raises(SSRFError):
        run(_assert_url_allowed("http://metadata.internal/latest"))


def test_assert_url_allowlisted_host_bypasses_resolution(monkeypatch):
    _clear_allowlist(monkeypatch, "internal.example.com")

    def _boom(*a, **k):
        raise AssertionError("getaddrinfo should not be called for an allowlisted host")

    monkeypatch.setattr(web_fetch.socket, "getaddrinfo", _boom)
    run(_assert_url_allowed("https://internal.example.com/x"))


def test_assert_url_unresolvable_host_raises(monkeypatch):
    _clear_allowlist(monkeypatch)

    def _fail(*a, **k):
        raise socket.gaierror("no such host")

    monkeypatch.setattr(web_fetch.socket, "getaddrinfo", _fail)
    with pytest.raises(SSRFError):
        run(_assert_url_allowed("https://nonexistent.invalid/x"))


def test_assert_url_empty_resolution_raises(monkeypatch):
    _clear_allowlist(monkeypatch)
    monkeypatch.setattr(web_fetch.socket, "getaddrinfo", lambda host, port: [])
    with pytest.raises(SSRFError):
        run(_assert_url_allowed("https://empty-resolution.invalid/x"))


# --------------------------- redirect SSRF re-validation ---------------------------

def test_httpx_fetch_revalidates_redirect_target(monkeypatch, patch_httpx):
    """A redirect to a private host must be refused mid-fetch."""
    _clear_allowlist(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": "http://169.254.169.254/"})
        return httpx.Response(200, text="should not reach here")

    patch_httpx(handler)
    with pytest.raises(SSRFError):
        run(
            web_fetch._httpx_fetch(
                "https://example.com/start", timeout=5, user_agent="t", verify_ssl=False
            )
        )


def test_flaresolverr_discards_body_when_final_url_is_private(monkeypatch, patch_httpx):
    """FlareSolverr follows redirects internally; a private final URL must not
    be returned as page content even though the sidecar already fetched it."""
    _clear_allowlist(monkeypatch)
    payload = {
        "status": "ok",
        "solution": {
            "url": "http://127.0.0.1/secret",
            "status": 200,
            "headers": {},
            "response": "internal secret body",
        },
    }
    patch_httpx(lambda request: httpx.Response(200, content=json.dumps(payload).encode()))
    with pytest.raises(SSRFError):
        run(
            web_fetch._flaresolverr_fetch(
                "https://example.com",
                "http://flaresolverr:8191",
                max_timeout_ms=1000,
                http_timeout=5,
            )
        )


def test_firecrawl_discards_body_when_metadata_url_is_private(monkeypatch, patch_httpx):
    _clear_allowlist(monkeypatch)
    payload = {
        "success": True,
        "data": {
            "html": "<html><body>internal secret body</body></html>",
            "metadata": {
                "statusCode": 200,
                "url": "http://169.254.169.254/latest/meta-data",
                "sourceURL": "https://example.com/page",
            },
        },
    }
    patch_httpx(lambda request: httpx.Response(200, json=payload))
    with pytest.raises(SSRFError):
        run(
            web_fetch._firecrawl_fetch(
                "https://example.com/page",
                api_url="https://api.firecrawl.dev/v2/scrape",
                api_key="fc-test",
                timeout_seconds=60,
                max_bytes=10000,
            )
        )


def test_assert_peer_allowed_blocks_private_connect(monkeypatch):
    """httpcore streams expose the connected peer via 'server_addr', not 'peername'."""
    _clear_allowlist(monkeypatch)

    class _HttpcoreStream:
        def get_extra_info(self, name):
            if name == "server_addr":
                return ("169.254.169.254", 80)
            return None

    class _Resp:
        extensions = {"network_stream": _HttpcoreStream()}

    with pytest.raises(SSRFError, match="connected to non-public"):
        web_fetch._assert_peer_allowed("https://example.com/page", _Resp())


def test_assert_peer_allowed_blocks_private_connect_via_anyio_stream(monkeypatch):
    """Verify against httpcore's real AnyIOStream.get_extra_info key contract."""
    import anyio.abc
    from httpcore._backends.anyio import AnyIOStream

    _clear_allowlist(monkeypatch)

    class _FakeAnyioSocketStream:
        def extra(self, attribute, default=None):
            if attribute is anyio.abc.SocketAttribute.remote_address:
                return ("169.254.169.254", 80)
            return default

    class _Resp:
        extensions = {"network_stream": AnyIOStream(_FakeAnyioSocketStream())}

    with pytest.raises(SSRFError, match="connected to non-public"):
        web_fetch._assert_peer_allowed("https://example.com/page", _Resp())


def test_assert_peer_allowed_falls_back_to_peername(monkeypatch):
    _clear_allowlist(monkeypatch)

    class _LegacyStream:
        def get_extra_info(self, name):
            if name == "peername":
                return ("127.0.0.1", 8080)
            return None

    class _Resp:
        extensions = {"network_stream": _LegacyStream()}

    with pytest.raises(SSRFError, match="connected to non-public"):
        web_fetch._assert_peer_allowed("https://example.com/page", _Resp())


def test_assert_peer_allowed_allows_public_connect(monkeypatch):
    _clear_allowlist(monkeypatch)

    class _HttpcoreStream:
        def get_extra_info(self, name):
            if name == "server_addr":
                return ("93.184.216.34", 443)
            return None

    class _Resp:
        extensions = {"network_stream": _HttpcoreStream()}

    web_fetch._assert_peer_allowed("https://example.com/page", _Resp())


def test_assert_peer_allowed_skips_missing_peer(monkeypatch):
    _clear_allowlist(monkeypatch)

    class _Resp:
        extensions = {}

    web_fetch._assert_peer_allowed("https://example.com/page", _Resp())


def test_capacity_limiter_reuses_until_total_changes():
    first = web_fetch._capacity_limiter("direct", 2)
    second = web_fetch._capacity_limiter("direct", 2)
    assert first is second
    third = web_fetch._capacity_limiter("direct", 3)
    assert third is not first
    assert third.total_tokens == 3


# --------------------------- bounded decompression (#4) ---------------------------

class _AsyncRawStream(httpx.AsyncByteStream):
    """Stream raw wire bytes through httpx without eager Response.__init__ decoding."""

    def __init__(self, data: bytes, chunk_size: int = 65536) -> None:
        self._data = data
        self._chunk_size = chunk_size

    async def __aiter__(self):
        for i in range(0, len(self._data), self._chunk_size):
            yield self._data[i : i + self._chunk_size]


class _SyncRawStream(httpx.SyncByteStream):
    def __init__(self, data: bytes, chunk_size: int = 65536) -> None:
        self._data = data
        self._chunk_size = chunk_size

    def __iter__(self):
        for i in range(0, len(self._data), self._chunk_size):
            yield self._data[i : i + self._chunk_size]


@pytest.mark.parametrize("kind", ["gzip_multi", "deflate_zlib", "deflate_raw", "br", "zstd_multi"])
def test_httpx_fetch_decodes_all_supported_content_encodings(patch_httpx, kind):
    import gzip
    import zlib
    import brotli
    import zstandard

    payload = b"hello bounded decompression world! " * 10
    if kind == "gzip_multi":
        enc = "gzip"
        compressed = gzip.compress(b"hello ") + gzip.compress(b"world!")
        want = b"hello world!"
    elif kind == "deflate_zlib":
        enc = "deflate"
        compressed = zlib.compress(payload)
        want = payload
    elif kind == "deflate_raw":
        enc = "deflate"
        raw_deflate = zlib.compressobj(wbits=-zlib.MAX_WBITS)
        compressed = raw_deflate.compress(payload) + raw_deflate.flush()
        want = payload
    elif kind == "br":
        enc = "br"
        compressed = brotli.compress(payload)
        want = payload
    else:
        enc = "zstd"
        compressed = (
            zstandard.ZstdCompressor().compress(b"hello ")
            + zstandard.ZstdCompressor().compress(b"world!")
        )
        want = b"hello world!"

    patch_httpx(
        lambda request: httpx.Response(
            200,
            stream=_AsyncRawStream(compressed, chunk_size=13),
            headers={"Content-Encoding": enc, "Content-Type": "text/plain"},
        )
    )
    status, _hdrs, body, _ctype, _final_url = run(
        web_fetch._httpx_fetch(
            "https://example.com/compressed",
            timeout=5,
            user_agent="t",
            verify_ssl=False,
            max_bytes=4096,
        )
    )
    assert status == 200
    assert body == want


@pytest.mark.parametrize("encoding", ["gzip", "deflate", "br", "zstd"])
def test_httpx_fetch_blocks_decompression_bombs(patch_httpx, encoding):
    """A small compressed payload expanding past max_bytes aborts incrementally."""
    import gzip
    import zlib
    import brotli
    import zstandard

    raw = b"A" * (10 * 1024 * 1024)  # 10 MiB
    if encoding == "gzip":
        compressed = gzip.compress(raw)
    elif encoding == "deflate":
        compressed = zlib.compress(raw)
    elif encoding == "br":
        compressed = brotli.compress(raw)
    else:
        compressed = zstandard.ZstdCompressor().compress(raw)
    # Sanity check: the wire payload itself is far smaller than max_bytes.
    assert len(compressed) < 65536

    patch_httpx(
        lambda request: httpx.Response(
            200,
            stream=_AsyncRawStream(compressed),
            headers={"Content-Encoding": encoding, "Content-Type": "text/plain"},
        )
    )
    with pytest.raises(DownloadTooLargeError):
        run(
            web_fetch._httpx_fetch(
                "https://example.com/bomb",
                timeout=5,
                user_agent="t",
                verify_ssl=False,
                max_bytes=4096,
            )
        )


def test_httpx_fetch_rejects_stacked_content_encoding(patch_httpx):
    import gzip

    doubly = gzip.compress(gzip.compress(b"nested"))
    patch_httpx(
        lambda request: httpx.Response(
            200,
            stream=_AsyncRawStream(doubly),
            headers={"Content-Encoding": "gzip, gzip", "Content-Type": "text/plain"},
        )
    )
    with pytest.raises(httpx.DecodingError, match="stacked"):
        run(
            web_fetch._httpx_fetch(
                "https://example.com/stacked",
                timeout=5,
                user_agent="t",
                verify_ssl=False,
                max_bytes=4096,
            )
        )


def test_direct_resource_fetch_blocks_zstd_bomb_during_sniff(patch_httpx):
    import zstandard

    compressed = zstandard.ZstdCompressor().compress(b"A" * (10 * 1024 * 1024))
    patch_httpx(
        lambda request: httpx.Response(
            200,
            stream=_AsyncRawStream(compressed),
            headers={
                "Content-Encoding": "zstd",
                "Content-Type": "application/octet-stream",
            },
        )
    )
    with pytest.raises(DownloadTooLargeError):
        run(
            web_fetch._direct_resource_fetch(
                "https://example.com/blob",
                timeout=5,
                user_agent="t",
                verify_ssl=False,
                max_bytes=4096,
            )
        )


def test_tika_blocks_gzip_decompression_bomb(monkeypatch):
    import gzip
    from contextlib import contextmanager

    compressed = gzip.compress(b"A" * (10 * 1024 * 1024))

    @contextmanager
    def stream(method, url, **kwargs):
        transport = httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                stream=_SyncRawStream(compressed),
                headers={"Content-Encoding": "gzip", "Content-Type": "application/json"},
            )
        )
        with httpx.Client(transport=transport) as client:
            with client.stream(method, url, **kwargs) as resp:
                yield resp

    monkeypatch.setattr(web_fetch.httpx, "stream", stream)
    with pytest.raises(DownloadTooLargeError):
        web_fetch._tika_extract(b"%PDF", "http://tika:9998", max_output_bytes=4096)


def test_pooled_fetch_client_does_not_persist_cookies(patch_httpx):
    """#15: Cookies set by one response must never be sent on later fetches."""
    seen_cookies = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_cookies.append(request.headers.get("cookie"))
        return httpx.Response(
            200,
            content=b"ok",
            headers={
                "Content-Type": "text/plain",
                "Set-Cookie": "session=secret-token; Path=/",
            },
        )

    patch_httpx(handler)

    async def scenario():
        await web_fetch._httpx_fetch("https://example.com/a", 5, "t", False)
        await web_fetch._httpx_fetch("https://example.com/b", 5, "t", False)
        return len(web_fetch._fetch_client(False).cookies)

    cookie_count = run(scenario())
    assert seen_cookies == [None, None]
    assert cookie_count == 0


def test_assert_fetched_url_allowed_blocks_protocol_relative_private_host(monkeypatch):
    """#16: Protocol-relative URLs with a host authority must still be SSRF-checked."""
    _clear_allowlist(monkeypatch)
    with pytest.raises(SSRFError):
        run(web_fetch._assert_fetched_url_allowed("//169.254.169.254/latest/meta-data/"))
    with pytest.raises(SSRFError):
        run(web_fetch._assert_fetched_url_allowed("\\\\169.254.169.254\\secret"))
    # Path-relative URLs with no host authority remain ignored.
    run(web_fetch._assert_fetched_url_allowed("/relative/path"))


def test_firecrawl_ignores_private_og_url_metadata(monkeypatch, patch_httpx):
    """#16: Page-authored <meta property='og:url'> pointing at localhost must not raise SSRFError."""
    _clear_allowlist(monkeypatch)
    monkeypatch.setattr(
        socket, "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))],
    )
    payload = {
        "success": True,
        "data": {
            "html": "<html><body><article><p>Public page.</p></article></body></html>",
            "metadata": {
                "statusCode": 200,
                "url": "https://example.com/final",
                "sourceURL": "https://example.com/start",
                "ogUrl": "http://localhost:3000/dev-preview",
            },
        },
    }
    patch_httpx(lambda req: httpx.Response(200, json=payload))
    status, _ctype, _html, _title, final_url = run(
        web_fetch._firecrawl_fetch(
            "https://example.com/start",
            api_url="https://api.firecrawl.dev/v2/scrape",
            api_key="fc-test",
            timeout_seconds=30,
        )
    )
    assert status == 200
    assert final_url == "https://example.com/final"


def test_sniff_textlike_handles_multibyte_utf8_split_at_4096():
    """#24: Valid JSON whose multi-byte UTF-8 char straddles byte 4096 must still sniff as JSON."""
    prefix = b'{"data":"' + (b"a" * (4095 - 9))
    # Place a 3-byte UTF-8 character ("€" = E2 82 AC) starting at index 4095.
    assert len(prefix) == 4095
    body = prefix + "€".encode("utf-8") + b'"}'
    assert web_fetch._sniff_textlike_ctype(body, "application/octet-stream") == "application/json"


def test_chromium_error_detector_ignores_troubleshooting_articles():
    """#24: Articles quoting 'This site can't be reached' + ERR_* are not Chrome errors."""
    article = (
        "<html><body><article><h1>How to fix This site can't be reached</h1>"
        "<p>If Chrome shows ERR_CONNECTION_REFUSED or ERR_HTTP2_PROTOCOL_ERROR, "
        "check your proxy and TLS settings.</p></article></body></html>"
    )
    assert _chromium_network_error_code(article) is None
    # Huge documents are skipped without raising or matching.
    huge = '<div id="main-frame-error">ERR_HTTP2_PROTOCOL_ERROR</div>' + ("x" * 300000)
    assert _chromium_network_error_code(huge) is None


def test_utf8_byte_size_exceeds_matches_exact_utf8_length():
    """#43: Fast UTF-8 size check matches exact len(text.encode('utf-8')) > limit."""
    samples = [
        ("", 0),
        ("a", 0),
        ("a" * 100, 100),
        ("a" * 101, 100),
        ("€" * 33, 99),
        ("€" * 34, 99),
        ("😀" * 25, 100),
        ("😀" * 26, 100),
        ("a" * 50 + "€" * 17, 100),
        ("a" * 50 + "€" * 17, 101),
    ]
    for text, limit in samples:
        expected = len(text.encode("utf-8")) > limit
        assert web_fetch._utf8_byte_size_exceeds(text, limit) is expected


def test_direct_resource_fetch_read_html_streams_body_in_one_get(patch_httpx):
    """#44: read_html=True reads HTML in a single GET rather than bailing with b''."""
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            content=b"<html><body><main><p>Single GET HTML.</p></main></body></html>",
            headers={"Content-Type": "text/html; charset=utf-8"},
        )

    patch_httpx(handler)
    status, _headers, body, ctype, is_html, final_url = run(
        web_fetch._direct_resource_fetch(
            "https://example.com/page", 5, "ua", False, read_html=True
        )
    )
    assert calls == 1
    assert status == 200
    assert is_html is True
    assert "text/html" in ctype
    assert b"Single GET HTML." in body
    assert final_url == "https://example.com/page"


def test_flaresolverr_and_firecrawl_reuse_pooled_backend_client(monkeypatch, patch_httpx):
    """#45: FlareSolverr and Firecrawl share the pooled backend AsyncClient on a loop."""
    _clear_allowlist(monkeypatch)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "flaresolverr":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "solution": {
                        "url": "https://example.com/a",
                        "status": 200,
                        "headers": {},
                        "response": "<html><body><p>ok</p></body></html>",
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {
                    "html": "<html><body><p>ok</p></body></html>",
                    "metadata": {"statusCode": 200, "url": "https://example.com/b"},
                },
            },
        )

    patch_httpx(handler)

    async def scenario():
        await web_fetch._flaresolverr_fetch(
            "https://example.com/a", "http://flaresolverr:8191", 5000, 10
        )
        c1 = web_fetch._backend_client()
        await web_fetch._firecrawl_fetch(
            "https://example.com/b",
            api_url="https://api.firecrawl.dev/v2/scrape",
            api_key="fc-test",
            timeout_seconds=10,
        )
        c2 = web_fetch._backend_client()
        return c1 is c2, len(web_fetch._fetch_clients)

    same_client, pool_size = run(scenario())
    assert same_client is True
    assert pool_size == 1


def test_redirect_loop_enforces_total_wall_clock_deadline(monkeypatch, patch_httpx):
    """#39: Total timeout budget is shared across redirect hops instead of reset per hop."""
    _clear_allowlist(monkeypatch)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))],
    )
    now = [100.0]
    monkeypatch.setattr(web_fetch.time, "monotonic", lambda: now[0])

    def handler(request: httpx.Request) -> httpx.Response:
        # Advance clock past total deadline during the first redirect hop.
        now[0] += 6.0
        return httpx.Response(302, headers={"Location": "https://example.com/hop2"})

    patch_httpx(handler)
    with pytest.raises(httpx.TimeoutException, match="following redirects"):
        run(web_fetch._httpx_fetch("https://example.com/start", 5.0, "ua", False))


def test_firecrawl_non_2xx_html_error_reports_http_status_not_invalid_json(patch_httpx):
    """#39: Non-2xx HTML gateway errors from Firecrawl must report HTTP status, not invalid JSON."""
    patch_httpx(
        lambda req: httpx.Response(
            502,
            content=b"<html><body>502 Bad Gateway</body></html>",
            headers={"Content-Type": "text/html"},
        )
    )
    with pytest.raises(RuntimeError, match=r"HTTP 502.*502 Bad Gateway"):
        run(
            web_fetch._firecrawl_fetch(
                "https://example.com/a",
                api_url="https://api.firecrawl.dev/v2/scrape",
                api_key="fc-test",
                timeout_seconds=10,
            )
        )
