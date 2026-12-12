"""
HTTP fetching infrastructure for the fetch_page tool.

This is fetch_page's provider/transport layer. It SSRF-guards
URLs and redirect hops, streams direct resources with size limits, talks to
FlareSolverr and Firecrawl, extracts binary documents through Tika, and owns the
raw page cache. `page_acquire` defines fetch_page's browser-first policy and page
acceptance. Returned
dicts are raw artifacts (status / content-type / text-or-bytes / via).
"""

import asyncio
import codecs
from http import cookiejar
import ipaddress
import json
import logging
import re
import socket
import threading
import time
import zlib
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any
from urllib.parse import unquote, urlparse

import anyio
import httpx
from bs4 import UnicodeDammit

from config import web_search_settings as cfg
from .cache import TTLCache
from .http_pool import AsyncClientPool
from .serialize import redact_secrets, url_credential_secrets

log = logging.getLogger(__name__)

# Process-wide cache of fetched pages, keyed by URL, so repeated fetch_page
# calls skip the network round-trip. Fetch settings come from static config, so the URL
# alone is a sufficient key. See the README "Caching" section.
_page_cache = TTLCache(cfg.cache_ttl_seconds, cfg.cache_max_entries)

# Shared httpx clients for direct fetches and backend providers (FlareSolverr,
# Firecrawl). Reusing clients keeps keep-alive connection pools warm across
# fetches — while per-request headers/timeout still vary per call. Built lazily
# via AsyncClientPool so tests that patch `httpx.AsyncClient` are still honored.
_fetch_pool = AsyncClientPool("web_fetch", log=log)
_fetch_clients = _fetch_pool.clients

# Process-wide caps so a model that fans out many fetch_page calls cannot
# stampede FlareSolverr, Tika, Firecrawl, or the direct-fetch pool. Recreated
# when the configured total changes (tests monkeypatch caps per case).
_capacity_limiters: dict[str, anyio.CapacityLimiter] = {}
_capacity_lock = threading.Lock()
_tika_sema: threading.BoundedSemaphore | None = None
_tika_sema_total: int | None = None
_tika_lock = threading.Lock()


def _utf8_byte_size_exceeds(text: str, limit: int) -> bool:
    """Return True if ``text`` exceeds ``limit`` UTF-8 bytes without full-copy encoding."""
    n = len(text)
    if n > limit:
        return True
    if n * 4 <= limit or text.isascii():
        return False
    total = 0
    chunk = 65536
    for i in range(0, n, chunk):
        total += len(text[i : i + chunk].encode("utf-8"))
        if total > limit:
            return True
    return False


def _cache_page(url: str, fetched: dict) -> None:
    """Cache a raw fetch only when one entry cannot dominate process memory."""
    limit = cfg.cache_max_item_bytes
    if limit > 0:
        body = fetched.get("bytes")
        if body is not None:
            if len(body) > limit:
                return
        else:
            text = fetched.get("text") or ""
            if _utf8_byte_size_exceeds(text, limit):
                return
    _page_cache.set(url, fetched)


class _NullCookiePolicy(cookiejar.DefaultCookiePolicy):
    """Cookie policy that never stores or returns cookies on pooled clients."""

    def set_ok(self, cookie, request):
        return False

    def return_ok(self, cookie, request):
        return False


def _fetch_client(verify_ssl: bool) -> httpx.AsyncClient:
    """Return the shared direct-fetch client for `verify_ssl`, building it once.

    `follow_redirects` is off (redirects are followed by hand so each hop is
    SSRF-checked); cookies are disabled so session state cannot leak across
    requests or MCP clients and the jar cannot grow unboundedly; the User-Agent,
    timeout, and Accept headers are supplied per-request by `_httpx_fetch`,
    since only `verify` must be fixed at construction time."""
    return _fetch_pool.get(
        ("direct", verify_ssl),
        lambda: httpx.AsyncClient(
            follow_redirects=False,
            verify=verify_ssl,
            cookies=cookiejar.CookieJar(policy=_NullCookiePolicy()),
        ),
    )


def _backend_client() -> httpx.AsyncClient:
    """Return the shared httpx client for FlareSolverr / Firecrawl API calls."""
    return _fetch_pool.get(
        "backend",
        lambda: httpx.AsyncClient(
            cookies=cookiejar.CookieJar(policy=_NullCookiePolicy()),
        ),
    )


def _capacity_limiter(name: str, total: int) -> anyio.CapacityLimiter:
    total = max(1, int(total))
    with _capacity_lock:
        limiter = _capacity_limiters.get(name)
        if limiter is None or limiter.total_tokens != total:
            limiter = anyio.CapacityLimiter(total)
            _capacity_limiters[name] = limiter
        return limiter


@asynccontextmanager
async def _limit(name: str, total: int):
    async with _capacity_limiter(name, total):
        yield


def _tika_semaphore() -> threading.BoundedSemaphore:
    total = max(1, int(cfg.max_concurrent_tika))
    global _tika_sema, _tika_sema_total
    with _tika_lock:
        if _tika_sema is None or _tika_sema_total != total:
            _tika_sema = threading.BoundedSemaphore(total)
            _tika_sema_total = total
        return _tika_sema


async def close_clients() -> None:
    """Close every pooled direct-fetch / backend client and drop the pool.

    Called from the server's lifespan shutdown (``server.run_http``) so the
    keep-alive connections are released on a graceful stop instead of only at
    process exit. Safe to call when the pool is empty or a client is already
    closed.
    """
    await _fetch_pool.aclose()


# ---------------------------------------------------------------------------
# Document (Tika) detection and extraction
#
# Document types Apache Tika can extract that are NOT served as text/html. Tika
# auto-detects the format from the bytes, so we route any of these to it rather
# than treating the response as HTML/text.
# ---------------------------------------------------------------------------

TIKA_DOCUMENT_CTYPES = (
    "application/pdf",
    "application/msword",
    "application/vnd.openxmlformats-officedocument",  # docx/xlsx/pptx (prefix match)
    "application/vnd.ms-excel",
    "application/vnd.ms-powerpoint",
    "application/vnd.oasis.opendocument",  # odt/ods/odp (prefix match)
    "application/rtf",
    "text/rtf",
    "application/epub+zip",
)

TIKA_DOCUMENT_EXTENSIONS = (
    ".pdf",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    ".ppt",
    ".pptx",
    ".odt",
    ".ods",
    ".odp",
    ".rtf",
    ".epub",
)

IMAGE_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".bmp",
    ".svg",
    ".avif",
    ".ico",
)


def _is_tika_document(ctype: str, url: str) -> bool:
    """True if the response looks like a binary document Tika should extract."""
    ctype = (ctype or "").lower()
    if any(ctype.startswith(c) for c in TIKA_DOCUMENT_CTYPES):
        return True
    # Fallback on the URL path when the server sends a generic content-type
    # (e.g. application/octet-stream) but the extension is telling.
    path = (urlparse(url).path or "").lower()
    return path.endswith(TIKA_DOCUMENT_EXTENSIONS)


def _is_image_resource(ctype: str, url: str, body: bytes | None = None) -> bool:
    """True when headers, URL extension, or magic bytes identify an image."""
    base = (ctype or "").split(";", 1)[0].strip().lower()
    if base.startswith("image/"):
        return True
    path = (urlparse(url).path or "").lower()
    if path.endswith(IMAGE_EXTENSIONS) and base in {
        "",
        "application/octet-stream",
        "binary/octet-stream",
        "application/download",
        "application/x-download",
    }:
        return True
    if not body:
        return False
    head = body[:16]
    sample = body[:512].lstrip().lower()
    return (
        head.startswith(b"\x89PNG\r\n\x1a\n")
        or head.startswith(b"\xff\xd8\xff")
        or head.startswith((b"GIF87a", b"GIF89a"))
        or (head.startswith(b"RIFF") and body[8:12] == b"WEBP")
        or head.startswith(b"BM")
        or head.startswith(b"\x00\x00\x01\x00")
        or sample.startswith(b"<svg")
        or (sample.startswith(b"<?xml") and b"<svg" in sample)
    )


def _sniff_document_bytes(body: bytes | None) -> bool:
    """True if the leading bytes look like a Tika-extractable binary document.

    The last line of defence when neither the content-type nor the URL extension
    reveals the type — e.g. a PDF served as ``application/octet-stream`` (or even
    mislabelled ``text/html``) from an extensionless ``/download?id=`` URL. Without
    this the binary would be UTF-8-decoded into garbage and returned as if it were
    page text. Only unambiguous signatures are matched; a plain ZIP is accepted
    only when it carries an Office/OpenDocument/EPUB marker, never as a bare
    archive.
    """
    if not body:
        return False
    head = body[:8]
    if head.startswith(b"%PDF"):
        return True
    if head.startswith(b"{\\rtf"):
        return True
    if head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):  # OLE2: legacy doc/xls/ppt
        return True
    if head.startswith(b"PK\x03\x04"):
        # A ZIP container — only a document if it's an OOXML/ODF/EPUB package, not
        # an arbitrary archive. These markers appear in the first local-file entry.
        sample = body[:2000]
        return (
            b"word/" in sample
            or b"xl/" in sample
            or b"ppt/" in sample
            or b"mimetypeapplication/epub+zip" in sample
            or b"mimetypeapplication/vnd.oasis.opendocument" in sample
        )
    return False


def _generic_binary_ctype(ctype: str) -> bool:
    """True for missing/generic types that often hide HTML or JSON downloads."""
    base = (ctype or "").split(";", 1)[0].strip().lower()
    return base in {
        "",
        "application/octet-stream",
        "binary/octet-stream",
        "application/download",
        "application/x-download",
    }


def _sniff_textlike_ctype(body: bytes | None, ctype: str = "") -> str | None:
    """A synthetic content type if generic bytes look like HTML, XML, or JSON.

    Some sites serve ordinary HTML/JSON from extensionless download endpoints as
    ``application/octet-stream`` or with no Content-Type. Without this sniff the
    caller sees only ``bytes`` and may waste time on browser/archive fallbacks.
    Keep the sniff conservative: it only applies to missing/generic content
    types and only recognizes unambiguous leading syntax.
    """
    if not body or not _generic_binary_ctype(ctype):
        return None
    sample = body[:4096]
    if sample.startswith(codecs.BOM_UTF8):
        sample = sample[len(codecs.BOM_UTF8):]
    sample = sample.lstrip()
    if not sample:
        return None
    head = sample[:256].lower()
    if head.startswith((b"<!doctype html", b"<html")):
        return "text/html"
    if head.startswith((b"<?xml", b"<rss", b"<feed", b"<urlset")):
        return "application/xml"
    if head[:1] in (b"{", b"["):
        try:
            # A multi-byte UTF-8 sequence can straddle byte 4096 when the body
            # is larger than the sniff window; use an incremental decoder with
            # final=False for truncated samples so valid JSON isn't rejected.
            codecs.getincrementaldecoder("utf-8")().decode(
                sample, final=len(body) <= 4096
            )
        except UnicodeDecodeError:
            return None
        return "application/json"
    return None


# ---------------------------------------------------------------------------
# Charset-aware decoding
#
# A fetched page's bytes must be decoded with the right charset, not a blind
# UTF-8: a large slice of the web is served in another encoding (Cyrillic
# windows-1251, Japanese Shift_JIS, Korean EUC-KR, Western windows-1252, …), and
# decoding those as UTF-8 turns every non-ASCII character into a replacement
# glyph — content the rest of the stack would then return as if it were real.
# We resolve the charset like a browser: HTTP Content-Type header, then an
# in-document <meta charset>, then statistical detection, then UTF-8 as a floor.
# ---------------------------------------------------------------------------

_CHARSET_PARAM_RE = re.compile(r"charset\s*=\s*([a-zA-Z0-9_\-:.]+)", re.I)
# <meta charset="..."> or <meta http-equiv=content-type content="...;charset=...">.
# Sniffed from the raw head bytes (ASCII-safe) before we've committed to a codec.
_META_CHARSET_RE = re.compile(rb"""<meta[^>]+?charset\s*=\s*["']?\s*([a-zA-Z0-9_\-:.]+)""", re.I)


def _normalize_codec(name: str | None) -> str | None:
    """Return the canonical codec name if `name` is a real encoding, else None."""
    if not name:
        return None
    try:
        return codecs.lookup(name.strip().strip("\"'")).name
    except (LookupError, TypeError, ValueError):
        return None


def _decode_body(body: bytes, ctype: str) -> str:
    """Decode page bytes to text using the declared/detected charset.

    Precedence mirrors a browser: (1) the HTTP ``Content-Type`` charset, (2) a
    ``<meta charset>`` declaration inside the document head, (3) BeautifulSoup's
    ``UnicodeDammit`` statistical detection (with the declared charsets fed in as
    hints), and (4) UTF-8 with replacement as a floor that never raises. Decoding
    blindly as UTF-8 would garble every non-UTF-8 page.
    """
    if not body:
        return ""
    header_enc = _normalize_codec(_charset_from_ctype(ctype))
    meta_match = _META_CHARSET_RE.search(body[:4096])
    meta_enc = _normalize_codec(meta_match.group(1).decode("ascii", "ignore")) if meta_match else None

    # A declared charset that actually decodes the bytes cleanly wins outright.
    for enc in (header_enc, meta_enc):
        if enc:
            try:
                return body.decode(enc)
            except (UnicodeDecodeError, LookupError):
                pass

    # Otherwise let UnicodeDammit detect, preferring the declared encodings as
    # overrides and handling BOMs / Microsoft smart-quote bytes along the way.
    overrides = [e for e in (header_enc, meta_enc) if e]
    try:
        dammit = UnicodeDammit(body, override_encodings=overrides, is_html=True)
        if dammit.unicode_markup is not None:
            return dammit.unicode_markup
    except Exception:
        pass

    return body.decode("utf-8", errors="replace")


def _charset_from_ctype(ctype: str) -> str | None:
    """Extract the ``charset=`` value from a Content-Type header, if any."""
    m = _CHARSET_PARAM_RE.search(ctype or "")
    return m.group(1) if m else None


def _tika_parse(
    data: bytes, tika_url: str, *, timeout: float, ocr_strategy: str,
    max_output_bytes: int,
) -> dict:
    """One Tika 4 Markdown pass, with bounded 429 retries and streamed JSON.

    JSON exposes failures that Tika can report with HTTP 200, and PDF native
    character counts distinguish scanned pages from metadata-only Markdown.
    The multipart config is a ParseContext map, NOT a server/parsers config.
    """
    deadline = time.monotonic() + timeout
    for attempt in range(3):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Tika extraction pass timed out.")
        request_config = {
            "pdf-parser": {"ocr": {"strategy": ocr_strategy.upper()}},
            "tesseract-ocr-parser": {"skipOcr": ocr_strategy == "no_ocr"},
            # Leave time for result transfer; the server may impose a lower cap.
            "timeout-limits": {"totalTaskTimeoutMillis": max(1, int(remaining * 900))},
        }
        with httpx.stream(
            "POST",
            f"{tika_url.rstrip('/')}/tika/config/json/md",
            files={
                # No extension or asserted MIME type: Tika detects the bytes.
                "file": ("document", data, None),
                "config": (None, json.dumps(request_config), "application/json"),
            },
            timeout=remaining,
        ) as resp:
            if resp.status_code == 403:
                raise RuntimeError(
                    "Tika 4 requires server.allowPerRequestConfig=true "
                    "for document extraction and OCR retry."
                )
            if resp.status_code == 429 and attempt < 2:
                # Tika emits delay-seconds. Malformed values use a short backoff;
                # never sleep beyond this pass's budget to honor a huge value.
                retry_after = resp.headers.get("Retry-After", "1")
                delay = int(retry_after) if retry_after.isdecimal() else 1
                if delay >= deadline - time.monotonic():
                    resp.raise_for_status()
            else:
                resp.raise_for_status()
                chunks: list[bytes] = []
                error_msg = (
                    "Tika extraction output exceeds the configured "
                    f"{max_output_bytes}-byte download cap."
                )
                for chunk in _iter_bounded_bytes_sync(resp, max_output_bytes, error_msg):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Tika extraction pass timed out.")
                    chunks.append(chunk)
                metadata = json.loads(b"".join(chunks))
                if not isinstance(metadata, dict) or "X-TIKA:content" in metadata:
                    raise RuntimeError("Expected a Tika 4 JSON metadata object.")
                failures = [
                    key for key, value in metadata.items()
                    if key.startswith("tk:exception:")
                    and value not in (None, False, "false", "", [])
                ]
                if failures:
                    raise RuntimeError(
                        "Tika reported incomplete or failed extraction: " + ", ".join(failures)
                    )
                if not isinstance(metadata.get("tk:content", ""), str):
                    raise RuntimeError("Tika returned a non-string tk:content field.")
                return metadata
        # Close the busy response before waiting; 503/parser errors are NOT retried.
        time.sleep(delay)
    raise RuntimeError("Tika worker remained busy.")  # defensive; final 429 raises above


def _tika_has_text(metadata: dict, *, native_only: bool) -> bool:
    """Ignore title/image-only output; native counts exclude PDF metadata titles."""
    content = metadata.get("tk:content", "").strip()
    if not content:
        return False
    if native_only and "pdf:chars-per-page" in metadata:
        counts = metadata["pdf:chars-per-page"]
        counts = counts if isinstance(counts, list) else [counts]
        if counts and all(str(count).strip() == "0" for count in counts):
            return False
    # Markdown image placeholders and metadata titles are not OCR success.
    visible = re.sub(r"!\[[^\]\n]*\]\([^\n)]*\)", "", content)
    visible = " ".join(visible.split()).strip(" #*_`~|:>-\\")
    titles = metadata.get("dc:title", [])
    titles = titles if isinstance(titles, list) else [titles]
    for title in titles:
        if visible.replace("\\", "") == " ".join(str(title).split()):
            return False
    return bool(visible)


def _tika_extract(
    data: bytes,
    tika_url: str,
    *,
    timeout: float = 90.0,
    ocr_strategy: str = "no_ocr",
    ocr_retry: bool = True,
    max_output_bytes: int = 0,
) -> str:
    """Extract Markdown via Tika 4, retrying a textless no_ocr pass once.

    Both passes use Tika's native parsers/Tesseract, never a VLM. Explicit OCR
    strategies run once. A mixed PDF with some native text does not trigger the
    fallback; use 'auto' for per-page OCR in such documents. HTTP/parse failures
    and output-limit violations propagate instead of being retried as OCR.
    """
    if ocr_strategy not in {"no_ocr", "auto", "ocr_only", "ocr_and_text_extraction"}:
        raise ValueError("Unsupported Tika OCR strategy.")
    sema = _tika_semaphore()
    if not sema.acquire(timeout=timeout):
        raise TimeoutError("Timed out waiting for local Tika extraction capacity.")
    try:
        strategies = [ocr_strategy]
        if ocr_retry and ocr_strategy == "no_ocr":
            strategies.append("ocr_and_text_extraction")
        for strategy in strategies:
            metadata = _tika_parse(
                data, tika_url, timeout=timeout, ocr_strategy=strategy,
                max_output_bytes=max_output_bytes,
            )
            if _tika_has_text(metadata, native_only=strategy == "no_ocr"):
                return metadata["tk:content"].strip()
            if strategy == "no_ocr" and len(strategies) > 1:
                log.info("Tika found no native document text; retrying once with Tesseract OCR")
        suffix = " after OCR retry" if len(strategies) > 1 else ""
        raise RuntimeError(f"Document contained no extractable text{suffix}.")
    finally:
        sema.release()


# ---------------------------------------------------------------------------
# SSRF guard
#
# The model's URLs can come from search results or page content it just read, so
# an attacker can use indirect prompt injection to steer a fetch at internal
# targets — cloud metadata (169.254.169.254), localhost, or LAN hosts. We resolve
# the host and refuse any non-publicly-routable address, on the initial URL AND
# every redirect hop (follow_redirects can otherwise 302 a public URL into a
# private one). Direct fetches also check the connected peer IP so a DNS rebinding
# race cannot swap a public lookup for a private connect. FlareSolverr/Firecrawl
# follow redirects inside the browser; we cannot prevent that request, but we
# SSRF-check the provider-reported final URL and discard the body if it landed
# on a blocked host. Cap redirects while we follow them by hand. Operators can
# opt specific hosts/IPs/CIDRs back in via WEB_SEARCH_SSRF_ALLOWLIST.
# ---------------------------------------------------------------------------

MAX_REDIRECTS = 20


class SSRFError(RuntimeError):
    """A fetch target's host resolved to a non-public (blocked) address."""


@lru_cache(maxsize=8)
def _parse_allowlist(raw: str) -> tuple[frozenset[str], tuple[Any, ...]]:
    """Parse WEB_SEARCH_SSRF_ALLOWLIST into (hostnames, ip-networks).

    Entries are comma/whitespace-separated; each is either an IP/CIDR (matched
    against resolved addresses) or a hostname (matched verbatim against the URL
    host, case-insensitive). Cached since the raw string is a fixed config value.
    """
    hosts: set[str] = set()
    nets: list = []
    for item in re.split(r"[,\s]+", raw.strip()):
        if not item:
            continue
        try:
            nets.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            hosts.add(item.lower())
    return frozenset(hosts), tuple(nets)


# RFC 6052 Well-Known Prefix used by NAT64/DNS64 to embed IPv4 addresses in IPv6.
_NAT64_WELL_KNOWN_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")


def _ip_of(addr: str):
    """Parse a resolved address into an ip_address, unwrapping IPv4-mapped IPv6
    (e.g. ::ffff:169.254.169.254) and NAT64 well-known-prefix addresses
    (e.g. 64:ff9b::169.254.169.254) so IPv4 rules apply. None if unparseable."""
    try:
        ip = ipaddress.ip_address(addr.split("%")[0])  # drop any IPv6 scope id
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return ip.ipv4_mapped
        if ip in _NAT64_WELL_KNOWN_PREFIX:
            return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return ip


def _addr_is_blocked(addr: str, allowed_nets: tuple = ()) -> bool:
    """True if `addr` is not a globally-routable unicast public IP (loopback,
    private, link-local, multicast, reserved, CGNAT, …) and not covered by an
    allowlisted network — or unparseable, in which case refuse."""
    ip = _ip_of(addr)
    if ip is None:
        return True
    if ip.is_global and not ip.is_multicast and not ip.is_reserved:
        return False
    return not any(ip.version == n.version and ip in n for n in allowed_nets)


async def _assert_url_allowed(url: str) -> None:
    """Raise SSRFError unless `url` is http(s) and its host is allowed: either
    explicitly allowlisted, or resolving only to public addresses. Resolution is
    offloaded so the event loop isn't blocked."""
    # Reject ASCII control characters before urlparse, because Python's urlparse
    # silently strips \t/\r/\n while browser providers receive the raw URL.
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise SSRFError(f"Refusing URL with control characters: {url!r}")
    try:
        parsed = urlparse(url)
        _ = parsed.port
    except ValueError as exc:
        raise SSRFError(f"Refusing malformed URL {url!r}: {exc}") from exc
    if parsed.scheme not in ("http", "https"):
        raise SSRFError(f"Refusing non-http(s) URL: {url!r}")
    # Reject parser-differential characters in the authority: WHATWG URL parsers
    # (Chromium/FlareSolverr, Node/Firecrawl) treat '\' as '/', which can turn
    # 'http://169.254.169.254\@example.com/' into a fetch to 169.254.169.254.
    if (
        "\\" in parsed.netloc
        or any(ch.isspace() for ch in parsed.netloc)
        or parsed.netloc.count("@") > 1
    ):
        raise SSRFError(f"Refusing URL with ambiguous authority: {url!r}")
    host = parsed.hostname or ""
    if not host:
        raise SSRFError(f"Refusing URL with no host: {url!r}")
    allowed_hosts, allowed_nets = _parse_allowlist(cfg.ssrf_allowlist)
    if host.lower() in allowed_hosts:
        return
    literal_ip = _ip_of(host)
    if literal_ip is not None:
        if _addr_is_blocked(host, allowed_nets):
            raise SSRFError(
                f"Refusing to fetch {host!r}: resolves to non-public address(es) "
                f"{host} (allowlist via WEB_SEARCH_SSRF_ALLOWLIST)"
            )
        return
    try:
        # Tests monkeypatch `socket.getaddrinfo` with tiny Python functions. In
        # this Python 3.13 test environment, offloading those patched functions
        # can hang during thread cleanup; run only the real socket resolver in a
        # worker thread. Production keeps DNS off the event loop.
        getaddrinfo = socket.getaddrinfo
        if getattr(getaddrinfo, "__module__", "") == "socket":
            infos = await anyio.to_thread.run_sync(getaddrinfo, host, None)
        else:
            infos = getaddrinfo(host, None)
    except socket.gaierror as e:
        raise SSRFError(f"Could not resolve host {host!r}: {e}")
    addresses = {info[4][0] for info in infos}
    if not addresses:
        raise SSRFError(f"Could not resolve host {host!r}: no addresses returned")
    blocked = sorted(
        address for address in addresses if _addr_is_blocked(address, allowed_nets)
    )
    if blocked:
        raise SSRFError(
            f"Refusing to fetch {host!r}: resolves to non-public address(es) "
            f"{', '.join(blocked)} (allowlist via WEB_SEARCH_SSRF_ALLOWLIST)"
        )


def _peer_ip(resp: httpx.Response) -> str | None:
    """Return the connected peer address, or None when the transport has none."""
    stream = resp.extensions.get("network_stream")
    if stream is None:
        return None
    getter = getattr(stream, "get_extra_info", None)
    if getter is None:
        return None
    # httpcore's AnyIOStream / SyncStream / TLSinTLSStream expose the remote
    # endpoint via "server_addr"; fall back to "peername" for custom transports.
    for key in ("server_addr", "peername"):
        try:
            extra = getter(key)
        except Exception:
            continue
        if isinstance(extra, tuple) and extra and extra[0]:
            return str(extra[0])
        if isinstance(extra, str) and extra:
            return extra
    return None


def _assert_peer_allowed(url: str, resp: httpx.Response) -> None:
    """Refuse a response whose connected peer is a non-public address.

    Closes the DNS-rebinding window between ``_assert_url_allowed`` (which
    resolved the host) and the TCP connect httpx makes independently. Mock
    transports have no peer name and are skipped.
    """
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    allowed_hosts, allowed_nets = _parse_allowlist(cfg.ssrf_allowlist)
    if host in allowed_hosts:
        return
    peer = _peer_ip(resp)
    if not peer:
        return
    if _addr_is_blocked(peer, allowed_nets):
        raise SSRFError(
            f"Refusing to use response from {host!r}: connected to non-public "
            f"address {peer} (allowlist via WEB_SEARCH_SSRF_ALLOWLIST)"
        )


async def _assert_fetched_url_allowed(url: str | None) -> None:
    """SSRF-check a browser-provider final URL; ignore blank/path-relative values."""
    if not isinstance(url, str):
        return
    candidate = url.strip()
    if not candidate:
        return
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in candidate):
        raise SSRFError(f"Refusing URL with control characters: {candidate!r}")
    if candidate.startswith("\\\\"):
        raise SSRFError(f"Refusing URL with ambiguous authority: {candidate!r}")
    try:
        parsed = urlparse(candidate)
    except ValueError as exc:
        raise SSRFError(f"Refusing malformed URL {candidate!r}: {exc}") from exc
    if not parsed.scheme:
        if not parsed.netloc:
            return
        # Protocol-relative URLs (//host/...) have a real network authority.
        candidate = "https:" + candidate
    await _assert_url_allowed(candidate)


# ---------------------------------------------------------------------------
# Direct-resource probing and browser provider transports
# ---------------------------------------------------------------------------

class DownloadTooLargeError(RuntimeError):
    """A response body exceeded the configured download-size cap."""


class BrowserRenderError(RuntimeError):
    """FlareSolverr returned Chromium's own navigation-error document."""


_DECOMPRESS_CHUNK_BYTES = 65536


def _parse_content_encodings(headers: Any) -> list[str]:
    """Return non-identity Content-Encoding tokens from response headers."""
    if not headers:
        return []
    raw = headers.get("content-encoding") or ""
    tokens = [part.strip().lower() for part in raw.split(",") if part.strip()]
    return [tok for tok in tokens if tok != "identity"]


class _BoundedStreamDecoder:
    """Incrementally decode one HTTP Content-Encoding under a hard output byte cap.

    Unlike httpx's built-in decoders (which decompress whole incoming chunks into
    memory before yielding from ``aiter_bytes()``), this bounds every decode step
    so a small decompression bomb cannot exhaust RAM before ``max_bytes`` triggers.
    """

    def __init__(self, encoding: str | None, max_bytes: int, error_message: str) -> None:
        self._encoding = encoding
        self._max_bytes = max_bytes
        self._error_message = error_message
        self._total = 0
        self._zlib: Any = None
        self._zlib_first = True
        self._brotli: Any = None
        self._zstd_writer: Any = None
        self._zstd_chunks: list[bytes] = []

        if encoding in ("gzip", "x-gzip"):
            self._zlib = zlib.decompressobj(16 + zlib.MAX_WBITS)
        elif encoding == "deflate":
            self._zlib = zlib.decompressobj(zlib.MAX_WBITS)
        elif encoding == "br":
            import brotli

            self._brotli = brotli.Decompressor()
        elif encoding == "zstd":
            import zstandard

            class _Sink:
                def write(sink_self, data: bytes) -> int:
                    chunk = bytes(data)
                    if chunk:
                        self._account(len(chunk))
                        self._zstd_chunks.append(chunk)
                    return len(data)

            write_size = (
                min(_DECOMPRESS_CHUNK_BYTES, max(4096, max_bytes + 1))
                if max_bytes
                else _DECOMPRESS_CHUNK_BYTES
            )
            self._zstd_writer = zstandard.ZstdDecompressor().stream_writer(
                _Sink(), write_size=write_size, closefd=False
            )

    def _account(self, n: int) -> None:
        self._total += n
        if self._max_bytes and self._total > self._max_bytes:
            raise DownloadTooLargeError(self._error_message)

    def _step_limit(self) -> int:
        if not self._max_bytes:
            return _DECOMPRESS_CHUNK_BYTES
        return min(_DECOMPRESS_CHUNK_BYTES, self._max_bytes - self._total + 1)

    def feed(self, raw: bytes) -> list[bytes]:
        if not raw:
            return []
        enc = self._encoding
        if enc is None or enc not in ("gzip", "x-gzip", "deflate", "br", "zstd"):
            self._account(len(raw))
            return [raw]

        if self._zlib is not None:
            multi_member = enc in ("gzip", "x-gzip")
            out_chunks: list[bytes] = []
            buf = raw
            try:
                if self._zlib_first and enc == "deflate":
                    self._zlib_first = False
                    limit = self._step_limit()
                    try:
                        out = self._zlib.decompress(buf, limit)
                    except zlib.error:
                        self._zlib = zlib.decompressobj(-zlib.MAX_WBITS)
                        out = self._zlib.decompress(buf, limit)
                    if out:
                        self._account(len(out))
                        out_chunks.append(out)
                    buf = b"" if self._zlib.eof else self._zlib.unconsumed_tail
                else:
                    self._zlib_first = False
                while buf:
                    limit = self._step_limit()
                    out = self._zlib.decompress(buf, limit)
                    if out:
                        self._account(len(out))
                        out_chunks.append(out)
                    if self._zlib.eof:
                        if multi_member and self._zlib.unused_data:
                            buf = self._zlib.unused_data
                            self._zlib = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        else:
                            buf = b""
                    elif self._zlib.unconsumed_tail:
                        buf = self._zlib.unconsumed_tail
                    else:
                        buf = b""
            except zlib.error as exc:
                raise httpx.DecodingError(str(exc)) from exc
            return out_chunks

        if self._brotli is not None:
            import brotli

            out_chunks = []
            pending = raw
            try:
                while True:
                    out = self._brotli.process(pending, self._step_limit())
                    pending = b""
                    if out:
                        self._account(len(out))
                        out_chunks.append(out)
                    if self._brotli.can_accept_more_data() or not out:
                        break
            except brotli.error as exc:
                raise httpx.DecodingError(str(exc)) from exc
            return out_chunks

        if self._zstd_writer is not None:
            import zstandard

            self._zstd_chunks.clear()
            try:
                self._zstd_writer.write(raw)
            except zstandard.ZstdError as exc:
                raise httpx.DecodingError(str(exc)) from exc
            out_chunks = list(self._zstd_chunks)
            self._zstd_chunks.clear()
            return out_chunks

        return []

    def finish(self) -> list[bytes]:
        if self._zlib is not None:
            out_chunks: list[bytes] = []
            try:
                while True:
                    limit = self._step_limit()
                    out = self._zlib.flush(limit)
                    if not out:
                        break
                    self._account(len(out))
                    out_chunks.append(out)
                    if len(out) < limit:
                        break
            except zlib.error as exc:
                raise httpx.DecodingError(str(exc)) from exc
            return out_chunks
        if self._zstd_writer is not None:
            import zstandard

            self._zstd_chunks.clear()
            try:
                self._zstd_writer.flush()
            except zstandard.ZstdError as exc:
                raise httpx.DecodingError(str(exc)) from exc
            out_chunks = list(self._zstd_chunks)
            self._zstd_chunks.clear()
            return out_chunks
        return []


def _make_bounded_decoder(
    resp: Any, max_bytes: int, error_message: str
) -> _BoundedStreamDecoder:
    encodings = _parse_content_encodings(getattr(resp, "headers", None))
    if len(encodings) > 1:
        raise httpx.DecodingError(
            f"Refusing stacked Content-Encoding header: {', '.join(encodings)}"
        )
    return _BoundedStreamDecoder(
        encodings[0] if encodings else None, max_bytes, error_message
    )


async def _iter_bounded_bytes(resp: Any, max_bytes: int, error_message: str):
    """Yield decoded response chunks while enforcing ``max_bytes`` during decompression."""
    # Always reject stacked encodings even on pre-buffered responses.
    decoder = _make_bounded_decoder(resp, max_bytes, error_message)
    if not hasattr(resp, "aiter_raw") or hasattr(resp, "_content"):
        # Pre-buffered responses (e.g. httpx.MockTransport Response(content=...))
        # or minimal test doubles have already consumed/decoded the wire stream.
        total = 0
        async for chunk in resp.aiter_bytes():
            total += len(chunk)
            if max_bytes and total > max_bytes:
                raise DownloadTooLargeError(error_message)
            yield chunk
        return
    async for raw in resp.aiter_raw():
        for chunk in decoder.feed(raw):
            yield chunk
    for chunk in decoder.finish():
        yield chunk


def _iter_bounded_bytes_sync(resp: Any, max_bytes: int, error_message: str):
    """Synchronous variant of ``_iter_bounded_bytes`` for Tika streaming."""
    decoder = _make_bounded_decoder(resp, max_bytes, error_message)
    if not hasattr(resp, "iter_raw") or hasattr(resp, "_content"):
        total = 0
        for chunk in resp.iter_bytes():
            total += len(chunk)
            if max_bytes and total > max_bytes:
                raise DownloadTooLargeError(error_message)
            yield chunk
        return
    for raw in resp.iter_raw():
        for chunk in decoder.feed(raw):
            yield chunk
    for chunk in decoder.finish():
        yield chunk


# A failed Chromium navigation is sometimes reported by FlareSolverr as an
# otherwise successful response: its API says ``status: ok`` and the solution
# status is 200, but ``solution.response`` is Chrome's internal error page.  If
# that HTML reaches the extraction layer, fetch_page presents text such as
# "This site can't be reached / ERR_HTTP2_PROTOCOL_ERROR" as page content.
# Keep this separate from bot-wall detection: it is a browser/network failure,
# not a response produced by the target site.
_CHROMIUM_NET_ERROR_CODE_RE = re.compile(r"\bERR_[A-Z0-9_]+\b")
_CHROMIUM_NET_ERROR_STRONG_MARKERS = (
    "chrome-error://chromewebdata/",
    'id="main-frame-error"',
    'id="error-information-button"',
)
# Chromium's built-in neterror.html is compact; skip scanning large real pages.
_MAX_CHROMIUM_ERROR_HTML_CHARS = 262144


def _chromium_network_error_code(html: str) -> str | None:
    """Return an error code when ``html`` is Chromium's navigation-error page.

    Requires an ``ERR_*`` token plus Chromium-internal error-page markup (not
    merely visible prose like "This site can't be reached") so troubleshooting
    articles discussing Chrome errors are never misclassified.
    """
    if not html or len(html) > _MAX_CHROMIUM_ERROR_HTML_CHARS:
        return None
    match = _CHROMIUM_NET_ERROR_CODE_RE.search(html)
    if not match:
        return None
    lowered = html.lower()
    if any(marker in lowered for marker in _CHROMIUM_NET_ERROR_STRONG_MARKERS):
        return match.group(0)
    if 'class="error-code"' in lowered and (
        "interstitial-wrapper" in lowered
        or "this site can't be reached" in lowered
        or "this site can\u2019t be reached" in lowered
        or "this page isn't working" in lowered
        or "this page isn\u2019t working" in lowered
    ):
        return match.group(0)
    return None


@asynccontextmanager
async def _stream_with_redirects(
    url: str, timeout: float, user_agent: str, verify_ssl: bool
):
    """Stream ``GET url`` with manual SSRF-validated redirects, yielding ``(resp, final_url)``."""
    headers = {
        "User-Agent": user_agent,
        "Accept": (
            "text/html,application/xhtml+xml,application/xml;q=0.9,"
            "application/json;q=0.9,application/pdf;q=0.9,*/*;q=0.8"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    async with _limit("direct", cfg.max_concurrent_direct_fetches):
        client = _fetch_client(verify_ssl)
        current = url
        deadline = time.monotonic() + timeout if isinstance(timeout, (int, float)) else None
        for _ in range(MAX_REDIRECTS + 1):
            hop_timeout: Any = timeout
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise httpx.TimeoutException(
                        f"Timed out after {timeout:.1f}s while following redirects for {url!r}"
                    )
                hop_timeout = remaining
            async with client.stream("GET", current, headers=headers, timeout=hop_timeout) as resp:
                _assert_peer_allowed(current, resp)
                location = resp.headers.get("location")
                if resp.is_redirect and location:
                    current = str(resp.url.join(location))
                    await _assert_url_allowed(current)
                    continue
                yield resp, current
                return
        raise RuntimeError(f"Exceeded {MAX_REDIRECTS} redirects fetching {url!r}")


async def _httpx_fetch(
    url: str, timeout: float, user_agent: str, verify_ssl: bool, max_bytes: int = 0
) -> tuple[int, dict, bytes, str, str]:
    """Direct fetch via httpx. Returns (status, headers, body_bytes, content_type, final_url).

    Redirects are followed by hand (not httpx's follow_redirects) so each hop's
    target passes the SSRF guard before we connect to it. The caller validates
    the initial URL; here we re-validate every redirect destination.

    The body is streamed and aborted once it passes ``max_bytes`` (0 = unbounded)
    so a multi-GB response — or a decompression bomb, since the cap is on the
    decoded stream httpx hands us — can't exhaust memory on the single-process
    server. Exceeding the cap raises ``DownloadTooLargeError``.
    """
    async with _stream_with_redirects(url, timeout, user_agent, verify_ssl) as (resp, current):
        chunks: list[bytes] = []
        error_msg = (
            f"Response from {current!r} exceeds the "
            f"{max_bytes}-byte download cap (WEB_SEARCH_MAX_DOWNLOAD_BYTES)."
        )
        async for chunk in _iter_bounded_bytes(resp, max_bytes, error_msg):
            chunks.append(chunk)
        ctype = resp.headers.get("content-type", "")
        return resp.status_code, dict(resp.headers), b"".join(chunks), ctype, current


async def _direct_resource_fetch(
    url: str,
    timeout: float,
    user_agent: str,
    verify_ssl: bool,
    max_bytes: int = 0,
    sniff_bytes: int = 16384,
    *,
    read_html: bool = False,
) -> tuple[int, dict, bytes, str, bool, str]:
    """Probe a URL and download non-HTML resources (or HTML too when ``read_html=True``).

    Returns ``(status, headers, body, content_type, is_html, final_url)``. For a
    declared HTML response with ``read_html=False`` the stream is closed without
    consuming its body. Missing or generic content types are read only through a
    small sniff window before HTML is identified; JSON/XML and binary resources
    continue in the same request. When ``read_html=True`` (e.g. FlareSolverr is
    disabled), HTML bodies are also streamed in this same GET request so callers
    never pay for a second round-trip. A document-looking URL is always
    downloaded directly even if a server labels it HTML, so an error page at a
    .pdf URL can be rejected without feeding it to a browser or Tika.
    """
    async with _stream_with_redirects(url, timeout, user_agent, verify_ssl) as (resp, current):
        status = resp.status_code
        response_headers = dict(resp.headers)
        ctype = resp.headers.get("content-type", "")
        base = ctype.split(";", 1)[0].strip().lower()
        document_url = _is_tika_document("", current)
        declared_html = not document_url and (
            base in {"text/html", "application/xhtml+xml"} or "html" in base
        )
        if declared_html and not read_html:
            return status, response_headers, b"", ctype, True, current

        chunks: list[bytes] = []
        total = 0
        undecided = not document_url and not declared_html and _generic_binary_ctype(ctype)
        is_html = declared_html
        error_msg = (
            f"Response from {current!r} exceeds the {max_bytes}-byte "
            "download cap (WEB_SEARCH_MAX_DOWNLOAD_BYTES)."
        )
        async for chunk in _iter_bounded_bytes(resp, max_bytes, error_msg):
            total += len(chunk)
            chunks.append(chunk)
            if undecided and total >= min(sniff_bytes, max_bytes or sniff_bytes):
                sample = b"".join(chunks)
                sniffed = _sniff_textlike_ctype(sample, ctype)
                if sniffed == "text/html":
                    if not read_html:
                        return status, response_headers, b"", sniffed, True, current
                    ctype = sniffed
                    is_html = True
                # JSON/XML can now continue in this same response.
                elif sniffed:
                    ctype = sniffed
                undecided = False
        body = b"".join(chunks)
        if undecided:
            sniffed = _sniff_textlike_ctype(body, ctype)
            if sniffed == "text/html":
                if not read_html:
                    return status, response_headers, b"", sniffed, True, current
                ctype = sniffed
                is_html = True
            elif sniffed:
                ctype = sniffed
        return status, response_headers, body, ctype, is_html, current


def _resolved_http_url(candidate: Any, fallback: str) -> str:
    """Return ``candidate`` when it is an http(s) URL, else ``fallback``."""
    if not isinstance(candidate, str):
        return fallback
    cleaned = candidate.strip()
    if not cleaned:
        return fallback
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return fallback
    if parsed.scheme in ("http", "https") and parsed.hostname:
        return cleaned
    return fallback


async def _flaresolverr_fetch(
    url: str,
    flaresolverr_url: str,
    max_timeout_ms: int,
    http_timeout: float,
    max_bytes: int = 0,
) -> tuple[int, dict, str, str]:
    """Use FlareSolverr to fetch a page without bypassing the download cap."""
    async with _limit("flaresolverr", cfg.max_concurrent_flaresolverr):
        endpoint = flaresolverr_url.rstrip("/") + "/v1"
        payload = {"cmd": "request.get", "url": url, "maxTimeout": max_timeout_ms}
        client = _backend_client()
        async with client.stream(
            "POST",
            endpoint,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=http_timeout,
        ) as resp:
            resp.raise_for_status()
            chunks: list[bytes] = []
            # FlareSolverr wraps the rendered body in JSON, so permit modest
            # protocol overhead beyond the configured body limit.
            response_limit = max_bytes + 1048576 if max_bytes else 0
            error_msg = (
                f"FlareSolverr response for {url!r} exceeds the configured "
                f"{max_bytes}-byte download cap."
            )
            async for chunk in _iter_bounded_bytes(resp, response_limit, error_msg):
                chunks.append(chunk)
        data = json.loads(b"".join(chunks))
    if not isinstance(data, dict):
        raise RuntimeError("FlareSolverr returned a JSON value that is not an object.")
    if data.get("status") != "ok":
        msg = str(data.get("message", "unknown FlareSolverr error"))[:500]
        raise RuntimeError(f"FlareSolverr failed: {msg}")
    sol = data.get("solution") or {}
    final_url = sol.get("url") if isinstance(sol.get("url"), str) else None
    await _assert_fetched_url_allowed(final_url)
    resolved_url = _resolved_http_url(final_url, url)
    status = int(sol.get("status") or 0)
    hdrs = sol.get("headers") or {}
    body = sol.get("response") or ""
    if not isinstance(body, str):
        raise RuntimeError("FlareSolverr returned a non-text response body.")
    if max_bytes and len(body.encode("utf-8")) > max_bytes:
        raise DownloadTooLargeError(
            f"Rendered response from {url!r} exceeds the configured "
            f"{max_bytes}-byte download cap."
        )
    browser_error = _chromium_network_error_code(body)
    if browser_error:
        raise BrowserRenderError(
            "FlareSolverr's browser could not load "
            f"{url!r} ({browser_error})."
        )
    return status, hdrs, body, resolved_url


async def _render_with_flaresolverr(url: str) -> dict:
    """Force a FlareSolverr (real-browser, JS-executing) render of `url`.

    This is a transport operation only. The URL is SSRF-guarded first; page_acquire
    applies the shared quality gate and decides whether to accept/cache the HTML
    or continue to Firecrawl. Raises if FlareSolverr is unavailable or fails.
    """
    flaresolverr_url = cfg.flaresolverr_url or None
    if not flaresolverr_url:
        raise RuntimeError("FlareSolverr is not configured (WEB_SEARCH_FLARESOLVERR_URL).")
    await _assert_url_allowed(url)
    fs_status, fs_headers, fs_html, resolved_url = await _flaresolverr_fetch(
        url,
        flaresolverr_url=flaresolverr_url,
        max_timeout_ms=cfg.flaresolverr_timeout_ms,
        http_timeout=max(cfg.http_timeout_seconds, cfg.flaresolverr_timeout_ms / 1000 + 10),
        max_bytes=cfg.max_download_bytes,
    )
    result = {
        "url": resolved_url,
        "status": fs_status,
        "content_type": "text/html",
        "text": fs_html,
        "bytes": None,
        "via": "flaresolverr",
        "blocked_detected": False,
    }
    # Acceptance and caching belong to page_acquire; a transport-level API
    # success can still be a challenge page.
    return result


# ---------------------------------------------------------------------------
# Firecrawl browser transport
# ---------------------------------------------------------------------------

async def _firecrawl_fetch(
    url: str,
    *,
    api_url: str,
    api_key: str,
    timeout_seconds: float,
    max_bytes: int = 0,
    output_format: str = "html",
) -> tuple[int, str, str, str | None, str]:
    """Scrape one URL through Firecrawl's synchronous v2 endpoint.

    HTML is the normal browser-page format. ``markdown`` is used only to recover
    a known document whose direct download returned an HTML challenge. The JSON
    envelope and extracted content both obey the configured download cap.
    """
    timeout_ms = max(1000, min(300000, int(timeout_seconds * 1000)))
    payload = {
        "url": url,
        "formats": [output_format],
        "onlyMainContent": False,
        "timeout": timeout_ms,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    http_timeout = timeout_ms / 1000 + 10

    async with _limit("firecrawl", cfg.max_concurrent_firecrawl):
        client = _backend_client()
        async with client.stream(
            "POST", api_url, json=payload, headers=headers, timeout=http_timeout
        ) as resp:
            chunks: list[bytes] = []
            # Firecrawl wraps the rendered page in JSON. Match the modest
            # protocol-overhead allowance used for FlareSolverr.
            response_limit = max_bytes + 1048576 if max_bytes else 0
            error_msg = (
                f"Firecrawl response for {url!r} exceeds the configured "
                f"{max_bytes}-byte download cap."
            )
            async for chunk in _iter_bounded_bytes(resp, response_limit, error_msg):
                chunks.append(chunk)
            response_status = resp.status_code

    raw_body = b"".join(chunks)
    try:
        response_data = json.loads(raw_body)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        if response_status < 200 or response_status >= 300:
            snippet = " ".join(raw_body.decode("utf-8", errors="replace").split())[:200]
            detail = f": {snippet}" if snippet else ""
            raise RuntimeError(f"Firecrawl returned HTTP {response_status}{detail}") from exc
        raise RuntimeError("Firecrawl returned invalid JSON.") from exc
    if not isinstance(response_data, dict):
        if response_status < 200 or response_status >= 300:
            raise RuntimeError(
                f"Firecrawl returned HTTP {response_status}: unexpected JSON payload"
            )
        raise RuntimeError("Firecrawl returned a JSON value that is not an object.")

    if response_status < 200 or response_status >= 300:
        message = str(response_data.get("error") or "unknown Firecrawl error")[:500]
        raise RuntimeError(f"Firecrawl returned HTTP {response_status}: {message}")
    if response_data.get("success") is not True:
        message = str(response_data.get("error") or "scrape was unsuccessful")[:500]
        raise RuntimeError(f"Firecrawl failed: {message}")

    data = response_data.get("data")
    if not isinstance(data, dict):
        raise RuntimeError("Firecrawl response did not contain a data object.")
    content = data.get(output_format)
    if not isinstance(content, str) or not content:
        raise RuntimeError(f"Firecrawl returned no {output_format} content.")
    if max_bytes and len(content.encode("utf-8")) > max_bytes:
        raise DownloadTooLargeError(
            f"Rendered response from {url!r} exceeds the configured "
            f"{max_bytes}-byte download cap."
        )

    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    # Only validate navigation/fetched URLs reported by Firecrawl, not
    # page-authored <meta property="og:url"> tags (which often point at
    # dev/staging hosts on legitimate public sites).
    for key in ("url", "sourceURL"):
        candidate = metadata.get(key)
        await _assert_fetched_url_allowed(
            candidate if isinstance(candidate, str) else None
        )
    resolved_url = _resolved_http_url(
        metadata.get("url"),
        _resolved_http_url(metadata.get("sourceURL"), url),
    )
    try:
        status = int(metadata.get("statusCode") or 200)
    except (TypeError, ValueError):
        status = 200
    content_type = str(
        metadata.get("contentType")
        or ("text/markdown" if output_format == "markdown" else "text/html")
    )
    title = metadata.get("title")
    title = title.strip() if isinstance(title, str) and title.strip() else None
    browser_error = _chromium_network_error_code(content) if output_format == "html" else None
    if browser_error:
        raise BrowserRenderError(
            f"Firecrawl's browser could not load {url!r} ({browser_error})."
        )
    return status, content_type, content, title, resolved_url


async def _render_with_firecrawl(url: str) -> dict:
    """Fetch rendered HTML through Firecrawl for page_acquire to assess."""
    api_url = cfg.firecrawl_api_url.strip()
    api_key = cfg.firecrawl_api_key.strip()
    if not api_url or not api_key:
        raise RuntimeError(
            "Firecrawl is not configured (set WEB_SEARCH_FIRECRAWL_API_KEY)."
        )

    await _assert_url_allowed(url)
    status, content_type, html, title, resolved_url = await _firecrawl_fetch(
        url,
        api_url=api_url,
        api_key=api_key,
        timeout_seconds=cfg.firecrawl_timeout_seconds,
        max_bytes=cfg.max_download_bytes,
    )
    result = {
        "url": resolved_url,
        "status": status,
        "content_type": content_type,
        "text": html,
        "bytes": None,
        "via": "firecrawl",
        "title": title,
        "blocked_detected": False,
    }
    # page_acquire applies the shared quality gate before caching this result.
    return result


async def _render_document_with_firecrawl(url: str) -> dict:
    """Recover text for a directly blocked document through Firecrawl's parser."""
    api_url = cfg.firecrawl_api_url.strip()
    api_key = cfg.firecrawl_api_key.strip()
    if not api_url or not api_key:
        raise RuntimeError(
            "Firecrawl is not configured (set WEB_SEARCH_FIRECRAWL_API_KEY)."
        )
    await _assert_url_allowed(url)
    status, _content_type, text, title, resolved_url = await _firecrawl_fetch(
        url,
        api_url=api_url,
        api_key=api_key,
        timeout_seconds=cfg.firecrawl_timeout_seconds,
        max_bytes=cfg.max_download_bytes,
        output_format="markdown",
    )
    if status >= 400:
        raise RuntimeError(f"Firecrawl received HTTP {status} for the document.")
    return {
        "url": resolved_url,
        "status": status,
        "content_type": "text/markdown",
        "text": text,
        "bytes": None,
        "via": "firecrawl",
        "title": title,
        "blocked_detected": False,
        "resource_kind": "document_text",
    }


# Shared by fetch_page and the Reddit helper (lives here, below both, so neither
# imports the other for it).
def _redact_backend_secrets(text: Any, *extra_secrets: str) -> str:
    """Redact backend credentials (API keys and URL-embedded userinfo/passwords)."""
    url_secrets: list[str] = []
    for endpoint in (
        cfg.flaresolverr_url,
        cfg.firecrawl_api_url,
        cfg.tika_url,
        cfg.classifier_api_url,
        cfg.reddit_archive_api_url,
    ):
        url_secrets.extend(url_credential_secrets(endpoint))
    return redact_secrets(
        text,
        *extra_secrets,
        *url_secrets,
        cfg.firecrawl_api_key,
        cfg.classifier_api_key,
        cfg.brave_api_key,
    )
