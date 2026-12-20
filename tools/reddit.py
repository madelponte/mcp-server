"""
Reddit helper for `fetch_page`.

Reddit is no longer a normal web page: anonymous `.json` is refused, old.reddit
is login-walled, and www.reddit.com HTML sits behind a bot challenge. This
module acquires Reddit posts, comment trees, and listings through the sources
that still work, in order: authenticated OAuth JSON (when configured), the
Arctic Shift archive, then, for individual posts, Brave search-index excerpts
and oEmbed metadata. Every source is compacted to one shared shape (`post` +
`comments`, or `items`). Reddit's RSS feeds are retired and never requested.

This is not a registered MCP tool. `fetch_page` routes a Reddit content URL
here (`is_reddit_url`), calls `acquire_reddit`, and applies its usual
`query=` / `offset` / truncation handling to the result, using
`reddit_query_text` for `query=`, `reddit_coverage` for the structured
`reddit_coverage` field, and `reddit_source_url` / `reddit_notes` for the
payload's URL and model-facing caveats. `RedditPostDeletedError` means the
post is gone and no copy survives.
"""

from http import cookiejar
import json
import logging
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, NamedTuple
from urllib.parse import parse_qsl, unquote, urlencode, urlparse, urlunparse

import anyio
import httpx
from config import web_search_settings as cfg
from .cache import TTLCache
from .http_pool import AsyncClientPool, RequestQueue
from .serialize import to_json
from .page_acquire import UnexpectedResourceHTMLError, acquire_page as _acquire_page
from .web_fetch import (
    _NullCookiePolicy,
    _decode_body,
    _iter_bounded_bytes,
    _redact_backend_secrets,
    _utf8_byte_size_exceeds,
)
from .web_search import (
    _brave_cfg_kwargs,
    _brave_query,
)


log = logging.getLogger(__name__)

_client_pool = AsyncClientPool("Reddit", log=log)
_http_clients = _client_pool.clients


def _http_client() -> httpx.AsyncClient:
    verify_ssl = cfg.verify_ssl
    return _client_pool.get(
        verify_ssl,
        lambda: httpx.AsyncClient(
            verify=verify_ssl,
            cookies=cookiejar.CookieJar(policy=_NullCookiePolicy()),
        ),
    )


async def close_clients() -> None:
    """Close every pooled Reddit/archive client and drop the pool."""
    await _client_pool.aclose()


def _cache_if_fits(cache: TTLCache, key: str, value: Any, size_text: str) -> None:
    """Store ``value`` in ``cache`` only when ``size_text`` fits within cache_max_item_bytes."""
    limit = cfg.cache_max_item_bytes
    if limit > 0 and _utf8_byte_size_exceeds(size_text, limit):
        return
    cache.set(key, value)


def _cache_reddit_archive(cache_key: str, result: tuple[dict, Any]) -> None:
    """Cache an archive result only when it fits within cache_max_item_bytes."""
    _cache_if_fits(_reddit_archive_cache, cache_key, result, to_json(result[1]))


# ---------------------------------------------------------------------------
# Source chain
#
# Authenticated JSON is the only complete source, but Reddit stopped granting
# new Data API access on 2026-10-31 and closes the public API in March 2027.
# Anonymous access is shrinking: `.json` returns 403, old.reddit redirects
# logged-out visitors to a login page, www.reddit.com HTML sits behind a
# "prove your humanity" challenge even for a headless browser, and RSS feeds
# are retired (they answer 429 or an empty 404 Atom feed), so they are never
# requested. The anonymous chain is therefore: the Arctic Shift archive
# (third-party; its ingestion can lag days behind Reddit, see the freshness
# check below), then (for posts) Brave's search-index excerpts plus official
# oEmbed metadata.
# ---------------------------------------------------------------------------

# Hosts that serve Reddit posts and listings. Other *.reddit.com hosts
# (developers., support., redditinc. …) are ordinary sites and must use the
# normal page-acquisition path.
_REDDIT_CONTENT_HOSTS = frozenset({
    "reddit.com",
    "www.reddit.com",
    "old.reddit.com",
    "new.reddit.com",
    "np.reddit.com",
    "m.reddit.com",
    "i.reddit.com",
    "sh.reddit.com",
    "amp.reddit.com",
})

# Post shortlink hosts: https://redd.it/<id> 301s to www.reddit.com/comments/<id>,
# whose HTML is a bot challenge. fetch_page expands these to the canonical post
# URL and sends them through the Reddit source chain instead of a browser. Media
# hosts (i.redd.it, v.redd.it) are ordinary files and are not included.
_REDDIT_SHORTLINK_HOSTS = frozenset({"redd.it", "www.redd.it"})
_REDDIT_SHORTLINK_PATH_RE = re.compile(r"^/(?P<id>[a-z0-9]{1,13})/?$", re.I)

# Body/title placeholders Reddit leaves when a post or its text is gone.
_REDDIT_DELETED_MARKERS = frozenset({"[deleted]", "[removed]"})

# Listing sort suffixes the archive cannot reproduce (it returns newest first).
_REDDIT_LISTING_SORTS = frozenset({
    "hot", "new", "top", "rising", "controversial", "best",
})
# Archive `fields=` is a strict whitelist: one unsupported name rejects the
# whole request. These were verified against the live API on 2026-11-16
# (`permalink`, `_meta`, `removed_by_category`, `is_self`, and `parent_id` are
# not accepted). Single-post lookups omit `fields=` to get the full record.
_ARCHIVE_POST_LISTING_FIELDS = (
    "id,title,author,subreddit,score,num_comments,created_utc,url,selftext,"
    "over_18,link_flair_text"
)
_ARCHIVE_COMMENT_LISTING_FIELDS = "id,author,body,created_utc,link_id,subreddit,score"
# Per-item text excerpt in archived listings; the full thread is one fetch away.
_ARCHIVE_LISTING_EXCERPT_CHARS = 300

# Compacted archive results, keyed by archive request URL, so paging through a
# long thread with `offset` (or a re-fetch) does not re-download it.
_reddit_archive_cache = TTLCache(cfg.cache_ttl_seconds, cfg.cache_max_entries)
_reddit_oauth_cache = TTLCache(cfg.cache_ttl_seconds, cfg.cache_max_entries)


class RedditPostDeletedError(RuntimeError):
    """The post was deleted/removed and no copy of its content survives."""


class RedditAcquisition(NamedTuple):
    """One Reddit acquisition: what was fetched, from where, and how it went."""

    fetched: dict
    compact: Any
    # "oauth", "archive", "brave", or "oembed".
    source: str
    trace: list[str]
    # Archive record types ("posts"/"comments") whose current freshness
    # observation, if stale, should be surfaced in the note.
    archive_kinds: tuple[str, ...] = ()
    # The archive answered but had no copy of the post.
    archive_missed: bool = False

_REDDIT_POST_ID_RE = re.compile(
    r"^/(?:(?:r|user|u)/[^/]+/)?comments/(?P<id>[a-z0-9]+)(?=/|$)"
    r"(?:/(?P<slug>[^/]+))?",
    re.I,
)
_REDDIT_SUBREDDIT_RE = re.compile(r"^/r/(?P<sub>[^/]+)", re.I)
# Brave allows 75 words; leave room for the site:/subreddit prefix.
_REDDIT_SEARCH_MAX_TITLE_WORDS = 60

_REDDIT_TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
_MAX_REDDIT_REDIRECTS = 5
_reddit_access_token: str | None = None
_reddit_access_token_expires_at = 0.0
_reddit_access_token_credentials: tuple[str, str] | None = None
_reddit_token_lock = anyio.Lock()


def _invalidate_reddit_token() -> None:
    global _reddit_access_token
    global _reddit_access_token_expires_at
    global _reddit_access_token_credentials
    _reddit_access_token = None
    _reddit_access_token_expires_at = 0.0
    _reddit_access_token_credentials = None


class _RedditRequestQueue(RequestQueue):
    """Serialize Reddit acquisitions and leave a quiet period between them.

    Reddit's anonymous endpoints and the archive throttle bursts aggressively on
    hosted IPs. One slot covers the complete fallback chain so concurrent tool
    calls do not each fan out into archive, oEmbed, and Brave requests at once.
    """

    async def acquire(self, url: str) -> "RedditAcquisition":
        # A cached OAuth or archive result makes no upstream request, so it
        # neither waits for nor consumes the quiet period.
        cached = _reddit_cached_result(url)
        if cached is not None:
            return cached
        delay = cfg.reddit_request_delay_seconds
        if delay <= 0:
            return await _acquire_reddit_unqueued(url)

        async with self._lock:
            # Re-check after acquiring the lock in case an earlier concurrent
            # waiter populated the cache while we waited.
            cached = _reddit_cached_result(url)
            if cached is not None:
                return cached
            await self._wait(delay)
            try:
                return await _acquire_reddit_unqueued(url)
            finally:
                self._last_at = time.monotonic()


_reddit_request_queue = _RedditRequestQueue()


def is_reddit_url(url: str) -> bool:
    """Whether a URL targets a Reddit content host (posts, comments, listings)."""
    try:
        p = urlparse(url)
    except Exception:
        return False
    # Compare the parsed hostname (not the netloc, which carries any port)
    # against an explicit allowlist. A suffix match would also capture
    # look-alikes like `notreddit.com` and documentation hosts such as
    # `developers.reddit.com`, which are normal pages, not Reddit content.
    return (p.hostname or "").lower() in _REDDIT_CONTENT_HOSTS


def is_reddit_shortlink(url: str) -> bool:
    """Whether a URL is on a Reddit post shortlink host (redd.it)."""
    try:
        return (urlparse(url).hostname or "").lower() in _REDDIT_SHORTLINK_HOSTS
    except Exception:
        return False


def expand_reddit_shortlink(url: str) -> str | None:
    """Map ``https://redd.it/<id>`` to its canonical post URL, else None.

    Done locally rather than by following the redirect: the redirect target is
    www.reddit.com HTML, which only serves a bot challenge.
    """
    if not is_reddit_shortlink(url):
        return None
    match = _REDDIT_SHORTLINK_PATH_RE.match(urlparse(url).path or "")
    if not match:
        return None
    return f"https://www.reddit.com/comments/{match.group('id').lower()}/"


def _reddit_clean_path(url: str) -> str:
    """Strip a Reddit representation suffix and return its canonical path."""
    path = urlparse(url).path or "/"
    # `.rss` is still stripped so a pasted feed URL maps to its post/listing.
    for suffix in (".json", ".rss"):
        if path.lower().endswith(suffix):
            path = path[: -len(suffix)]
            break
    return path


def _is_reddit_post_url(url: str) -> bool:
    return _reddit_post_id(url) is not None


def _reddit_post_id(url: str) -> str | None:
    """Return the lowercase base-36 submission id of a Reddit post URL."""
    if not is_reddit_url(url):
        return None
    match = _REDDIT_POST_ID_RE.search(_reddit_clean_path(url))
    return match.group("id").lower() if match else None


def _reddit_subreddit(url: str) -> str | None:
    match = _REDDIT_SUBREDDIT_RE.match(_reddit_clean_path(url))
    return match.group("sub") if match else None


def _reddit_search_query(url: str, title: str | None) -> str | None:
    """Build a Brave query that should surface one specific Reddit post.

    The post title (from oEmbed) is the best key; the URL slug is a lossy
    fallback (Reddit truncates and strips it). Without either there is nothing
    a search index can match on, so return None.
    """
    words = (title or "").split()
    if not words:
        match = _REDDIT_POST_ID_RE.search(_reddit_clean_path(url))
        slug = match.group("slug") if match else None
        words = unquote(slug or "").replace("_", " ").split()
    if not words:
        return None
    parts = ["site:reddit.com"]
    subreddit = _reddit_subreddit(url)
    if subreddit:
        parts.append(f"r/{subreddit}")
    parts.extend(words[:_REDDIT_SEARCH_MAX_TITLE_WORDS])
    return " ".join(parts)[:590]


def _reddit_oauth_url(url: str) -> str:
    """Build the OAuth Data API URL corresponding to a public Reddit URL."""
    parsed = urlparse(url)
    path = _reddit_clean_path(url).rstrip("/") or "/"
    params = dict(parse_qsl(parsed.query, keep_blank_values=True))
    params["raw_json"] = "1"
    if _is_reddit_post_url(url):
        params.setdefault("limit", "500")
    return urlunparse(("https", "oauth.reddit.com", path, "", urlencode(params), ""))


def _reddit_oembed_url(url: str) -> str:
    """Metadata-only fallback when Reddit's post/comments JSON is blocked."""
    p = urlparse(url)
    path = _reddit_clean_path(url)
    # oEmbed identifies the submission from its path. Omitting context/sort/share
    # parameters canonicalizes the fallback cache key across URL variants.
    post_url = urlunparse((p.scheme or "https", "www.reddit.com", path, "", "", ""))
    return "https://www.reddit.com/oembed?" + urlencode({"url": post_url})


def _compact_reddit_json(data: Any) -> Any:
    """Compact Reddit's verbose post+comments JSON to just what the model needs."""
    try:
        if isinstance(data, list) and len(data) == 2:
            post_listing, comments_listing = data

            def child_of(listing):
                return (listing or {}).get("data", {}).get("children", []) or []

            post = None
            kids = child_of(post_listing)
            if kids:
                pd = kids[0].get("data", {})
                post = {
                    "title": pd.get("title"),
                    "author": pd.get("author"),
                    "subreddit": pd.get("subreddit"),
                    "score": pd.get("score"),
                    "num_comments": pd.get("num_comments"),
                    "permalink": pd.get("permalink"),
                    "url": pd.get("url"),
                    "selftext": pd.get("selftext"),
                    "created_utc": pd.get("created_utc"),
                }

            comments = []
            more_children = 0

            def walk(node, depth=0):
                nonlocal more_children
                if not isinstance(node, dict):
                    return
                kind = node.get("kind")
                d = node.get("data") or {}
                if kind == "more":
                    more_children += len(d.get("children") or [])
                    return
                if kind == "t1":
                    comment = {
                        "author": d.get("author"),
                        "score": d.get("score"),
                        "depth": depth,
                        "body": d.get("body"),
                    }
                    # The short base-36 id lets a comment be linked as
                    # <post permalink><id>/ without a long per-comment URL.
                    if isinstance(d.get("id"), str) and d["id"]:
                        comment = {"id": d["id"], **comment}
                    comments.append(comment)
                    replies = d.get("replies")
                    if isinstance(replies, dict):
                        for c in (replies.get("data") or {}).get("children", []) or []:
                            walk(c, depth + 1)

            for c in child_of(comments_listing):
                walk(c, 0)

            result = {
                "post": post,
                "comments": comments,
                "comments_returned": len(comments),
            }
            if post and post.get("num_comments") is not None:
                result["comments_reported"] = post["num_comments"]
                result["comments_incomplete"] = len(comments) < post["num_comments"]
            if more_children:
                result["more_children"] = more_children
            return result

        if isinstance(data, dict) and data.get("kind") == "Listing":
            children = (data.get("data") or {}).get("children") or []
            items: list[dict] = []
            for node in children:
                if not isinstance(node, dict):
                    continue
                kind = node.get("kind")
                d = node.get("data") or {}
                if not isinstance(d, dict):
                    continue
                if kind == "t3":
                    item: dict[str, Any] = {
                        "id": d.get("id"),
                        "title": d.get("title"),
                        "author": d.get("author"),
                        "subreddit": d.get("subreddit"),
                        "score": d.get("score"),
                        "num_comments": d.get("num_comments"),
                        "permalink": d.get("permalink"),
                        "url": d.get("url"),
                        "created_utc": d.get("created_utc"),
                    }
                    selftext = d.get("selftext")
                    if isinstance(selftext, str) and selftext.strip():
                        item["text"] = selftext
                    items.append({k: v for k, v in item.items() if v is not None})
                elif kind == "t1":
                    item = {
                        "id": d.get("id"),
                        "title": d.get("link_title"),
                        "author": d.get("author"),
                        "subreddit": d.get("subreddit"),
                        "score": d.get("score"),
                        "permalink": d.get("permalink"),
                        "body": d.get("body"),
                        "created_utc": d.get("created_utc"),
                    }
                    items.append({k: v for k, v in item.items() if v is not None})
            return {"items": items, "items_returned": len(items)}
    except Exception:
        pass
    return data


async def _reddit_token() -> str:
    """Return a cached application-only Reddit OAuth token."""
    global _reddit_access_token
    global _reddit_access_token_expires_at
    global _reddit_access_token_credentials

    client_id = cfg.reddit_client_id.strip()
    client_secret = cfg.reddit_client_secret.strip()
    user_agent = cfg.reddit_user_agent.strip()
    missing = [
        name
        for name, value in (
            ("WEB_SEARCH_REDDIT_CLIENT_ID", client_id),
            ("WEB_SEARCH_REDDIT_CLIENT_SECRET", client_secret),
            ("WEB_SEARCH_REDDIT_USER_AGENT", user_agent),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            "Incomplete Reddit OAuth configuration: " + ", ".join(missing)
        )

    credentials = (client_id, client_secret)
    if (
        _reddit_access_token
        and _reddit_access_token_credentials == credentials
        and time.monotonic() < _reddit_access_token_expires_at - 30
    ):
        return _reddit_access_token

    async with _reddit_token_lock:
        if (
            _reddit_access_token
            and _reddit_access_token_credentials == credentials
            and time.monotonic() < _reddit_access_token_expires_at - 30
        ):
            return _reddit_access_token

        client = _http_client()
        try:
            response = await client.post(
                _REDDIT_TOKEN_URL,
                auth=(client_id, client_secret),
                data={"grant_type": "client_credentials"},
                headers={"User-Agent": user_agent, "Accept": "application/json"},
                timeout=cfg.http_timeout_seconds,
            )
        except httpx.RequestError as exc:
            raise RuntimeError(
                f"Reddit OAuth network error: {exc.__class__.__name__} - {str(exc)[:200]}"
            ) from exc
        if response.status_code >= 400:
            # Distinguish auth failures from other server errors
            if response.status_code in (401, 403):
                raise RuntimeError(
                    f"Reddit OAuth authentication failed (HTTP {response.status_code}). "
                    "Check that client_id and client_secret are correct and the app is approved."
                )
            raise RuntimeError(
                f"Reddit OAuth token endpoint returned HTTP {response.status_code}"
            )
        try:
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("not a JSON object")
            raw_token = data.get("access_token")
            expires_in = max(60, int(data.get("expires_in", 3600)))
        except Exception as exc:
            raise RuntimeError("Reddit OAuth token endpoint returned invalid JSON") from exc
        if not isinstance(raw_token, str) or not raw_token.strip():
            raise RuntimeError("Reddit OAuth token endpoint returned an empty access token")
        token = raw_token.strip()

        _reddit_access_token = token
        _reddit_access_token_expires_at = time.monotonic() + expires_in
        _reddit_access_token_credentials = credentials
        return token


def _redirect_keeps_credentials_safe(current: httpx.URL, target: httpx.URL) -> bool:
    """Whether credentials sent to ``current`` may be resent to same-host ``target``.

    Only the same scheme and port qualify, plus the standard http→https upgrade
    on default ports (which ``httpx.URL.port`` reports as None).
    """
    if (current.scheme, current.port) == (target.scheme, target.port):
        return True
    return (
        current.scheme == "http"
        and target.scheme == "https"
        and current.port is None
        and target.port is None
    )


async def _stream_reddit_host(
    url: str,
    *,
    allowed_host: str,
    allowed_schemes: tuple[str, ...],
    headers: dict[str, str],
    label: str,
    auth: tuple[str, str] | None = None,
    cap_error_body: int = 0,
) -> tuple[int, dict[str, str], bytes, str]:
    """Stream GET ``url`` following same-host redirects under the download byte cap.

    A request carrying credentials also refuses a redirect that would resend them
    over cleartext http or to another port.
    """
    current = url
    client = _http_client()
    stream_kwargs: dict[str, Any] = {
        "headers": headers,
        "timeout": cfg.http_timeout_seconds,
    }
    if auth is not None:
        stream_kwargs["auth"] = auth
    has_credentials = auth is not None or "Authorization" in headers

    for _ in range(_MAX_REDDIT_REDIRECTS + 1):
        async with client.stream("GET", current, **stream_kwargs) as response:
            location = response.headers.get("location")
            if response.is_redirect and location:
                next_url = str(response.url.join(location))
                parsed_next = urlparse(next_url)
                if (
                    parsed_next.scheme not in allowed_schemes
                    or (parsed_next.hostname or "").lower() != allowed_host
                ):
                    raise RuntimeError(
                        f"{label} redirected to unexpected host: {next_url}"
                    )
                if has_credentials and not _redirect_keeps_credentials_safe(
                    response.url, httpx.URL(next_url)
                ):
                    raise RuntimeError(
                        f"{label} redirect refused: it would resend credentials "
                        "over http or to another port"
                    )
                current = next_url
                continue
            status = response.status_code
            resp_headers = {k.lower(): v for k, v in response.headers.items()}
            if status >= 400 and cap_error_body > 0:
                body = b""
                async for chunk in response.aiter_bytes():
                    body += chunk
                    if len(body) > cap_error_body:
                        break
                return status, resp_headers, body, current
            chunks: list[bytes] = []
            error_msg = (
                f"{label} response exceeds the {cfg.max_download_bytes}-byte "
                "WEB_SEARCH_MAX_DOWNLOAD_BYTES cap."
            )
            async for chunk in _iter_bounded_bytes(
                response, cfg.max_download_bytes, error_msg
            ):
                chunks.append(chunk)
            return status, resp_headers, b"".join(chunks), current
    raise RuntimeError(f"{label} exceeded {_MAX_REDDIT_REDIRECTS} redirects")


async def _fetch_reddit_oauth(url: str) -> dict:
    """Fetch one Reddit JSON representation using application-only OAuth."""
    token = await _reddit_token()
    headers = {
        "Authorization": f"Bearer {token}",
        "User-Agent": cfg.reddit_user_agent.strip(),
        "Accept": "application/json",
    }
    status, resp_headers, body, current = await _stream_reddit_host(
        _reddit_oauth_url(url),
        allowed_host="oauth.reddit.com",
        allowed_schemes=("https",),
        headers=headers,
        label="Reddit OAuth",
    )
    if status == 401:
        _invalidate_reddit_token()
    if status >= 400:
        raise RuntimeError(f"Reddit OAuth JSON returned HTTP {status}")
    ctype = resp_headers.get("content-type", "application/json")
    return {
        "url": current,
        "status": status,
        "content_type": ctype,
        "text": _decode_body(body, ctype),
        "bytes": None,
        "via": "reddit_oauth",
        "blocked_detected": False,
    }


def _reddit_oauth_requested() -> bool:
    return any(
        value.strip()
        for value in (
            cfg.reddit_client_id,
            cfg.reddit_client_secret,
            cfg.reddit_user_agent,
        )
    )


def _reddit_failure_trace(name: str, exc: BaseException) -> str:
    """Bound one provider failure so a debug note cannot dominate the result."""
    detail = " ".join((str(exc).strip() or type(exc).__name__).split())
    if len(detail) > 500:
        detail = detail[:497] + "..."
    return f"{name} failed ({detail})"


def _brave_configured() -> bool:
    return bool(cfg.brave_api_key.strip() and cfg.brave_api_url.strip())


_REDDIT_NOT_FOUND_MESSAGE = (
    "Reddit reports that this post does not exist: it was deleted, or the "
    "URL is wrong. No archived copy is available."
)


async def _fetch_reddit_oembed(url: str) -> tuple[dict, dict]:
    """Fetch Reddit's official oEmbed record (title/author, no body) for a post."""
    try:
        fetched = await _acquire_page(_reddit_oembed_url(url))
    except UnexpectedResourceHTMLError as exc:
        if exc.status == 404:
            raise RedditPostDeletedError(_REDDIT_NOT_FOUND_MESSAGE) from exc
        raise RuntimeError(f"HTTP {exc.status}") from exc
    if fetched.get("status") == 404:
        raise RedditPostDeletedError(_REDDIT_NOT_FOUND_MESSAGE)
    if fetched.get("status", 0) >= 400:
        raise RuntimeError(f"HTTP {fetched['status']}")
    data = json.loads(fetched.get("text") or "")
    if not isinstance(data, dict):
        raise RuntimeError("oEmbed response was not a JSON object")
    if _reddit_text_gone(data.get("title")):
        raise RedditPostDeletedError(_REDDIT_DELETED_MESSAGE)
    return fetched, data


# ---------------------------------------------------------------------------
# Arctic Shift archive
# ---------------------------------------------------------------------------

_ARCHIVE_USER_AGENT = "mcp-server-fetch_page/1.0 (Reddit archive client)"
_REDDIT_DELETED_MESSAGE = (
    "This Reddit post was deleted or removed, and no archived copy of its "
    "content is available."
)


def _reddit_text_gone(value: Any) -> bool:
    """Whether a Reddit text field is empty or a deletion placeholder."""
    if not isinstance(value, str):
        return value is None
    text = value.strip()
    return not text or text in _REDDIT_DELETED_MARKERS


def _iso_utc(timestamp: Any) -> str | None:
    try:
        return (
            datetime.fromtimestamp(float(timestamp), timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z")
        )
    except (TypeError, ValueError, OverflowError, OSError):
        return None


class _ArchiveTimeoutError(RuntimeError):
    """The archive's own query timed out; it usually succeeds on a retry."""


class _ArchiveMissError(RuntimeError):
    """The archive answered but holds no copy of the post (not evidence of deletion)."""


# The archive's query engine reports an internal timeout ("Timeout. Maybe slow
# down a bit") on cold queries, as HTTP 422 or as HTTP 200 with `data: null`.
# Observed on 2026-11-16, an identical request usually succeeded moments later.
_ARCHIVE_TIMEOUT_RETRY_SECONDS = 1.0


def _archive_error_text(body: bytes) -> str | None:
    try:
        parsed = json.loads(body)
    except ValueError:
        return None
    if isinstance(parsed, dict) and parsed.get("error"):
        return " ".join(str(parsed["error"]).split())[:200]
    return None


def _raise_archive_error(error: str, prefix: str) -> None:
    message = f"{prefix}archive error: {error}"
    if "timeout" in error.lower():
        raise _ArchiveTimeoutError(message)
    raise RuntimeError(message)


async def _reddit_archive_get(path: str, params: dict) -> tuple[str, Any]:
    """GET one Arctic Shift endpoint; return (request URL, the `data` member).

    The API reports some failures ("Timeout. Maybe slow down a bit", an invalid
    `fields=` name) as a JSON `error` string, with HTTP 200 or 4xx, so that is
    treated as a failure exactly like an HTTP error. An archive-side timeout is
    retried once after a short pause.
    """
    try:
        return await _reddit_archive_get_once(path, params)
    except _ArchiveTimeoutError:
        await anyio.sleep(_ARCHIVE_TIMEOUT_RETRY_SECONDS)
        return await _reddit_archive_get_once(path, params)


def _archive_public_base() -> str:
    """The archive base URL with any userinfo removed (safe to log or key on)."""
    base = urlparse(cfg.reddit_archive_api_url.strip().rstrip("/"))
    return base._replace(netloc=base.netloc.rsplit("@", 1)[-1]).geturl()


async def _reddit_archive_get_once(path: str, params: dict) -> tuple[str, Any]:
    base = urlparse(cfg.reddit_archive_api_url.strip().rstrip("/"))
    auth = (
        (unquote(base.username or ""), unquote(base.password or ""))
        if base.username is not None or base.password is not None
        else None
    )
    # Use Basic auth separately so neither provenance nor HTTP URLs include userinfo.
    public_base = _archive_public_base()
    request_url = f"{public_base}{path}?{urlencode(params)}"
    headers = {"User-Agent": _ARCHIVE_USER_AGENT, "Accept": "application/json"}
    try:
        status, resp_headers, raw_body, _current = await _stream_reddit_host(
            request_url,
            allowed_host=(base.hostname or "").lower(),
            allowed_schemes=("http", "https"),
            headers=headers,
            label="Archive",
            auth=auth,
            cap_error_body=4096,
        )
    except httpx.RequestError as exc:
        raise RuntimeError(
            f"network error: {exc.__class__.__name__} - {str(exc)[:200]}"
        ) from exc
    if status >= 400:
        detail = f"HTTP {status}"
        reset = resp_headers.get("x-ratelimit-reset")
        if status == 429 and reset:
            detail += f", rate limit resets in {reset}s"
        error = _archive_error_text(raw_body)
        if error:
            _raise_archive_error(error, f"{detail}, ")
        raise RuntimeError(detail)
    try:
        body = json.loads(raw_body)
    except ValueError as exc:
        raise RuntimeError("response was not valid JSON") from exc
    if not isinstance(body, dict):
        raise RuntimeError("response was not a JSON object")
    if body.get("error"):
        _raise_archive_error(" ".join(str(body["error"]).split())[:200], "")
    return request_url, body.get("data")


def _archive_fetched(request_url: str) -> dict:
    return {
        "url": request_url,
        "status": 200,
        "content_type": "application/json",
        "text": None,
        "bytes": None,
        "via": "arctic_shift",
        "blocked_detected": False,
    }


# ---------------------------------------------------------------------------
# Archive freshness
#
# Arctic Shift is not always near real time: on 2026-12-17 its ingestion stopped
# for days while older records stayed available. A quiet subreddit, a narrow
# search, or an old post's `archived_at` cannot tell an outage from a lull, so
# lag is measured from the newest *global* record of a type ("posts" or
# "comments"). One observation per (archive endpoint, record type) is cached for
# `reddit_archive_freshness_check_seconds`; concurrent checks are coalesced and
# bounded by `reddit_archive_freshness_timeout_seconds`. Checks run only after an
# archive post miss or for a listing whose newest item is already older than the
# lag threshold, never on a cache hit. A failed check is cached as "unknown",
# which never produces a stale or a healthy claim.
# ---------------------------------------------------------------------------

_ARCHIVE_FRESHNESS_PATHS = {
    "posts": "/posts/search",
    "comments": "/comments/search",
}


@dataclass(frozen=True)
class _FreshnessObservation:
    checked_at: float  # _freshness_clock() at the check
    latest_utc: float | None  # newest global record; None = freshness unknown


_archive_freshness: dict[tuple[str, str], _FreshnessObservation] = {}
_archive_freshness_locks: dict[tuple[str, str], anyio.Lock] = {}


def _utc_now() -> float:
    return time.time()


def _freshness_clock() -> float:
    return time.monotonic()


def _freshness_enabled() -> bool:
    return cfg.reddit_archive_freshness_check_seconds > 0 and bool(
        cfg.reddit_archive_api_url.strip()
    )


def _freshness_key(kind: str) -> tuple[str, str]:
    return (_archive_public_base(), kind)


def _current_archive_freshness(kind: str) -> _FreshnessObservation | None:
    """The cached observation for ``kind`` if it is still current; no network."""
    if not _freshness_enabled():
        return None
    observation = _archive_freshness.get(_freshness_key(kind))
    if observation is None:
        return None
    if _freshness_clock() - observation.checked_at >= cfg.reddit_archive_freshness_check_seconds:
        return None
    return observation


async def _probe_archive_latest(kind: str) -> float | None:
    """Return the newest global ``created_utc`` for ``kind``, or None if unknown."""
    try:
        with anyio.fail_after(cfg.reddit_archive_freshness_timeout_seconds):
            _url, data = await _reddit_archive_get_once(
                _ARCHIVE_FRESHNESS_PATHS[kind],
                {"sort": "desc", "limit": 3, "fields": "id,created_utc"},
            )
    except Exception as exc:  # includes TimeoutError from fail_after
        log.info(
            "Reddit archive %s freshness check failed: %s",
            kind,
            _redact_backend_secrets(_reddit_failure_trace("check", exc)),
        )
        return None
    if not isinstance(data, list):
        return None
    stamps = [
        _sort_timestamp(item.get("created_utc"))
        for item in data
        if isinstance(item, dict)
    ]
    latest = max(stamps, default=0.0)
    return latest if latest > 0 else None


async def _check_archive_freshness(kind: str) -> _FreshnessObservation | None:
    """Return a current observation for ``kind``, probing the archive at most once.

    Concurrent callers for the same endpoint and type share one probe.
    """
    if not _freshness_enabled():
        return None
    current = _current_archive_freshness(kind)
    if current is not None:
        return current
    key = _freshness_key(kind)
    lock = _archive_freshness_locks.setdefault(key, anyio.Lock())
    async with lock:
        current = _current_archive_freshness(kind)
        if current is not None:
            return current
        latest = await _probe_archive_latest(kind)
        observation = _FreshnessObservation(_freshness_clock(), latest)
        _archive_freshness[key] = observation
        return observation


def _archive_lag_seconds(observation: _FreshnessObservation | None) -> float | None:
    """Seconds the archive lags real time, or None when freshness is unknown."""
    if observation is None or observation.latest_utc is None:
        return None
    return max(0.0, _utc_now() - observation.latest_utc)


def _archive_is_stale(observation: _FreshnessObservation | None) -> bool:
    lag = _archive_lag_seconds(observation)
    return lag is not None and lag > cfg.reddit_archive_lag_warning_seconds


def _describe_lag(seconds: float) -> str:
    hours = seconds / 3600
    if hours < 48:
        rounded = max(1, round(hours))
        unit = "hour" if rounded == 1 else "hours"
        return f"about {rounded} {unit}"
    return f"about {round(hours / 24, 1):g} days"


def _invalidate_contradicted_freshness(kind: str, observed_utc: float) -> None:
    """Drop a cached observation proved outdated by a newer live archive item.

    A single item is a lower bound, not the global maximum, so we never store
    it as the global newest timestamp; we only clear an older observation that
    would otherwise contradict this response.
    """
    if not _freshness_enabled() or observed_utc <= 0:
        return
    key = _freshness_key(kind)
    current = _current_archive_freshness(kind)
    if (
        current is not None
        and current.latest_utc is not None
        and observed_utc > current.latest_utc
    ):
        _archive_freshness.pop(key, None)


def _max_archive_tree_created_utc(nodes: list[Any]) -> float:
    """Newest ``created_utc`` across an archive comment tree."""
    newest = 0.0
    stack = list(nodes)
    while stack:
        node = stack.pop()
        if not isinstance(node, dict):
            continue
        data = node.get("data") if isinstance(node.get("data"), dict) else None
        if data is None:
            continue
        if node.get("kind") == "t1":
            newest = max(newest, _sort_timestamp(data.get("created_utc")))
            replies = data.get("replies")
            if isinstance(replies, dict):
                children = (replies.get("data") or {}).get("children")
                if isinstance(children, list):
                    stack.extend(children)
    return newest


def _stale_archive_note(kind: str, context: str) -> str | None:
    """A model-facing lag warning from the current observation (no network)."""
    observation = _current_archive_freshness(kind)
    if not _archive_is_stale(observation):
        return None
    assert observation is not None and observation.latest_utc is not None
    singular = "post" if kind == "posts" else "comment"
    lag = _archive_lag_seconds(observation) or 0.0
    return (
        f"Arctic Shift's newest archived {singular} anywhere is from "
        f"{_iso_utc(observation.latest_utc)} ({_describe_lag(lag)} ago), so the "
        f"archive is behind real time and {context}"
    )


def _listing_needs_freshness_check(newest: float | None) -> bool:
    """Whether a listing's newest item is too old to prove the archive is current."""
    if newest is None or newest <= 0:
        return True
    return _utc_now() - newest > cfg.reddit_archive_lag_warning_seconds


async def _archive_gather(requests: dict[str, tuple[str, dict]]) -> dict[str, Any]:
    """Run independent archive requests together; failures become exceptions."""
    results: dict[str, Any] = {}

    async def run_one(key: str, path: str, params: dict) -> None:
        try:
            results[key] = await _reddit_archive_get(path, params)
        except Exception as exc:  # collected per request, never cancels siblings
            results[key] = exc

    async with anyio.create_task_group() as tg:
        for key, (path, params) in requests.items():
            tg.start_soon(run_one, key, path, params)
    return results


async def _fetch_reddit_archive_post(url: str) -> tuple[dict, dict]:
    """Return the archived post and comment tree in the compact Reddit shape.

    Raises RuntimeError when the archive has no copy yet (so later fallbacks
    run) and RedditPostDeletedError when its copy has no surviving content.
    """
    post_id = _reddit_post_id(url)
    if not post_id:
        raise RuntimeError("no submission id in the URL")
    limit = cfg.reddit_archive_max_comments
    cache_key = _archive_post_cache_key(post_id)
    cached = _reddit_archive_cache.get(cache_key)
    if cached is not None:
        return cached

    results = await _archive_gather({
        # No `fields=`: permalink, _meta, and removed_by_category are needed
        # but are not accepted by the field whitelist.
        "post": ("/posts/ids", {"ids": post_id}),
        "tree": ("/comments/tree", {"link_id": f"t3_{post_id}", "limit": limit}),
    })
    post_result = results["post"]
    if isinstance(post_result, Exception):
        raise post_result
    post_url, posts = post_result
    if not isinstance(posts, list):
        raise RuntimeError("expected an array in archive post data")
    if not posts:
        raise _ArchiveMissError(f"archive has no copy of post {post_id}")
    if not isinstance(posts[0], dict):
        raise RuntimeError("archive returned an unexpected post item")
    post = posts[0]
    _invalidate_contradicted_freshness("posts", _sort_timestamp(post.get("created_utc")))
    if _reddit_text_gone(post.get("title")) and _reddit_text_gone(post.get("selftext")):
        raise RedditPostDeletedError(_REDDIT_DELETED_MESSAGE)

    tree_result = results["tree"]
    tree_error: Exception | None = None
    tree = []
    if isinstance(tree_result, Exception):
        tree_error = tree_result
    elif not isinstance(tree_result[1], list):
        tree_error = RuntimeError("expected an array in archive comment-tree data")
    else:
        tree = tree_result[1]
        _invalidate_contradicted_freshness(
            "comments", _max_archive_tree_created_utc(tree)
        )
    compact = _compact_reddit_json([
        {"data": {"children": [{"kind": "t3", "data": post}]}},
        {"data": {"children": tree}},
    ])
    if not isinstance(compact, dict) or not isinstance(compact.get("post"), dict):
        raise RuntimeError("archive returned an unexpected post shape")

    compact_post = compact["post"]
    permalink = compact_post.get("permalink")
    if isinstance(permalink, str) and permalink.startswith("/"):
        compact_post["permalink"] = "https://www.reddit.com" + permalink
    if post.get("removed_by_category"):
        compact_post["removed_by_category"] = post["removed_by_category"]

    meta = post.get("_meta") if isinstance(post.get("_meta"), dict) else {}
    archived_at = _iso_utc(meta.get("retrieved_2nd_on") or post.get("retrieved_on"))

    returned = compact.get("comments_returned", 0)
    reported = post.get("num_comments")
    if isinstance(reported, int) and reported < returned:
        # A first-ingest snapshot often reports 0 comments for a thread whose
        # tree the archive has since collected; the count is just stale.
        compact.pop("comments_reported", None)
    if tree_error is not None:
        compact["comments_incomplete"] = True
        compact["comments_unavailable"] = _redact_backend_secrets(
            _reddit_failure_trace("Archive comment tree", tree_error)
        )
    elif compact.get("more_children"):
        compact["comments_incomplete"] = True
    elif isinstance(reported, int) and reported > returned:
        compact["comments_incomplete"] = True
    elif not meta:
        # Only the first-ingest snapshot exists (no re-crawl yet), so whether
        # comments are missing is unknown.
        compact["comments_incomplete"] = None
    else:
        compact["comments_incomplete"] = False

    ordered = {"post": compact.pop("post")}
    if archived_at:
        ordered["archived_at"] = archived_at
    ordered.update(compact)
    result = (_archive_fetched(post_url), ordered)
    if tree_error is None:
        _cache_reddit_archive(cache_key, result)
    return result


def _reddit_archive_listing_plan(url: str) -> tuple[dict, dict[str, tuple[str, dict]]]:
    """Map a Reddit listing URL to archive requests.

    Returns (listing metadata, {"posts"|"comments": (path, params)}) or raises
    RuntimeError for pages the archive cannot list.
    """
    segments = [unquote(s) for s in _reddit_clean_path(url).split("/") if s]
    lowered = [s.lower() for s in segments]
    limit = cfg.reddit_archive_max_listing
    common = {"sort": "desc", "limit": limit}

    if len(segments) >= 2 and lowered[0] == "r":
        sub = segments[1]
        if "+" in sub or sub.lower() in {"all", "popular", "friends", "mod"}:
            raise RuntimeError(
                "archive does not cover multi-subreddit, r/all, or r/popular listings"
            )
        rest = lowered[2:]
        if not rest or (len(rest) == 1 and rest[0] in _REDDIT_LISTING_SORTS):
            meta = {"listing": f"r/{sub}"}
            params = {"subreddit": sub, **common}
        elif rest[0] == "search":
            q = dict(parse_qsl(urlparse(url).query)).get("q", "").strip()
            if not q:
                raise RuntimeError("subreddit search URL has no q= query")
            meta = {"listing": f"r/{sub} search", "query": q, "match": "title"}
            params = {"subreddit": sub, "title": q, **common}
        else:
            raise RuntimeError(f"archive does not cover this r/{sub} page")
        params["fields"] = _ARCHIVE_POST_LISTING_FIELDS
        return meta, {"posts": ("/posts/search", params)}

    if len(segments) >= 2 and lowered[0] in {"user", "u"}:
        name = segments[1]
        view = lowered[2] if len(lowered) > 2 else "overview"
        requests: dict[str, tuple[str, dict]] = {}
        if view in {"overview", "submitted", "posts"}:
            requests["posts"] = ("/posts/search", {
                "author": name, **common, "fields": _ARCHIVE_POST_LISTING_FIELDS,
            })
        if view in {"overview", "comments"}:
            requests["comments"] = ("/comments/search", {
                "author": name, **common, "fields": _ARCHIVE_COMMENT_LISTING_FIELDS,
            })
        if not requests:
            raise RuntimeError(f"archive does not cover this u/{name} page")
        return {"listing": f"u/{name}"}, requests

    raise RuntimeError(
        "archive lists only subreddits, subreddit searches, and users "
        "(not the front page or site-wide search)"
    )


def _archive_post_cache_key(post_id: str) -> str:
    return f"post:{post_id}:{cfg.reddit_archive_max_comments}"


def _archive_listing_cache_key(requests: dict[str, tuple[str, dict]]) -> str:
    return "listing:" + to_json(sorted(
        (key, path, sorted(params.items())) for key, (path, params) in requests.items()
    ))


def _reddit_oauth_cached(url: str) -> RedditAcquisition | None:
    """Return a cached OAuth result when OAuth is enabled and the URL is cached."""
    if not _reddit_oauth_requested():
        return None
    cached = _reddit_oauth_cache.get(_reddit_oauth_url(url))
    if cached is None:
        return None
    fetched, compact = cached
    return RedditAcquisition(fetched, compact, "oauth", ["OAuth JSON succeeded (cached)"])


def _reddit_cached_result(url: str) -> RedditAcquisition | None:
    """Return any cached Reddit result in priority order (OAuth, then archive)."""
    cached = _reddit_oauth_cached(url)
    if cached is not None:
        return cached
    return _reddit_archive_cached(url)


def _cache_reddit_oauth(url: str, fetched: dict, compact: Any) -> None:
    """Cache a compacted OAuth result when it fits within cache_max_item_bytes."""
    _cache_if_fits(
        _reddit_oauth_cache, _reddit_oauth_url(url), (fetched, compact), fetched.get("text") or ""
    )


def _reddit_archive_cached(url: str) -> RedditAcquisition | None:
    """Return a cached archive acquisition for `url` without any network I/O.

    Only used when OAuth is not configured: with OAuth, the authenticated API
    stays first in the chain and the archive cache must not pre-empt it.
    """
    if _reddit_oauth_requested() or not cfg.reddit_archive_api_url.strip():
        return None
    try:
        if _is_reddit_post_url(url):
            post_id = _reddit_post_id(url)
            if not post_id:
                return None
            key = _archive_post_cache_key(post_id)
        else:
            key = _archive_listing_cache_key(_reddit_archive_listing_plan(url)[1])
    except Exception:
        return None
    cached = _reddit_archive_cache.get(key)
    if cached is None:
        return None
    fetched, compact = cached
    trace = ["OAuth JSON skipped (not configured)", "Archive succeeded (cached)"]
    return RedditAcquisition(
        fetched, compact, "archive", trace, archive_kinds=_archive_kinds(url, compact)
    )


def _archive_kinds(url: str, compact: Any = None) -> tuple[str, ...]:
    """Archive record types whose lag would hide newer content for ``url``."""
    if _is_reddit_post_url(url):
        if isinstance(compact, dict) and compact.get("comments_unavailable"):
            return ()
        return ("comments",)
    try:
        kinds = set(_reddit_archive_listing_plan(url)[1])
    except Exception:
        return ()
    if isinstance(compact, dict) and isinstance(compact.get("unavailable"), dict):
        kinds.difference_update(compact["unavailable"])
    return tuple(sorted(kinds))


def _is_placeholder_text(text: Any) -> bool:
    """Whether a body is only Reddit's [deleted]/[removed] placeholder."""
    return isinstance(text, str) and text.strip() in _REDDIT_DELETED_MARKERS


def _archive_excerpt(text: Any) -> str | None:
    if not isinstance(text, str) or not text.strip() or _is_placeholder_text(text):
        return None
    text = " ".join(text.split())
    if len(text) > _ARCHIVE_LISTING_EXCERPT_CHARS:
        text = text[: _ARCHIVE_LISTING_EXCERPT_CHARS - 1].rstrip() + "…"
    return text


def _archive_post_item(item: dict) -> dict:
    sub = item.get("subreddit") or ""
    post_id = item.get("id") or ""
    permalink = f"https://www.reddit.com/r/{sub}/comments/{post_id}/"
    out = {
        "type": "post",
        "title": item.get("title"),
        "author": item.get("author"),
        "subreddit": sub or None,
        "score": item.get("score"),
        "num_comments": item.get("num_comments"),
        "created": _iso_utc(item.get("created_utc")),
        "permalink": permalink,
    }
    link = item.get("url")
    if isinstance(link, str) and link and _reddit_post_id(link) != post_id.lower():
        out["url"] = link
    if item.get("link_flair_text"):
        out["flair"] = item["link_flair_text"]
    if item.get("over_18"):
        out["nsfw"] = True
    excerpt = _archive_excerpt(item.get("selftext"))
    if excerpt:
        out["text"] = excerpt
    elif _is_placeholder_text(item.get("selftext")):
        out["text_removed"] = True
    return {k: v for k, v in out.items() if v is not None}


def _archive_comment_item(item: dict) -> dict:
    sub = item.get("subreddit") or ""
    link_id = str(item.get("link_id") or "")
    if link_id.startswith("t3_"):
        link_id = link_id[3:]
    out = {
        "type": "comment",
        "author": item.get("author"),
        "subreddit": sub or None,
        "score": item.get("score"),
        "created": _iso_utc(item.get("created_utc")),
        "text": _archive_excerpt(item.get("body")),
        "text_removed": True if _is_placeholder_text(item.get("body")) else None,
        "permalink": (
            f"https://www.reddit.com/r/{sub}/comments/{link_id}/_/{item.get('id')}/"
            if sub and link_id else None
        ),
    }
    return {k: v for k, v in out.items() if v is not None}


def _sort_timestamp(value: Any) -> float:
    if isinstance(value, bool) or value is None:
        return 0.0
    try:
        ts = float(value)
    except (TypeError, ValueError):
        return 0.0
    return ts if math.isfinite(ts) else 0.0


async def _fetch_reddit_archive_listing(url: str) -> tuple[dict, dict]:
    """Return a newest-first archive listing for a subreddit, search, or user."""
    meta, requests = _reddit_archive_listing_plan(url)
    cache_key = _archive_listing_cache_key(requests)
    cached = _reddit_archive_cache.get(cache_key)
    if cached is not None:
        return cached

    results = await _archive_gather(requests)
    items: list[tuple[float, dict]] = []
    failures: dict[str, str] = {}
    newest: dict[str, float] = {}
    request_url = None
    for key, result in results.items():
        if isinstance(result, Exception) or not isinstance(result[1], list):
            if isinstance(result, Exception):
                detail = " ".join((str(result).strip() or type(result).__name__).split())
                detail = _redact_backend_secrets(detail)
            else:
                detail = "expected an array in archive listing data"
            failures[key] = detail if len(requests) == 1 else f"{key}: {detail}"
            continue
        request_url = request_url or result[0]
        render = _archive_post_item if key == "posts" else _archive_comment_item
        newest[key] = 0.0
        for raw in result[1]:
            if isinstance(raw, dict):
                stamp = _sort_timestamp(raw.get("created_utc"))
                newest[key] = max(newest[key], stamp)
                items.append((stamp, render(raw)))
    if request_url is None:
        raise RuntimeError("; ".join(failures.values()))
    # A live item newer than a cached freshness observation disproves it; drop
    # it before deciding whether a global probe is needed.
    for kind, stamp in newest.items():
        _invalidate_contradicted_freshness(kind, stamp)
    # A listing whose newest item is old (or empty) may be a quiet page or a
    # stalled archive; only the global newest record can tell which.
    stale_kinds = [k for k, stamp in newest.items() if _listing_needs_freshness_check(stamp)]
    if stale_kinds:
        async with anyio.create_task_group() as tg:
            for kind in stale_kinds:
                tg.start_soon(_check_archive_freshness, kind)

    items.sort(key=lambda pair: pair[0], reverse=True)
    rendered = [item for _, item in items[: cfg.reddit_archive_max_listing]]
    if len(requests) == 1:
        for item in rendered:
            item.pop("type", None)
    compact: dict = {
        **meta,
        "sort": "newest_first",
        "items": rendered,
        "items_returned": len(rendered),
    }
    if failures:
        compact["unavailable"] = failures
    result = (_archive_fetched(request_url), compact)
    if not failures:
        _cache_reddit_archive(cache_key, result)
    return result


def _archive_note(compact: Any) -> str:
    """Model-facing caveats for an Arctic Shift result."""
    if isinstance(compact, dict) and "items" in compact:
        note = (
            "This listing comes from Arctic Shift, a third-party Reddit archive, "
            "because Reddit's API is unavailable. It is ordered newest first "
            "(Reddit's hot/top ranking is not available), and scores and comment "
            "counts are snapshots that may be out of date. Fetch an item's "
            "permalink to read the full thread."
        )
        if compact.get("match") == "title":
            note += " Search results match post titles only."
        if any(item.get("text_removed") for item in compact.get("items") or []):
            note += (
                " text_removed marks items whose text Reddit deleted or removed "
                "before the archive captured it; only their metadata survives."
            )
        return note
    note = (
        "This thread comes from Arctic Shift, a third-party Reddit archive, "
        "because Reddit's API is unavailable. Scores and comment counts are as "
        "of archived_at, and very recent comments may be missing."
    )
    post = compact.get("post") if isinstance(compact, dict) else None
    if isinstance(post, dict) and post.get("removed_by_category"):
        category = post["removed_by_category"]
        if _is_placeholder_text(post.get("selftext")):
            note += (
                f" Reddit removed or deleted this post (removed_by_category: "
                f"{category}) before the archive captured its text, so the body "
                "is only a placeholder; the title, metadata, and any archived "
                "comments are all that survive."
            )
        else:
            note += (
                " Reddit has since removed or deleted this post "
                f"(removed_by_category: {category}); the content shown is the "
                "archived copy."
            )
    return note


def _reddit_heading_text(text: Any) -> str:
    """One-line heading text that cannot be mistaken for an anchor marker."""
    return " ".join(str(text or "").replace("{#", "{ #").split())


def _reddit_absolute_url(link: Any) -> str | None:
    if not isinstance(link, str) or not link.strip():
        return None
    link = link.strip()
    return "https://www.reddit.com" + link if link.startswith("/") else link


def reddit_query_text(
    compact: Any,
) -> tuple[str, dict[str, dict], list[str | None] | None]:
    """Render a compact Reddit result as headed text for `query=` matching.

    Every post, comment, listing item, and excerpt gets its own `{#anchor}`
    heading line, so match windows never run across two items and each
    window's heading names the author. Only titles and body text are matched:
    bylines, scores, dates, comment headers, and link lines are context that
    appears in a matching passage but never produces a match itself (so
    `query="python"` on r/Python does not match every item's subreddit).

    Returns (text, heading lookup, match_segments). The lookup adds a
    `citation_url` for items with a link; match_segments is aligned with
    `_segment_text(text)`, holding the text to match or None for context-only
    lines, and is None when the whole text should be searched.
    """
    if not isinstance(compact, dict):
        return to_json(compact), {}, None

    lines: list[str] = []
    searchable: list[str | None] = []
    lookup: dict[str, dict] = {}

    def add(line: str, match: str | None) -> None:
        line = line.strip()
        if line:
            lines.append(line)
            searchable.append(match.strip() if match and match.strip() else None)

    def body(text: Any) -> None:
        if isinstance(text, str):
            for line in text.split("\n"):
                safe = line.replace("{#", "{ #")
                add(safe, safe)

    def details(*parts: str) -> str:
        joined = ", ".join(part for part in parts if part)
        return f" ({joined})" if joined else ""

    post = compact.get("post")
    post_link = None
    if isinstance(post, dict):
        title = _reddit_heading_text(post.get("title"))
        byline = details(
            f"u/{_reddit_heading_text(post['author'])}" if post.get("author") else "",
            f"r/{_reddit_heading_text(post['subreddit'])}" if post.get("subreddit") else "",
            f"score {post['score']}" if post.get("score") is not None else "",
        )
        add(f"# {title or 'Reddit post'}{byline} {{#post}}", title)
        post_link = _reddit_absolute_url(post.get("permalink"))
        if post_link:
            lookup["post"] = {"citation_url": post_link}
        body(post.get("selftext"))

    for number, comment in enumerate(compact.get("comments") or [], 1):
        if not isinstance(comment, dict):
            continue
        anchor = f"comment-{number}"
        add(
            f"## Comment {number}"
            + details(
                f"u/{_reddit_heading_text(comment.get('author')) or '[unknown]'}",
                f"score {comment['score']}" if comment.get("score") is not None else "",
                f"reply depth {comment['depth']}" if comment.get("depth") else "",
            )
            + f" {{#{anchor}}}",
            None,
        )
        link = _reddit_absolute_url(comment.get("permalink"))
        comment_id = comment.get("id")
        if not link and post_link and isinstance(comment_id, str) and comment_id:
            link = post_link.rstrip("/") + f"/{comment_id}/"
        if link:
            lookup[anchor] = {"citation_url": link}
        body(comment.get("body"))

    for number, item in enumerate(compact.get("items") or [], 1):
        if not isinstance(item, dict):
            continue
        anchor = f"item-{number}"
        title = _reddit_heading_text(item.get("title"))
        author = _reddit_heading_text(item.get("author"))
        label = title or f"Comment by u/{author or '[unknown]'}"
        add(
            f"## {label}"
            + details(
                f"u/{author}" if author and title else "",
                f"r/{_reddit_heading_text(item['subreddit'])}" if item.get("subreddit") else "",
                _reddit_heading_text(item["created"]) if item.get("created") else "",
                f"score {item['score']}" if item.get("score") is not None else "",
            )
            + f" {{#{anchor}}}",
            title or None,
        )
        link = _reddit_absolute_url(item.get("permalink") or item.get("url"))
        if link:
            add(_reddit_heading_text(link), None)
            lookup[anchor] = {"citation_url": link}
        body(item.get("text") or item.get("body"))

    for number, excerpt in enumerate(compact.get("excerpts") or [], 1):
        add(f"## Excerpt {number} {{#excerpt-{number}}}", None)
        body(excerpt)

    if not lines:
        # oEmbed metadata and any unexpected shape: search the JSON itself.
        return to_json(compact), lookup, None
    return "\n".join(lines), lookup, searchable


async def _fetch_reddit_brave(url: str, oembed: dict | None) -> tuple[dict, dict]:
    """Return Brave LLM Context excerpts of one Reddit post.

    Brave's index holds pre-extracted text of many Reddit threads (post body and
    a selection of comments). Results are kept only when their URL names the
    same submission id, so an unrelated thread with a similar title is never
    returned as this post.
    """
    post_id = _reddit_post_id(url)
    title = (oembed or {}).get("title")
    title = title.strip() if isinstance(title, str) and title.strip() else None
    query = _reddit_search_query(url, title)
    if not post_id or not query:
        raise RuntimeError("no post title or URL slug to search for")

    results = await _brave_query(
        **_brave_cfg_kwargs(
            query=query,
            # Any age: a configured search_web freshness default must not hide
            # the older thread the model explicitly asked for.
            freshness="",
            # Results are filtered to the exact submission id below, so favor
            # coverage over Brave's relevance threshold.
            context_threshold_mode="lenient",
        )
    )
    matches = [r for r in results if _reddit_post_id(r.get("url") or "") == post_id]
    excerpts = list(dict.fromkeys(
        snippet for result in matches for snippet in result.get("snippets") or []
    ))
    if not excerpts:
        raise RuntimeError(f"search index returned no excerpts for post {post_id}")

    first = matches[0]
    post = {
        "title": title or first.get("title"),
        "author": (oembed or {}).get("author_name"),
        "subreddit": _reddit_subreddit(url),
        "permalink": urlunparse(
            ("https", "www.reddit.com", _reddit_clean_path(url), "", "", "")
        ),
    }
    compact: dict = {
        "post": {key: value for key, value in post.items() if value},
        "excerpts": excerpts,
        "excerpts_source": "brave_llm_context",
        "complete": False,
    }
    if first.get("page_date"):
        compact["page_date"] = first["page_date"]
    fetched = {
        "url": first["url"],
        "status": 200,
        "content_type": "application/json",
        "text": None,
        "bytes": None,
        "via": "brave_llm_context",
        "blocked_detected": False,
    }
    return fetched, compact


async def _acquire_reddit_unqueued(url: str) -> RedditAcquisition:
    """Try OAuth JSON -> archive -> Brave excerpts -> oEmbed.

    RedditPostDeletedError ends the chain: once a source shows the post's
    content is gone, later sources cannot recover it.
    """
    errors: list[str] = []
    trace: list[str] = []
    is_post = _is_reddit_post_url(url)

    if _reddit_oauth_requested():
        cached_oauth = _reddit_oauth_cached(url)
        if cached_oauth is not None:
            return cached_oauth
        try:
            fetched = await _fetch_reddit_oauth(url)
            parsed = json.loads(fetched.get("text") or "")
            compact = _compact_reddit_json(parsed)
            _cache_reddit_oauth(url, fetched, compact)
            trace.append("OAuth JSON succeeded")
            return RedditAcquisition(fetched, compact, "oauth", trace)
        except Exception as exc:
            failure = _reddit_failure_trace("OAuth JSON", exc)
            errors.append(failure)
            trace.append(failure)
    else:
        trace.append("OAuth JSON skipped (not configured)")

    archive_missed = False
    if cfg.reddit_archive_api_url.strip():
        try:
            if is_post:
                fetched, compact = await _fetch_reddit_archive_post(url)
            else:
                fetched, compact = await _fetch_reddit_archive_listing(url)
            trace.append("Archive succeeded")
            return RedditAcquisition(
                fetched,
                compact,
                "archive",
                trace,
                archive_kinds=_archive_kinds(url, compact),
            )
        except RedditPostDeletedError:
            raise
        except Exception as exc:
            failure = _reddit_failure_trace("Archive", exc)
            errors.append(failure)
            trace.append(failure)
            if isinstance(exc, _ArchiveMissError):
                archive_missed = True
                # A miss is either a lagging archive or a post it never saw;
                # only the global newest record distinguishes them.
                await _check_archive_freshness("posts")
    else:
        trace.append("Archive skipped (not configured)")

    if not is_post:
        errors.append(
            "no source could list this Reddit page; use search_web with a "
            "site:reddit.com/r/<subreddit> query to find posts, then fetch an "
            "individual post URL"
        )
        raise RuntimeError("; ".join(errors))

    oembed_fetched: dict | None = None
    oembed: dict | None = None
    try:
        oembed_fetched, oembed = await _fetch_reddit_oembed(url)
        trace.append("oEmbed metadata succeeded")
    except RedditPostDeletedError:
        raise
    except Exception as exc:
        failure = _reddit_failure_trace("oEmbed", exc)
        errors.append(failure)
        trace.append(failure)

    if not cfg.reddit_search_fallback:
        skipped = "Brave excerpts skipped (reddit_search_fallback disabled)"
    elif not _brave_configured():
        skipped = "Brave excerpts skipped (Brave Search not configured)"
    else:
        skipped = None
        try:
            fetched, compact = await _fetch_reddit_brave(url, oembed)
            trace.append("Brave excerpts succeeded")
            return RedditAcquisition(
                fetched, compact, "brave", trace, archive_missed=archive_missed
            )
        except Exception as exc:
            failure = _reddit_failure_trace("Brave excerpts", exc)
            errors.append(failure)
            trace.append(failure)
    if skipped:
        errors.append(skipped)
        trace.append(skipped)

    if oembed_fetched is not None and oembed is not None:
        return RedditAcquisition(
            oembed_fetched, oembed, "oembed", trace, archive_missed=archive_missed
        )

    raise RuntimeError("; ".join(errors) or "no Reddit acquisition method succeeded")


async def acquire_reddit(url: str) -> RedditAcquisition:
    """Acquire Reddit content through the process-wide anti-burst queue."""
    return await _reddit_request_queue.acquire(url)


# ---------------------------------------------------------------------------
# Result presentation (used by fetch_page)
# ---------------------------------------------------------------------------

def reddit_source_url(url: str, source: str, fetched: dict) -> str:
    """The URL fetch_page reports for a Reddit result from `source`."""
    return {
        "oauth": _reddit_oauth_url(url),
        "oembed": _reddit_oembed_url(url),
    }.get(source) or fetched.get("url") or url


def reddit_coverage(acquisition: RedditAcquisition) -> str:
    """What was retrieved: "thread", "listing", "excerpts", or "metadata_only".

    A "thread" is a snapshot of the post plus the comments the source returned,
    not a guarantee that every comment was retrieved; the compact result's
    comments_incomplete / more_children / comments_unavailable say how complete.
    """
    if acquisition.source == "brave":
        return "excerpts"
    if acquisition.source == "oembed":
        return "metadata_only"
    compact = acquisition.compact
    if isinstance(compact, dict) and "items" in compact:
        return "listing"
    return "thread"


# Rank of what each source can return, so a rate limit on a source that could
# have returned *more* than the result is worth a retry, and one on a source
# that could only have returned less is not.
_SOURCE_RANK = {"oembed": 1, "brave": 2, "archive": 3, "oauth": 4}
_TRACE_SOURCE_PREFIXES = (
    ("OAuth JSON", "oauth"),
    ("Archive", "archive"),
    ("Brave excerpts", "brave"),
    ("oEmbed", "oembed"),
)


def _rate_limited_richer_source(acquisition: RedditAcquisition) -> bool:
    returned = _SOURCE_RANK.get(acquisition.source, 0)
    for step in acquisition.trace:
        if "HTTP 429" not in step:
            continue
        for prefix, source in _TRACE_SOURCE_PREFIXES:
            if step.startswith(prefix) and _SOURCE_RANK[source] > returned:
                return True
    return False


def _query_scope_note(acquisition: RedditAcquisition) -> str | None:
    """Say what a `query=` actually searched when coverage is partial."""
    coverage = reddit_coverage(acquisition)
    if coverage == "metadata_only":
        return (
            "`query` searched only the post's oEmbed metadata (title and "
            "author); the post body and comments were not retrieved, so a "
            "missing match does not mean the thread lacks that text."
        )
    if coverage == "excerpts":
        return (
            "`query` searched only the search-index excerpts; most of "
            "the thread was not retrieved, so a missing match does not mean "
            "the thread lacks that text."
        )
    compact = acquisition.compact
    if coverage == "thread" and isinstance(compact, dict):
        if compact.get("comments_unavailable"):
            return (
                "`query` searched only the post; comments could not be "
                "retrieved and were not searched."
            )
        if compact.get("comments_incomplete") or compact.get("more_children"):
            count = compact.get("comments_returned", 0)
            label = "comment" if count == 1 else "comments"
            return (
                f"`query` searched the post and the {count} {label} "
                "retrieved; the thread has comments that were not "
                "retrieved and were not searched."
            )
        if "comments_incomplete" in compact and compact["comments_incomplete"] is None:
            count = compact.get("comments_returned", 0)
            label = "comment" if count == 1 else "comments"
            return (
                f"`query` searched the post and the {count} {label} "
                "retrieved; whether the thread has additional unarchived "
                "comments is unknown."
            )
    return None


def _archive_freshness_notes(acquisition: RedditAcquisition) -> list[str]:
    """Archive lag and miss caveats, from cached observations only (no network)."""
    notes: list[str] = []
    if acquisition.archive_missed:
        stale = _stale_archive_note(
            "posts",
            "this post may simply be newer than its last ingested record.",
        )
        notes.append(
            "The Arctic Shift archive has no copy of this post; that is not "
            "evidence the post was deleted."
            + (f" {stale}" if stale else "")
        )
        return notes
    if acquisition.source != "archive":
        return notes
    listing = reddit_coverage(acquisition) == "listing"
    for kind in acquisition.archive_kinds:
        if listing:
            context = f"newer {kind} may be missing from this listing."
        else:
            context = "newer comments may be missing from this thread."
        note = _stale_archive_note(kind, context)
        if note:
            notes.append(note)
    return notes


def reddit_notes(
    acquisition: RedditAcquisition, *, query: bool = False, debug: bool = False
) -> list[str]:
    """Model-facing caveats for a Reddit result, in the order they are shown.

    Covers which source answered (and what that source can omit), what a
    `query=` searched when coverage is partial, archive lag, any rate limiting
    on a source that could have returned more, and, in debug mode, the
    redacted fallback trace.
    """
    compact, source, trace = acquisition.compact, acquisition.source, acquisition.trace
    notes: list[str] = []
    if source == "archive":
        notes.append(_archive_note(compact))
    elif source == "brave":
        notes.append(
            "Partial result (reddit_coverage: excerpts): no full-thread Reddit "
            "source (API or archive) returned this post, so this is "
            "search-index excerpts of the post from Brave, not the full thread: "
            "excerpts may omit parts of the post and most comments, and may "
            "lag recent edits."
        )
    elif source == "oembed":
        notes.append(
            "Partial result (reddit_coverage: metadata_only): no full-thread "
            "Reddit source (API or archive) or search-index excerpts were "
            "available; returning official oEmbed post metadata without the "
            "post body or comments."
        )
    notes.extend(_archive_freshness_notes(acquisition))
    if query:
        scope = _query_scope_note(acquisition)
        if scope:
            notes.append(scope)
    if _rate_limited_richer_source(acquisition):
        notes.append(
            "A Reddit source that could have returned more was rate-limited "
            "(HTTP 429). Retry later for a fuller result."
        )
    if debug:
        notes.append(_redact_backend_secrets(
            "Reddit fallback trace: " + "; ".join(trace) + ".",
            cfg.reddit_client_secret,
        ))
    return notes
