"""Browser-first acquisition and fallback policy for fetch_page.

HTML is rendered through FlareSolverr after a cheap streamed type probe. Known
non-HTML resources remain on the direct path. This module is the single owner of
FlareSolverr -> optional Firecrawl fallback, hedging, quality assessment, and the
short-lived host circuit breaker.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections import defaultdict
from typing import Any
from urllib.parse import urlparse

import anyio

from config import web_search_settings as cfg
from .page_quality import PageAssessment, PageVerdict, assess_page
from .web_fetch import (
    DownloadTooLargeError,
    SSRFError,
    _assert_url_allowed,
    _cache_page,
    _decode_body,
    _direct_resource_fetch,
    _is_image_resource,
    _is_tika_document,
    _page_cache,
    _render_document_with_firecrawl,
    _render_with_firecrawl,
    _render_with_flaresolverr,
    _sniff_document_bytes,
)


log = logging.getLogger(__name__)


class PageAcquisitionError(RuntimeError):
    """No acquisition provider returned acceptable page content."""


class UnexpectedResourceHTMLError(PageAcquisitionError):
    """A known direct resource returned HTML; retain the probe's HTTP status."""

    def __init__(self, status: int) -> None:
        super().__init__("Known direct-resource URL returned HTML instead of its expected format.")
        self.status = status


# A direct probe sees the origin/CDN status before any browser renderer can
# replace it with a synthetic 200 for a branded error document. These statuses
# definitively mean the requested resource is unavailable; rendering the same
# URL cannot recover it and risks returning a polished 404 page as real content.
_AUTHORITATIVE_HTML_ERROR_STATUSES = frozenset({404, 410, 451})


# host -> {URL: last failure monotonic time}; opened circuits have an expiry.
_host_failures: dict[str, dict[str, float]] = defaultdict(dict)
_open_circuits: dict[str, float] = {}
_acquire_inflight: dict[str, asyncio.Task] = {}
_acquire_waiters: dict[asyncio.Task, int] = {}

# Hosts are model-supplied, so the circuit-breaker tables must not grow without
# bound: past this many tracked hosts, expired entries are swept and, if that is
# not enough, the oldest-tracked hosts are dropped.
_MAX_TRACKED_HOSTS = 1024
_MAX_TRACKED_URLS_PER_HOST = 64


def _host(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _prune_host(host: str, now: float) -> None:
    cutoff = now - max(0, cfg.circuit_breaker_window_seconds)
    failures = _host_failures.get(host)
    if failures is not None:
        for url, timestamp in list(failures.items()):
            if timestamp < cutoff:
                failures.pop(url, None)
        if not failures:
            _host_failures.pop(host, None)
    if _open_circuits.get(host, 0) <= now:
        _open_circuits.pop(host, None)


def _bound_host_tables(now: float) -> None:
    """Keep the per-host circuit tables under ``_MAX_TRACKED_HOSTS`` entries."""
    if len(_host_failures) <= _MAX_TRACKED_HOSTS and len(_open_circuits) <= _MAX_TRACKED_HOSTS:
        return
    for host in list(_host_failures):
        _prune_host(host, now)
    for host, expiry in list(_open_circuits.items()):
        if expiry <= now:
            _open_circuits.pop(host, None)
    # Dicts preserve insertion order, so the front holds the oldest hosts.
    while len(_host_failures) > _MAX_TRACKED_HOSTS:
        oldest = next(iter(_host_failures))
        _host_failures.pop(oldest, None)
        _open_circuits.pop(oldest, None)
    while len(_open_circuits) > _MAX_TRACKED_HOSTS:
        oldest = next(iter(_open_circuits))
        _open_circuits.pop(oldest, None)
        _host_failures.pop(oldest, None)


def _circuit_open(url: str) -> bool:
    if not cfg.circuit_breaker_enabled or not cfg.firecrawl_api_key.strip():
        return False
    host = _host(url)
    now = time.monotonic()
    _prune_host(host, now)
    return _open_circuits.get(host, 0) > now


def _record_browser_failure(url: str) -> None:
    if not cfg.circuit_breaker_enabled or not cfg.firecrawl_api_key.strip():
        return
    host = _host(url)
    now = time.monotonic()
    _prune_host(host, now)
    threshold = max(1, cfg.circuit_breaker_failure_threshold)
    failures = _host_failures[host]
    failures.pop(url, None)
    failures[url] = now
    max_urls = max(threshold, _MAX_TRACKED_URLS_PER_HOST)
    while len(failures) > max_urls:
        failures.pop(next(iter(failures)), None)
    if len(failures) >= threshold:
        _open_circuits[host] = now + max(0, cfg.circuit_breaker_ttl_seconds)
        log.warning(
            "Opening FlareSolverr circuit for host %s after %d distinct URL failures",
            host,
            len(failures),
        )
    _bound_host_tables(now)


def _record_browser_success(url: str) -> None:
    host = _host(url)
    _host_failures.pop(host, None)
    _open_circuits.pop(host, None)


def _error_detail(exc: BaseException) -> str:
    """Useful provider error text even for exceptions such as bare timeouts."""
    return str(exc).strip() or type(exc).__name__


def _known_direct_url(url: str) -> bool:
    """Whether the URL itself identifies a resource that should skip browsers."""
    if _is_tika_document("", url) or _is_image_resource("", url):
        return True
    parsed = urlparse(url)
    path = (parsed.path or "").lower()
    if path.endswith((".json", ".xml", ".rss", ".atom", ".txt", ".csv")):
        return True
    host = (parsed.hostname or "").lower()
    # Reddit's /oembed returns JSON without a .json extension and must never
    # escalate to FlareSolverr on probe timeout or HTML error responses.
    return path == "/oembed" and host in {
        "reddit.com",
        "www.reddit.com",
        "old.reddit.com",
    }


def _accepted(assessment: PageAssessment) -> bool:
    if assessment.verdict is PageVerdict.ACCEPT:
        return True
    # Deterministically uncertain pages are concise but not obviously blocked.
    # Accept them both when the optional classifier is disabled and when a
    # configured classifier failed and assess_page preserved the deterministic
    # result. A classifier that actually returned a low-confidence/uncertain
    # verdict has source="llm" and remains rejected.
    return (
        assessment.verdict is PageVerdict.UNCERTAIN
        and assessment.source == "deterministic"
    )


def _counts_toward_circuit(assessment: PageAssessment) -> bool:
    """Whether a rejected render is evidence of a host-level browser problem."""
    if assessment.verdict is PageVerdict.BLOCKED:
        return True
    if assessment.verdict is PageVerdict.UNUSABLE:
        # A normal origin response such as 404/410 is specific to that URL. It
        # says nothing about whether FlareSolverr can render another URL on the
        # host, so it must not poison the host circuit.
        return not assessment.reason.startswith(("http_", "soft_404_"))
    # An uncertain classifier verdict is not evidence that the browser failed.
    return False


def _unpack_direct_probe(result: tuple, default_url: str) -> tuple[int, dict, bytes, str, bool, str]:
    """Accept 6-tuple (with final URL) or 5-tuple (legacy stubs)."""
    if len(result) == 6:
        status, headers, body, ctype, is_html, final_url = result
        return status, headers, body, ctype, is_html, final_url or default_url
    status, headers, body, ctype, is_html = result
    return status, headers, body, ctype, is_html, default_url


def _unpack_httpx_fetch(result: tuple, default_url: str) -> tuple[int, dict, bytes, str, str]:
    """Accept 5-tuple (with final URL) or 4-tuple (legacy stubs)."""
    if len(result) == 5:
        status, headers, body, ctype, final_url = result
        return status, headers, body, ctype, final_url or default_url
    status, headers, body, ctype = result
    return status, headers, body, ctype, default_url


async def _assess(
    fetched: dict,
    url: str,
    *,
    probe_status: int | None = None,
) -> PageAssessment:
    kwargs: dict[str, Any] = {}
    if probe_status is not None:
        kwargs["probe_status"] = probe_status
    content_type = fetched.get("content_type")
    if content_type:
        kwargs["content_type"] = content_type
    title = fetched.get("title")
    if isinstance(title, str) and title.strip():
        kwargs["title"] = title.strip()
    if kwargs:
        params = inspect.signature(assess_page).parameters
        has_varkw = any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if not has_varkw:
            kwargs = {k: v for k, v in kwargs.items() if k in params}
    assessment = await assess_page(
        url, fetched.get("status"), fetched.get("text") or "", **kwargs
    )
    fetched["assessment"] = {
        "verdict": assessment.verdict.value,
        "confidence": assessment.confidence,
        "reason": assessment.reason,
        "source": assessment.source,
    }
    fetched["blocked_detected"] = assessment.verdict is PageVerdict.BLOCKED
    log.debug(
        "Page assessment url=%s via=%s verdict=%s confidence=%.2f reason=%s metrics=%s",
        url,
        fetched.get("via"),
        assessment.verdict.value,
        assessment.confidence,
        assessment.reason,
        assessment.metrics,
    )
    return assessment


async def _firecrawl(
    url: str,
    *,
    probe_status: int | None = None,
) -> tuple[dict | None, str | None]:
    host = _host(url)
    if host == "reddit.com" or host.endswith(".reddit.com") or host == "redd.it":
        return None, "Firecrawl does not support Reddit"
    if not cfg.firecrawl_api_key.strip():
        return None, "Firecrawl is not configured"
    try:
        fetched = await _render_with_firecrawl(url)
        assessment = await _assess(
            fetched, fetched.get("url") or url, probe_status=probe_status
        )
        if _accepted(assessment):
            _cache_page(url, fetched)
            return fetched, None
        return None, f"Firecrawl page was {assessment.verdict.value} ({assessment.reason})"
    except (SSRFError, DownloadTooLargeError):
        raise
    except Exception as exc:
        return None, _error_detail(exc)


async def _firecrawl_document(
    url: str,
    *,
    cache_url: str | None = None,
    probe_status: int | None = None,
) -> tuple[dict | None, str | None]:
    if not cfg.firecrawl_api_key.strip():
        return None, "Firecrawl is not configured"
    try:
        fetched = await _render_document_with_firecrawl(url)
    except (SSRFError, DownloadTooLargeError):
        raise
    except RuntimeError as exc:
        # Distinguish Firecrawl API errors from HTTP errors
        exc_str = str(exc)
        if "Firecrawl returned HTTP" in exc_str:
            return None, f"Firecrawl document recovery failed: HTTP error ({exc_str})"
        elif "Firecrawl is not configured" in exc_str or "Firecrawl returned" in exc_str:
            return None, f"Firecrawl document recovery failed: API error ({exc_str})"
        else:
            return None, f"Firecrawl document recovery failed: {exc_str}"
    except Exception as exc:
        return None, f"Firecrawl document recovery failed: {type(exc).__name__} ({_error_detail(exc)})"
    assessment = await _assess(
        fetched, fetched.get("url") or url, probe_status=probe_status
    )
    if not _accepted(assessment):
        return None, (
            "Firecrawl document recovery was "
            f"{assessment.verdict.value} ({assessment.reason})"
        )
    _cache_page(cache_url or url, fetched)
    return fetched, None


async def _delayed_firecrawl(
    url: str,
    probe_status: int | None = None,
    *,
    start_now: asyncio.Event | None = None,
) -> tuple[dict | None, str | None]:
    delay = max(0.0, cfg.firecrawl_hedge_delay_seconds)
    if delay > 0:
        if start_now is None:
            await asyncio.sleep(delay)
        else:
            try:
                await asyncio.wait_for(start_now.wait(), timeout=delay)
            except TimeoutError:
                pass
    return await _firecrawl(url, probe_status=probe_status)


async def _browser(
    url: str,
    probe_status: int | None = None,
) -> tuple[dict | None, str | None]:
    """Render and assess FlareSolverr output, updating the host circuit."""
    try:
        if cfg.firecrawl_api_key.strip():
            rendered = await asyncio.wait_for(
                _render_with_flaresolverr(url),
                timeout=max(0.1, cfg.flaresolverr_attempt_timeout_seconds),
            )
        else:
            rendered = await _render_with_flaresolverr(url)
        assessment = await _assess(
            rendered, rendered.get("url") or url, probe_status=probe_status
        )
        if _accepted(assessment):
            _record_browser_success(url)
            _cache_page(url, rendered)
            return rendered, None
        if _counts_toward_circuit(assessment):
            _record_browser_failure(url)
        return None, f"FlareSolverr page was {assessment.verdict.value} ({assessment.reason})"
    except (SSRFError, DownloadTooLargeError):
        raise
    except TimeoutError:
        _record_browser_failure(url)
        return None, (
            "FlareSolverr timed out after "
            f"{max(0.1, cfg.flaresolverr_attempt_timeout_seconds):g} seconds"
        )
    except Exception as exc:
        _record_browser_failure(url)
        return None, f"FlareSolverr failed: {_error_detail(exc)}"


async def _cancel(task: asyncio.Task | None) -> None:
    if task is None:
        return
    if task.done():
        if not task.cancelled():
            # Retrieve any unhandled exception on the losing task so asyncio
            # does not log "Task exception was never retrieved".
            task.exception()
        return
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    except Exception:
        pass


async def _hedged_browser_fetch(
    url: str,
    probe_status: int | None = None,
) -> dict:
    start_hedge = asyncio.Event()
    browser_task = asyncio.create_task(_browser(url, probe_status))
    hedge_task = asyncio.create_task(
        _delayed_firecrawl(url, probe_status, start_now=start_hedge)
    )
    try:
        done, _pending = await asyncio.wait(
            {browser_task, hedge_task}, return_when=asyncio.FIRST_COMPLETED
        )

        # Use the first acceptable provider, not merely the first provider to
        # finish. If one fails quickly, wake/leave the other running immediately.
        if hedge_task in done:
            recovered, firecrawl_error = await hedge_task
            if recovered is not None:
                return recovered
            rendered, browser_error = await browser_task
            if rendered is not None:
                return rendered
        else:
            rendered, browser_error = await browser_task
            if rendered is not None:
                return rendered
            # Browser failed before the hedge timer expired; trigger Firecrawl now.
            start_hedge.set()
            recovered, firecrawl_error = await hedge_task
            if recovered is not None:
                return recovered
        raise PageAcquisitionError(f"{browser_error}; {firecrawl_error}")
    finally:
        try:
            await _cancel(browser_task)
        finally:
            await _cancel(hedge_task)


def _direct_result(url: str, status: int, body: bytes, ctype: str) -> dict:
    magic_document = _sniff_document_bytes(body)
    declared_html = "html" in ctype.lower()
    url_document = _is_tika_document("", url)
    is_image = (
        not magic_document
        and not declared_html
        and _is_image_resource(ctype, url, body)
    )
    # A document-looking URL can return a branded HTML denial with HTTP 200.
    # Do not pass that HTML to Tika merely because the path ends in .pdf.
    is_document = magic_document or (_is_tika_document(ctype, url) and not declared_html)
    resource_kind = (
        "document"
        if is_document
        else "image"
        if is_image
        else "html_at_document_url"
        if url_document and declared_html
        else "direct"
    )
    image_is_svg = is_image and (
        "svg" in ctype.lower()
        or (urlparse(url).path or "").lower().endswith(".svg")
        or b"<svg" in body[:512].lower()
    )
    textlike = (
        not is_document
        and (
            image_is_svg
            or (
                not is_image
                and (
                    ctype.lower().startswith("text/")
                    or "json" in ctype.lower()
                    or "xml" in ctype.lower()
                )
            )
        )
    )
    return {
        "url": url,
        "status": status,
        "content_type": ctype,
        "text": _decode_body(body, ctype) if textlike else None,
        "bytes": None if textlike else body,
        "via": "direct",
        "blocked_detected": False,
        "resource_kind": resource_kind,
    }


async def _acquire_page(url: str) -> dict:
    """Return one accepted raw fetch, preferring browser rendering for HTML."""
    cached = _page_cache.get(url)
    if cached is not None:
        # If rendering has been enabled since a direct HTML artifact was cached,
        # honor the browser-first policy rather than reusing that artifact.
        ctype = (cached.get("content_type") or "").lower()
        direct_html = cached.get("via") == "direct" and "html" in ctype
        if not (direct_html and cfg.flaresolverr_url):
            return cached

    await _assert_url_allowed(url)
    direct_only = _known_direct_url(url)
    # When FlareSolverr is disabled, read HTML bodies in the initial direct GET
    # instead of aborting the probe stream and issuing a second HTTP GET.
    read_html = not direct_only and not cfg.flaresolverr_url
    probe_error: str | None = None
    probe_url = url
    probe_kwargs: dict[str, Any] = {
        "timeout": (
            cfg.http_timeout_seconds
            if (direct_only or read_html)
            else cfg.direct_probe_timeout_seconds
        ),
        "user_agent": cfg.user_agent,
        "verify_ssl": cfg.verify_ssl,
        "max_bytes": cfg.max_download_bytes,
    }
    if read_html:
        probe_kwargs["read_html"] = True
    try:
        status, _headers, body, ctype, is_html, probe_url = _unpack_direct_probe(
            await _direct_resource_fetch(url, **probe_kwargs),
            url,
        )
    except (SSRFError, DownloadTooLargeError):
        raise
    except Exception as exc:
        probe_error = _error_detail(exc)
        if direct_only:
            raise PageAcquisitionError(
                f"Direct resource fetch failed: {probe_error}"
            ) from exc
        if not cfg.flaresolverr_url:
            recovered, firecrawl_error = await _firecrawl(url, probe_status=None)
            if recovered is not None:
                return recovered
            raise PageAcquisitionError(
                f"Direct HTML fetch failed: {probe_error}; {firecrawl_error}"
            ) from exc
        # A type probe is an optimization, not a prerequisite. Sites commonly
        # stall or drop non-browser clients; assume an ordinary web page and
        # continue directly to the browser providers.
        is_html = True
        status, body, ctype = 0, b"", "text/html"
        log.debug("Direct resource probe failed for %s: %s", url, probe_error)

    if is_html and status in _AUTHORITATIVE_HTML_ERROR_STATUSES:
        # Declared HTML probes intentionally do not consume the response body.
        # Return an empty direct artifact carrying the authoritative status;
        # fetch_page's normal HTTP-error invariant will surface it as an error.
        # In particular, do not let FlareSolverr/Firecrawl turn a branded error
        # page into a successful-looking 200 artifact.
        return await anyio.to_thread.run_sync(
            _direct_result, probe_url, status, body, ctype
        )

    renderer_probe_status = status if status >= 400 else None

    if is_html and direct_only:
        if _is_tika_document("", probe_url):
            recovered, document_error = await _firecrawl_document(
                probe_url, cache_url=url, probe_status=renderer_probe_status
            )
            if recovered is not None:
                return recovered
            raise PageAcquisitionError(
                "Document URL returned HTML instead of a document; "
                f"Firecrawl document recovery failed: {document_error}"
            )
        raise UnexpectedResourceHTMLError(status)

    if not is_html:
        fetched = await anyio.to_thread.run_sync(
            _direct_result, probe_url, status, body, ctype
        )
        if fetched["resource_kind"] == "html_at_document_url":
            if status in _AUTHORITATIVE_HTML_ERROR_STATUSES:
                return fetched
            recovered, document_error = await _firecrawl_document(
                probe_url, cache_url=url, probe_status=renderer_probe_status
            )
            if recovered is not None:
                return recovered
            raise PageAcquisitionError(
                "Document URL returned HTML instead of a document; "
                f"Firecrawl document recovery failed: {document_error}"
            )
        if status < 400:
            _cache_page(url, fetched)
        return fetched

    # FlareSolverr is optional operationally. With it disabled, `_direct_resource_fetch`
    # already streamed the HTML body in the single initial GET above (`read_html=True`).
    if not cfg.flaresolverr_url:
        fetched = await anyio.to_thread.run_sync(
            _direct_result, probe_url, status, body, ctype
        )
        assessment = await _assess(
            fetched, probe_url, probe_status=renderer_probe_status
        )
        if _accepted(assessment):
            _cache_page(url, fetched)
            return fetched
        recovered, error = await _firecrawl(
            url, probe_status=renderer_probe_status
        )
        if recovered is not None:
            return recovered
        raise PageAcquisitionError(
            f"Direct HTML fetch was {assessment.verdict.value} ({assessment.reason}); {error}"
        )

    if _circuit_open(url):
        recovered, error = await _firecrawl(
            url, probe_status=renderer_probe_status
        )
        if recovered is not None:
            return recovered
        prefix = f"Direct probe failed: {probe_error}; " if probe_error else ""
        raise PageAcquisitionError(f"{prefix}host browser circuit is open; {error}")

    if cfg.firecrawl_hedge_enabled and cfg.firecrawl_api_key.strip():
        try:
            return await _hedged_browser_fetch(url, renderer_probe_status)
        except PageAcquisitionError as exc:
            if probe_error:
                raise PageAcquisitionError(
                    f"Direct probe failed: {probe_error}; {exc}"
                ) from exc
            raise

    rendered, browser_error = await _browser(url, renderer_probe_status)
    if rendered is not None:
        return rendered
    recovered, firecrawl_error = await _firecrawl(
        url, probe_status=renderer_probe_status
    )
    if recovered is not None:
        return recovered
    prefix = f"Direct probe failed: {probe_error}; " if probe_error else ""
    raise PageAcquisitionError(f"{prefix}{browser_error}; {firecrawl_error}")


async def acquire_page(url: str) -> dict:
    """Coalesce concurrent acquisition of one URL around the browser-first core.

    The shared task is cancelled when its last waiter goes away (client
    disconnect or MCP deadline), so an abandoned render does not keep holding a
    FlareSolverr/Firecrawl slot until it finishes on its own.
    """
    task = _acquire_inflight.get(url)
    if task is None or task.done():
        task = asyncio.create_task(_acquire_page(url))
        _acquire_inflight[url] = task

        def completed(done: asyncio.Task) -> None:
            # A cancelled waiter must not evict work still serving other callers.
            if _acquire_inflight.get(url) is done:
                _acquire_inflight.pop(url, None)
            # Retrieve failures even if every waiter has gone away. This does not
            # prevent remaining waiters from receiving the same exception.
            if not done.cancelled():
                done.exception()

        task.add_done_callback(completed)
    # Key waiter counts by the specific task instance, not the URL string, so
    # exiting waiters from a finished task cannot interfere with a new task for
    # the same URL.
    _acquire_waiters[task] = _acquire_waiters.get(task, 0) + 1
    try:
        # wait() does not propagate waiter cancellation to the shared task, so
        # the last waiter cancels it explicitly in the handler below.
        await asyncio.wait({task})
    except asyncio.CancelledError:
        if _acquire_waiters.get(task, 0) <= 1 and not task.done():
            task.cancel()
            # Later callers must start fresh rather than join a cancelled task.
            if _acquire_inflight.get(url) is task:
                _acquire_inflight.pop(url, None)
        raise
    finally:
        remaining = _acquire_waiters.get(task, 0) - 1
        if remaining > 0:
            _acquire_waiters[task] = remaining
        else:
            _acquire_waiters.pop(task, None)
    return task.result()
