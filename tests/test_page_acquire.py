"""Tests for browser-first page acquisition and provider orchestration."""

import asyncio

import pytest

from conftest import run
from tools.cache import TTLCache
from tools import page_acquire as pa


def _artifact(text, *, via="flaresolverr", status=200, ctype="text/html"):
    return {
        "url": "https://example.com",
        "status": status,
        "content_type": ctype,
        "text": text,
        "bytes": None,
        "via": via,
        "blocked_detected": False,
    }


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    pa._host_failures.clear()
    pa._open_circuits.clear()
    pa._acquire_inflight.clear()
    monkeypatch.setattr(pa, "_page_cache", TTLCache(0, 8))
    monkeypatch.setattr(pa.cfg, "flaresolverr_url", "http://flaresolverr:8191")
    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "")
    monkeypatch.setattr(pa.cfg, "firecrawl_hedge_enabled", False)
    monkeypatch.setattr(pa.cfg, "classifier_api_url", "")
    monkeypatch.setattr(pa.cfg, "classifier_model", "")
    monkeypatch.setattr(pa.cfg, "circuit_breaker_enabled", True)

    async def allowed(url):
        return None

    monkeypatch.setattr(pa, "_assert_url_allowed", allowed)


@pytest.mark.parametrize("fails", [False, True])
def test_cancelled_waiter_does_not_evict_shared_acquisition(monkeypatch, fails):
    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()
        calls = 0
        url = "https://example.com/shared"
        artifact = _artifact("content")

        async def acquire(url):
            nonlocal calls
            calls += 1
            started.set()
            await release.wait()
            if fails:
                raise RuntimeError("provider failed")
            return artifact

        monkeypatch.setattr(pa, "_acquire_page", acquire)
        first = asyncio.create_task(pa.acquire_page(url))
        # A second waiter keeps the shared task alive when the first leaves;
        # the last waiter leaving cancels it (see the dedicated test below).
        keeper = asyncio.create_task(pa.acquire_page(url))
        await started.wait()
        await asyncio.sleep(0)
        underlying = pa._acquire_inflight[url]
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert pa._acquire_inflight[url] is underlying
        assert not underlying.cancelled()

        second = asyncio.create_task(pa.acquire_page(url))
        third = asyncio.create_task(pa.acquire_page(url))
        await asyncio.sleep(0)
        release.set()
        results = await asyncio.gather(second, third, keeper, return_exceptions=True)
        assert calls == 1
        if fails:
            assert all(isinstance(result, RuntimeError) for result in results)
            assert all(str(result) == "provider failed" for result in results)
        else:
            assert all(result is artifact for result in results)
        assert url not in pa._acquire_inflight

    run(scenario())


@pytest.mark.parametrize("cancel_underlying", [False, True])
def test_abandoned_acquisition_cleans_up_and_retrieves_failure(monkeypatch, cancel_underlying):
    async def scenario():
        import gc

        loop = asyncio.get_running_loop()
        errors = []
        loop.set_exception_handler(lambda loop, context: errors.append(context))
        started = asyncio.Event()
        release = asyncio.Event()
        finished = asyncio.Event()
        url = "https://example.com/abandoned"

        async def acquire(url):
            started.set()
            await release.wait()
            raise RuntimeError("abandoned provider failure")

        monkeypatch.setattr(pa, "_acquire_page", acquire)
        waiter = asyncio.create_task(pa.acquire_page(url))
        await started.wait()
        underlying = pa._acquire_inflight[url]
        underlying.add_done_callback(lambda task: finished.set())
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        if cancel_underlying:
            underlying.cancel()
        else:
            release.set()
        await finished.wait()
        assert url not in pa._acquire_inflight
        del underlying, waiter
        gc.collect()
        await asyncio.sleep(0)
        assert errors == []

    run(scenario())


def test_json_stays_on_direct_path(monkeypatch):
    calls = []

    async def direct(*args, **kwargs):
        calls.append("direct")
        return 200, {}, b'{"ok":true}', "application/json", False

    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_with_flaresolverr", lambda url: pytest.fail("browser used"))
    out = run(pa.acquire_page("https://example.com/api"))
    assert calls == ["direct"]
    assert out["via"] == "direct"
    assert out["text"] == '{"ok":true}'


def test_image_stays_on_direct_path_and_is_identified(monkeypatch):
    png = b"\x89PNG\r\n\x1a\nimage"

    async def direct(*args, **kwargs):
        return 200, {}, png, "image/png", False

    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(
        pa, "_render_with_flaresolverr", lambda url: pytest.fail("browser used")
    )
    out = run(pa.acquire_page("https://example.com/photo.png"))
    assert out["resource_kind"] == "image"
    assert out["bytes"] == png
    assert out["text"] is None


def test_blocked_document_can_use_firecrawl_document_parser(monkeypatch):
    async def direct(*args, **kwargs):
        return 403, {}, b"<html><body>Challenge</body></html>", "text/html", False

    async def document_firecrawl(url):
        result = _artifact("Recovered PDF text", via="firecrawl", ctype="text/markdown")
        result["resource_kind"] = "document_text"
        return result

    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")
    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_document_with_firecrawl", document_firecrawl)
    out = run(pa.acquire_page("https://example.com/report.pdf"))
    assert out["resource_kind"] == "document_text"
    assert out["text"] == "Recovered PDF text"


def test_blocked_document_rejects_firecrawl_challenge_text(monkeypatch):
    async def direct(*args, **kwargs):
        return 403, {}, b"<html><body>Challenge</body></html>", "text/html", False

    async def document_firecrawl(url):
        result = _artifact(
            "Access denied. Verify that you are human.",
            via="firecrawl",
            ctype="text/markdown",
        )
        result["resource_kind"] = "document_text"
        return result

    async def blocked_assessment(url, status, html):
        return pa.PageAssessment(
            pa.PageVerdict.BLOCKED,
            0.96,
            "challenge_page",
            {"challenge_language": True},
        )

    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")
    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_document_with_firecrawl", document_firecrawl)
    monkeypatch.setattr(pa, "assess_page", blocked_assessment)
    with pytest.raises(pa.PageAcquisitionError, match="document recovery was blocked"):
        run(pa.acquire_page("https://example.com/report.pdf"))


def test_document_url_returning_html_is_not_sent_to_browser_or_tika(monkeypatch):
    async def direct(*args, **kwargs):
        return 200, {}, b"<html><body>Download denied</body></html>", "text/html", False

    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_with_flaresolverr", lambda url: pytest.fail("browser used"))
    with pytest.raises(pa.PageAcquisitionError, match="Document URL returned HTML"):
        run(pa.acquire_page("https://example.com/report.pdf"))


def test_probe_timeout_continues_to_browser_and_firecrawl(monkeypatch):
    calls = []

    async def direct(*args, **kwargs):
        calls.append("probe")
        raise TimeoutError()

    async def browser(url):
        calls.append("flaresolverr")
        return _artifact("<form id='human-verification'>Verify that you are human</form>")

    async def firecrawl(url):
        calls.append("firecrawl")
        return _artifact("<main><p>Recovered product price is available.</p></main>", via="firecrawl")

    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")
    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_with_flaresolverr", browser)
    monkeypatch.setattr(pa, "_render_with_firecrawl", firecrawl)
    out = run(pa.acquire_page("https://example.com/product/123"))
    assert calls == ["probe", "flaresolverr", "firecrawl"]
    assert out["via"] == "firecrawl"


def test_known_direct_resource_timeout_does_not_launch_browser(monkeypatch):
    async def direct(*args, **kwargs):
        raise TimeoutError()

    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_with_flaresolverr", lambda url: pytest.fail("browser used"))
    with pytest.raises(pa.PageAcquisitionError, match="TimeoutError"):
        run(pa.acquire_page("https://example.com/data.json"))


def test_html_probe_routes_to_flaresolverr_first(monkeypatch):
    calls = []

    async def direct(*args, **kwargs):
        calls.append("probe")
        return 200, {}, b"", "text/html", True

    async def browser(url):
        calls.append("flaresolverr")
        return _artifact("<main><h1>Loaded</h1><p>Browser-rendered content is available.</p></main>")

    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_with_flaresolverr", browser)
    out = run(pa.acquire_page("https://example.com/page"))
    assert calls == ["probe", "flaresolverr"]
    assert out["via"] == "flaresolverr"


@pytest.mark.parametrize("status", [404, 410, 451])
def test_missing_html_status_is_authoritative(monkeypatch, status):
    calls = []

    async def direct(*args, **kwargs):
        calls.append("probe")
        return status, {}, b"", "text/html", True

    async def browser(url):
        calls.append("flaresolverr")
        return _artifact("<main><h1>Branded missing page</h1></main>")

    async def firecrawl(url):
        calls.append("firecrawl")
        return _artifact(
            "<main><h1>Branded missing page</h1></main>",
            via="firecrawl",
        )

    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")
    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_with_flaresolverr", browser)
    monkeypatch.setattr(pa, "_render_with_firecrawl", firecrawl)
    out = run(pa.acquire_page("https://example.com/missing"))
    assert calls == ["probe"]
    assert out["status"] == status
    assert out["via"] == "direct"
    assert out["text"] == ""


def test_blocked_html_status_still_uses_browser_recovery(monkeypatch):
    calls = []

    async def direct(*args, **kwargs):
        calls.append("probe")
        return 403, {}, b"", "text/html", True

    async def browser(url):
        calls.append("flaresolverr")
        return _artifact("<main><p>Recovered browser content.</p></main>")

    async def accepted(url, status, html, *, probe_status=None):
        assert probe_status == 403
        return pa.PageAssessment(
            pa.PageVerdict.ACCEPT,
            0.96,
            "substantive_content",
            {"main_content": True},
        )

    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_with_flaresolverr", browser)
    monkeypatch.setattr(pa, "assess_page", accepted)
    out = run(pa.acquire_page("https://example.com/protected"))
    assert calls == ["probe", "flaresolverr"]
    assert out["status"] == 200
    assert out["via"] == "flaresolverr"


def test_failed_probe_soft_404_is_rejected_by_both_renderers(monkeypatch):
    calls = []
    assessed_probe_statuses = []

    async def direct(*args, **kwargs):
        calls.append("probe")
        return 403, {}, b"", "text/html", True

    async def browser(url):
        calls.append("flaresolverr")
        return _artifact(
            "<title>Page Not Found | W3C</title><h1>Page Not Found</h1>"
        )

    async def firecrawl(url):
        calls.append("firecrawl")
        return _artifact(
            "<title>Page Not Found | W3C</title><h1>Page Not Found</h1>",
            via="firecrawl",
        )

    async def soft_404(url, status, html, *, probe_status=None):
        assessed_probe_statuses.append(probe_status)
        return pa.PageAssessment(
            pa.PageVerdict.UNUSABLE,
            0.99,
            "soft_404_after_http_403",
            {"probe_status": 403, "soft_404_label": True},
        )

    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")
    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_with_flaresolverr", browser)
    monkeypatch.setattr(pa, "_render_with_firecrawl", firecrawl)
    monkeypatch.setattr(pa, "assess_page", soft_404)
    with pytest.raises(pa.PageAcquisitionError, match="soft_404_after_http_403"):
        run(pa.acquire_page("https://www.w3.org/missing"))
    assert calls == ["probe", "flaresolverr", "firecrawl"]
    assert assessed_probe_statuses == [403, 403]
    assert pa._host_failures == {}
    assert pa._open_circuits == {}


def test_firecrawl_is_skipped_for_unsupported_reddit_host(monkeypatch):
    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")
    monkeypatch.setattr(
        pa, "_render_with_firecrawl", lambda url: pytest.fail("Firecrawl called")
    )
    fetched, error = run(pa._firecrawl("https://www.reddit.com/r/python/"))
    assert fetched is None
    assert error == "Firecrawl does not support Reddit"


def test_blocked_browser_render_falls_back_to_firecrawl(monkeypatch):
    calls = []

    async def direct(*args, **kwargs):
        return 200, {}, b"", "text/html", True

    async def browser(url):
        calls.append("flaresolverr")
        return _artifact("<form id='human-verification'>Verify that you are human</form>")

    async def firecrawl(url):
        calls.append("firecrawl")
        return _artifact(
            "<main><h1>Recovered</h1><p>The complete requested page is available now.</p></main>",
            via="firecrawl",
        )

    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")
    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_with_flaresolverr", browser)
    monkeypatch.setattr(pa, "_render_with_firecrawl", firecrawl)
    out = run(pa.acquire_page("https://example.com/page"))
    assert calls == ["flaresolverr", "firecrawl"]
    assert out["via"] == "firecrawl"


def test_sparse_page_is_accepted_when_classifier_is_not_configured(monkeypatch):
    async def direct(*args, **kwargs):
        return 200, {}, b"", "text/html", True

    async def browser(url):
        return _artifact("<body>Service operational</body>")

    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_with_flaresolverr", browser)
    out = run(pa.acquire_page("https://example.com/status"))
    assert out["via"] == "flaresolverr"
    assert out["assessment"]["verdict"] == "uncertain"


def test_sparse_page_is_accepted_when_classifier_fails(monkeypatch):
    async def direct(*args, **kwargs):
        return 200, {}, b"", "text/html", True

    async def browser(url):
        return _artifact("<body>Service operational</body>")

    async def classifier_failed(url, status, html):
        return pa.PageAssessment(
            pa.PageVerdict.UNCERTAIN,
            0.5,
            "sparse_content",
            {"word_count": 2},
            source="deterministic",
        )

    monkeypatch.setattr(pa.cfg, "classifier_api_url", "http://classifier/v1")
    monkeypatch.setattr(pa.cfg, "classifier_model", "small-4b")
    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_with_flaresolverr", browser)
    monkeypatch.setattr(pa, "assess_page", classifier_failed)
    out = run(pa.acquire_page("https://example.com/status"))
    assert out["via"] == "flaresolverr"
    assert out["assessment"]["source"] == "deterministic"


def test_slow_browser_is_bounded_before_sequential_firecrawl(monkeypatch):
    calls = []

    async def direct(*args, **kwargs):
        return 200, {}, b"", "text/html", True

    async def browser(url):
        calls.append("fs-start")
        await asyncio.sleep(1)
        return _artifact("late")

    async def firecrawl(url):
        calls.append("firecrawl")
        return _artifact("<main><p>Recovered after browser timeout.</p></main>", via="firecrawl")

    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")
    monkeypatch.setattr(pa.cfg, "flaresolverr_attempt_timeout_seconds", 0.01)
    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_with_flaresolverr", browser)
    monkeypatch.setattr(pa, "_render_with_firecrawl", firecrawl)
    out = run(pa.acquire_page("https://example.com/product"))
    assert calls == ["fs-start", "firecrawl"]
    assert out["via"] == "firecrawl"


def test_hedged_firecrawl_starts_before_slow_failed_browser_finishes(monkeypatch):
    calls = []

    async def direct(*args, **kwargs):
        return 200, {}, b"", "text/html", True

    async def browser(url):
        calls.append("fs-start")
        await asyncio.sleep(0.03)
        calls.append("fs-end")
        return _artifact("<body></body>")

    async def firecrawl(url):
        calls.append("fc")
        return _artifact("<main><p>Recovered by the hedged request.</p></main>", via="firecrawl")

    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")
    monkeypatch.setattr(pa.cfg, "firecrawl_hedge_enabled", True)
    monkeypatch.setattr(pa.cfg, "firecrawl_hedge_delay_seconds", 0.001)
    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_with_flaresolverr", browser)
    monkeypatch.setattr(pa, "_render_with_firecrawl", firecrawl)
    out = run(pa.acquire_page("https://example.com/page"))
    assert "fc" in calls
    assert "fs-end" not in calls  # the slower browser request was cancelled
    assert out["via"] == "firecrawl"


def test_concurrent_requests_share_one_acquisition(monkeypatch):
    calls = 0

    async def direct(*args, **kwargs):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        return 200, {}, b'{"ok":true}', "application/json", False

    async def scenario():
        return await asyncio.gather(
            pa.acquire_page("https://example.com/api"),
            pa.acquire_page("https://example.com/api"),
        )

    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    results = run(scenario())
    assert calls == 1
    assert [result["text"] for result in results] == ['{"ok":true}'] * 2


def test_host_circuit_skips_browser_after_distinct_url_failures(monkeypatch):
    browser_calls = []

    async def direct(*args, **kwargs):
        return 200, {}, b"", "text/html", True

    async def browser(url):
        browser_calls.append(url)
        return _artifact("<form id='human-verification'>Verify that you are human</form>")

    async def firecrawl(url):
        return _artifact("<main><p>Recovered page content.</p></main>", via="firecrawl")

    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")
    monkeypatch.setattr(pa.cfg, "circuit_breaker_failure_threshold", 2)
    monkeypatch.setattr(pa.cfg, "circuit_breaker_window_seconds", 60)
    monkeypatch.setattr(pa.cfg, "circuit_breaker_ttl_seconds", 60)
    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_with_flaresolverr", browser)
    monkeypatch.setattr(pa, "_render_with_firecrawl", firecrawl)

    run(pa.acquire_page("https://www.example.com/a"))
    run(pa.acquire_page("https://example.com/b"))
    run(pa.acquire_page("https://example.com/c"))
    assert browser_calls == ["https://www.example.com/a", "https://example.com/b"]


def test_http_errors_do_not_open_host_browser_circuit(monkeypatch):
    browser_calls = []

    async def direct(*args, **kwargs):
        return 200, {}, b"", "text/html", True

    async def browser(url):
        browser_calls.append(url)
        if url.endswith(("/a", "/b")):
            return _artifact("<h1>Not Found</h1>", status=404)
        return _artifact("<main><p>The valid page is available.</p></main>")

    async def firecrawl(url):
        return _artifact(
            "<main><p>Fallback result for the unavailable URL.</p></main>",
            via="firecrawl",
        )

    async def assess(url, status, html):
        if status == 404:
            return pa.PageAssessment(
                pa.PageVerdict.UNUSABLE,
                0.98,
                "http_404",
                {"status": 404},
            )
        return pa.PageAssessment(
            pa.PageVerdict.ACCEPT,
            0.96,
            "substantive_content",
            {"main_content": True},
        )

    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")
    monkeypatch.setattr(pa.cfg, "circuit_breaker_failure_threshold", 2)
    monkeypatch.setattr(pa.cfg, "circuit_breaker_window_seconds", 60)
    monkeypatch.setattr(pa.cfg, "circuit_breaker_ttl_seconds", 60)
    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_with_flaresolverr", browser)
    monkeypatch.setattr(pa, "_render_with_firecrawl", firecrawl)
    monkeypatch.setattr(pa, "assess_page", assess)

    run(pa.acquire_page("https://example.com/a"))
    run(pa.acquire_page("https://example.com/b"))
    run(pa.acquire_page("https://example.com/c"))
    assert browser_calls == [
        "https://example.com/a",
        "https://example.com/b",
        "https://example.com/c",
    ]


def test_last_waiter_cancel_cancels_shared_acquisition(monkeypatch):
    import asyncio
    from tools import page_acquire

    state = {"cancelled": False}

    async def slow(url):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            state["cancelled"] = True
            raise

    monkeypatch.setattr(page_acquire, "_acquire_page", slow)

    async def scenario():
        w1 = asyncio.create_task(page_acquire.acquire_page("https://e.test/a"))
        w2 = asyncio.create_task(page_acquire.acquire_page("https://e.test/a"))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        w1.cancel()
        await asyncio.sleep(0.01)
        assert not state["cancelled"]  # w2 still waiting
        w2.cancel()
        await asyncio.sleep(0.01)
        assert state["cancelled"]
        assert "https://e.test/a" not in page_acquire._acquire_inflight
        assert "https://e.test/a" not in page_acquire._acquire_waiters

    asyncio.run(scenario())


def test_host_failure_table_is_bounded(monkeypatch):
    from tools import page_acquire

    page_acquire._host_failures.clear()
    page_acquire._open_circuits.clear()
    monkeypatch.setattr(page_acquire, "_MAX_TRACKED_HOSTS", 10)
    monkeypatch.setattr(page_acquire.cfg, "circuit_breaker_enabled", True)
    monkeypatch.setattr(page_acquire.cfg, "firecrawl_api_key", "fc-test")
    monkeypatch.setattr(page_acquire.cfg, "circuit_breaker_failure_threshold", 1)
    for i in range(50):
        page_acquire._record_browser_failure(f"https://h{i}.test/x")
    assert len(page_acquire._host_failures) == 10
    assert len(page_acquire._open_circuits) <= 10
    page_acquire._host_failures.clear()
    page_acquire._open_circuits.clear()


def test_waiter_tracking_isolated_across_sequential_tasks(monkeypatch):
    """Exiting waiters from task1 must not keep task2 alive after task2's waiter cancels."""
    import asyncio
    from tools import page_acquire

    call = 0
    task2_cancelled = False
    task1_release = asyncio.Event()

    async def fake_acquire(url):
        nonlocal call, task2_cancelled
        call += 1
        if call == 1:
            await task1_release.wait()
            return _artifact("<main><p>first</p></main>")
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            task2_cancelled = True
            raise

    monkeypatch.setattr(page_acquire, "_acquire_page", fake_acquire)

    async def scenario():
        url = "https://e.test/reused"
        w1 = asyncio.create_task(page_acquire.acquire_page(url))
        w2 = asyncio.create_task(page_acquire.acquire_page(url))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        task1 = page_acquire._acquire_inflight[url]
        assert page_acquire._acquire_waiters[task1] == 2

        # Finish task1; its done callback pops _acquire_inflight before w1/w2
        # resume and run their finally blocks.
        task1_release.set()
        await asyncio.sleep(0)

        w3 = asyncio.create_task(page_acquire.acquire_page(url))
        await asyncio.sleep(0)
        w3.cancel()
        with pytest.raises(asyncio.CancelledError):
            await w3
        await asyncio.sleep(0.01)
        assert await w1
        assert await w2
        assert task2_cancelled is True
        assert url not in page_acquire._acquire_inflight
        assert page_acquire._acquire_waiters == {}

    asyncio.run(scenario())


def test_acquire_page_does_not_reuse_already_done_task(monkeypatch):
    import asyncio
    from tools import page_acquire

    async def fresh(url):
        return _artifact("<main><p>fresh</p></main>")

    monkeypatch.setattr(page_acquire, "_acquire_page", fresh)

    async def scenario():
        url = "https://e.test/stale"
        stale = asyncio.create_task(asyncio.sleep(0))
        await stale
        page_acquire._acquire_inflight[url] = stale
        out = await page_acquire.acquire_page(url)
        assert out["text"] == "<main><p>fresh</p></main>"

    asyncio.run(scenario())


def test_reddit_oembed_is_direct_only_and_never_uses_flaresolverr(monkeypatch):
    url = "https://www.reddit.com/oembed?url=https%3A%2F%2Fwww.reddit.com%2Fr%2Fpython%2Fcomments%2Fabc%2Ft%2F"
    assert pa._known_direct_url(url) is True

    async def direct_timeout(*args, **kwargs):
        raise TimeoutError()

    monkeypatch.setattr(pa, "_direct_resource_fetch", direct_timeout)
    monkeypatch.setattr(
        pa, "_render_with_flaresolverr", lambda u: pytest.fail("FlareSolverr used for oEmbed")
    )
    with pytest.raises(pa.PageAcquisitionError, match="TimeoutError"):
        run(pa.acquire_page(url))

    async def direct_html_403(*args, **kwargs):
        return 403, {}, b"", "text/html", True

    monkeypatch.setattr(pa, "_direct_resource_fetch", direct_html_403)
    with pytest.raises(pa.UnexpectedResourceHTMLError) as exc:
        run(pa.acquire_page(url))
    assert exc.value.status == 403


def test_redirect_to_pdf_returning_html_challenge_triggers_document_recovery(monkeypatch):
    """#17: Extensionless URL redirecting to .pdf with HTML challenge must not cache challenge."""
    async def direct(*args, **kwargs):
        return (
            403,
            {},
            b"<html><body>Verify that you are human</body></html>",
            "text/html",
            False,
            "https://example.com/files/report.pdf",
        )

    seen_urls = []

    async def document_firecrawl(url):
        seen_urls.append(url)
        result = _artifact(
            "# Quarterly Report\n\nRevenue increased steadily across all regions this quarter.\n\n"
            "Margins expanded as operating costs declined year over year.",
            via="firecrawl",
            ctype="text/markdown",
        )
        result["url"] = url
        result["resource_kind"] = "document_text"
        return result

    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")
    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_document_with_firecrawl", document_firecrawl)
    out = run(pa.acquire_page("https://example.com/download?id=99"))
    assert seen_urls == ["https://example.com/files/report.pdf"]
    assert out["resource_kind"] == "document_text"
    assert out["url"] == "https://example.com/files/report.pdf"


@pytest.mark.parametrize("status", [404, 410, 451])
def test_authoritative_html_error_at_document_url_skips_firecrawl(monkeypatch, status):
    """#18: 404/410/451 HTML at a .pdf URL must not spend Firecrawl credits."""
    async def direct(*args, **kwargs):
        return (
            status,
            {},
            b"<html><body><h1>Not Found</h1></body></html>",
            "text/html",
            False,
            "https://example.com/missing.pdf",
        )

    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")
    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(
        pa,
        "_render_document_with_firecrawl",
        lambda url: pytest.fail("Firecrawl should not be called on authoritative HTTP error"),
    )
    out = run(pa.acquire_page("https://example.com/missing.pdf"))
    assert out["status"] == status
    assert out["resource_kind"] == "html_at_document_url"


def test_firecrawl_document_rejects_markdown_soft_404_with_probe_status(monkeypatch):
    """#18: _firecrawl_document must pass probe_status and Markdown type so soft-404s are rejected."""
    async def direct(*args, **kwargs):
        return 403, {}, b"<html><body>Challenge</body></html>", "text/html", False

    async def document_firecrawl(url):
        result = _artifact(
            "# Page Not Found\n\nThe requested document does not exist.",
            via="firecrawl",
            ctype="text/markdown",
        )
        result["url"] = url
        result["title"] = "Page Not Found | Site"
        result["resource_kind"] = "document_text"
        return result

    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")
    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_document_with_firecrawl", document_firecrawl)
    with pytest.raises(pa.PageAcquisitionError, match="soft_404_after_http_403"):
        run(pa.acquire_page("https://example.com/report.pdf"))


def test_hedged_fetch_wakes_firecrawl_immediately_when_browser_fails(monkeypatch):
    """#23: Fast FlareSolverr failure must not wait for the full hedge delay."""
    import time

    async def direct(*args, **kwargs):
        return 200, {}, b"", "text/html", True

    async def browser(url):
        raise RuntimeError("FlareSolverr crashed")

    async def firecrawl(url):
        res = _artifact(
            "<main><h1>Recovered</h1><p>" + ("Useful text. " * 20) + "</p></main>",
            via="firecrawl",
        )
        res["url"] = url
        return res

    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")
    monkeypatch.setattr(pa.cfg, "firecrawl_hedge_enabled", True)
    monkeypatch.setattr(pa.cfg, "firecrawl_hedge_delay_seconds", 30.0)
    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(pa, "_render_with_flaresolverr", browser)
    monkeypatch.setattr(pa, "_render_with_firecrawl", firecrawl)

    start = time.monotonic()
    out = run(pa.acquire_page("https://example.com/fast-fail"))
    elapsed = time.monotonic() - start
    assert out["via"] == "firecrawl"
    assert elapsed < 2.0


def test_firecrawl_helpers_reraise_ssrf_and_download_too_large(monkeypatch):
    """#23: SSRFError and DownloadTooLargeError must propagate out of Firecrawl helpers."""
    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")

    async def boom_ssrf(url):
        raise pa.SSRFError("private IP")

    async def boom_size(url):
        raise pa.DownloadTooLargeError("too large")

    monkeypatch.setattr(pa, "_render_with_firecrawl", boom_ssrf)
    with pytest.raises(pa.SSRFError):
        run(pa._firecrawl("https://example.com/a"))

    monkeypatch.setattr(pa, "_render_document_with_firecrawl", boom_ssrf)
    with pytest.raises(pa.SSRFError):
        run(pa._firecrawl_document("https://example.com/a.pdf"))

    monkeypatch.setattr(pa, "_render_document_with_firecrawl", boom_size)
    with pytest.raises(pa.DownloadTooLargeError):
        run(pa._firecrawl_document("https://example.com/a.pdf"))


def test_disabled_flaresolverr_reads_html_in_single_direct_get(monkeypatch):
    """#44: With FlareSolverr disabled, HTML is fetched in one GET (no second _httpx_fetch)."""
    import tools.web_fetch as wf

    seen_kwargs = []

    async def direct(url, **kwargs):
        seen_kwargs.append(kwargs)
        html = b"<main><h1>Title</h1><p>" + (b"Useful body words. " * 20) + b"</p></main>"
        return 200, {}, html, "text/html", True, url

    async def forbidden_httpx_fetch(*args, **kwargs):
        raise AssertionError("_httpx_fetch must not be called for a second GET")

    monkeypatch.setattr(pa.cfg, "flaresolverr_url", "")
    monkeypatch.setattr(pa, "_direct_resource_fetch", direct)
    monkeypatch.setattr(wf, "_httpx_fetch", forbidden_httpx_fetch)

    out = run(pa.acquire_page("https://example.com/no-fs"))
    assert len(seen_kwargs) == 1
    assert seen_kwargs[0].get("read_html") is True
    assert out["via"] == "direct"
    assert "Useful body words." in out["text"]


def test_circuit_breaker_skips_tracking_without_firecrawl_and_bounds_per_host_urls(
    monkeypatch, caplog
):
    """#38: Without Firecrawl configured, failures aren't tracked/logged; per-host URLs are bounded."""
    import logging

    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "")
    monkeypatch.setattr(pa.cfg, "circuit_breaker_failure_threshold", 1)
    with caplog.at_level(logging.WARNING, logger="tools.page_acquire"):
        pa._record_browser_failure("https://example.com/a")
    assert pa._host_failures == {}
    assert pa._open_circuits == {}
    assert "Opening FlareSolverr circuit" not in caplog.text

    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")
    monkeypatch.setattr(pa, "_MAX_TRACKED_URLS_PER_HOST", 5)
    monkeypatch.setattr(pa.cfg, "circuit_breaker_failure_threshold", 3)
    for i in range(20):
        pa._record_browser_failure(f"https://busy.example/p/{i}")
    assert len(pa._host_failures["busy.example"]) == 5


@pytest.mark.parametrize(
    "url",
    [
        "https://old.reddit.com/r/python/",
        "https://np.reddit.com/r/python/comments/abc/t/",
        "https://m.reddit.com/r/python/",
        "https://redd.it/abc",
    ],
)
def test_firecrawl_excludes_all_reddit_subdomains(monkeypatch, url):
    """#40: Firecrawl exclusion must cover old/np/m.reddit.com and redd.it, not just www."""
    monkeypatch.setattr(pa.cfg, "firecrawl_api_key", "fc-test")
    fetched, error = run(pa._firecrawl(url))
    assert fetched is None
    assert error == "Firecrawl does not support Reddit"
