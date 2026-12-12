"""Tests for tools/youtube_transcript.py — URL parsing & formatting helpers."""

import pytest

from tools.youtube_transcript import (
    _extract_video_id,
    is_youtube_video_url,
    _format_timestamp,
)

VIDEO_ID = "dQw4w9WgXcQ"


@pytest.mark.parametrize(
    "url",
    [
        VIDEO_ID,  # bare id
        f"https://www.youtube.com/watch?v={VIDEO_ID}",
        f"https://youtube.com/watch?v={VIDEO_ID}&t=10s",
        f"https://youtu.be/{VIDEO_ID}",
        f"https://www.youtube.com/shorts/{VIDEO_ID}",
        f"https://www.youtube.com/embed/{VIDEO_ID}",
        f"https://www.youtube.com/live/{VIDEO_ID}",
        f"https://www.youtube-nocookie.com/embed/{VIDEO_ID}",
        f"youtube.com/watch?v={VIDEO_ID}",  # scheme added automatically
    ],
)
def test_extract_video_id_variants(url):
    assert _extract_video_id(url) == VIDEO_ID


def test_extract_video_id_empty_raises():
    with pytest.raises(ValueError):
        _extract_video_id("")


def test_extract_video_id_unparseable_raises():
    with pytest.raises(ValueError):
        _extract_video_id("https://example.com/not-a-video")


def test_extract_video_id_channel_raises():
    with pytest.raises(ValueError):
        _extract_video_id("https://www.youtube.com/@somechannel")


# --------------------------- is_youtube_video_url ---------------------------

def test_is_youtube_video_url_true():
    assert is_youtube_video_url(f"https://youtu.be/{VIDEO_ID}") is True
    assert is_youtube_video_url(f"https://www.youtube.com/watch?v={VIDEO_ID}") is True


def test_is_youtube_video_url_requires_scheme():
    # A bare id is a valid id but not a URL this predicate accepts.
    assert is_youtube_video_url(VIDEO_ID) is False
    assert is_youtube_video_url(f"youtube.com/watch?v={VIDEO_ID}") is False


def test_is_youtube_video_url_non_video_pages_false():
    assert is_youtube_video_url("https://www.youtube.com/@channel") is False
    assert is_youtube_video_url("https://www.youtube.com/playlist?list=PL123") is False
    assert is_youtube_video_url("https://example.com/video") is False


def test_is_youtube_video_url_lookalike_domains_false():
    # A domain that merely ends in "youtube.com" (notyoutube.com, …) is not
    # YouTube; routing it to the transcript fetcher would skip its real content.
    for host in ("notyoutube.com", "myyoutube.com", "evilyoutube.com"):
        assert is_youtube_video_url(f"https://{host}/watch?v={VIDEO_ID}") is False


def test_extract_video_id_lookalike_domain_raises():
    with pytest.raises(ValueError):
        _extract_video_id(f"https://notyoutube.com/watch?v={VIDEO_ID}")


def test_extract_video_id_youtube_subdomains():
    for host in ("m.youtube.com", "music.youtube.com"):
        assert _extract_video_id(f"https://{host}/watch?v={VIDEO_ID}") == VIDEO_ID


# --------------------------- _format_timestamp ---------------------------

def test_format_timestamp_minutes_seconds():
    assert _format_timestamp(0) == "0:00"
    assert _format_timestamp(5) == "0:05"
    assert _format_timestamp(65) == "1:05"
    assert _format_timestamp(599) == "9:59"


def test_format_timestamp_hours():
    assert _format_timestamp(3600) == "1:00:00"
    assert _format_timestamp(3661) == "1:01:01"


def test_format_timestamp_truncates_fractional():
    assert _format_timestamp(65.9) == "1:05"


# --------------------------- timeout session & redaction (#10, #13) ---------------------------

def test_timeout_session_sets_default_timeout(monkeypatch):
    import requests
    import tools.youtube_transcript as yt

    seen = []

    def fake_super_request(self, *args, **kwargs):
        seen.append(kwargs.get("timeout"))
        return "ok"

    monkeypatch.setattr(requests.Session, "request", fake_super_request)
    with yt._TimeoutSession(timeout=12.5) as session:
        session.request("GET", "https://example.com")
        session.request("GET", "https://example.com", timeout=3.0)
    assert seen == [12.5, 3.0]


def test_fetch_transcript_closes_session_and_redacts_proxy_password(monkeypatch):
    from fastmcp.exceptions import ToolError
    import tools.youtube_transcript as yt
    from conftest import run

    closed = []

    class FakeSession(yt._TimeoutSession):
        def close(self):
            closed.append(True)
            super().close()

    class FailingClient:
        def list(self, video_id):
            raise RuntimeError("ProxyError: auth failed for user:p@ssword at proxy.internal:8080")

    async def inline_run_sync(func, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(yt, "_TimeoutSession", FakeSession)
    monkeypatch.setattr(yt, "_build_client", lambda http_client=None: FailingClient())
    monkeypatch.setattr(yt.anyio.to_thread, "run_sync", inline_run_sync)
    monkeypatch.setattr(yt, "_transcript_cache", yt.TTLCache(0, 8))
    monkeypatch.setattr(yt.cfg, "http_proxy_url", "http://user:p%40ssword@proxy.internal:8080")

    with pytest.raises(ToolError) as exc:
        run(yt.fetch_transcript(f"https://www.youtube.com/watch?v={VIDEO_ID}"))
    assert closed == [True]
    assert "p@ssword" not in str(exc.value)
    assert "p%40ssword" not in str(exc.value)
    assert "REDACTED" in str(exc.value)


def test_youtube_url_case_insensitive_scheme_and_path_boundary():
    """#28: Uppercase HTTPS:// works and /shorts/<id>EXTRA is rejected."""
    assert is_youtube_video_url(f"HTTPS://www.youtube.com/watch?v={VIDEO_ID}") is True
    assert _extract_video_id(f"HTTP://youtu.be/{VIDEO_ID}") == VIDEO_ID
    assert _extract_video_id(f"HTTPS://www.youtube.com/shorts/{VIDEO_ID}/") == VIDEO_ID
    assert is_youtube_video_url(f"https://www.youtube.com/shorts/{VIDEO_ID}EXTRA") is False
    with pytest.raises(ValueError):
        _extract_video_id(f"https://www.youtube.com/embed/{VIDEO_ID}123")


def test_fetch_transcript_fallback_language_calls_list_only_once(monkeypatch):
    """#44: Falling back to a non-preferred caption language must only call client.list() once."""
    from types import SimpleNamespace
    from youtube_transcript_api import NoTranscriptFound
    import tools.youtube_transcript as yt
    from conftest import run

    list_calls = 0

    class FakeTranscript:
        language = "French"
        language_code = "fr"
        is_generated = False

        def fetch(self):
            class Fetched(list):
                language = "French"
                language_code = "fr"
                is_generated = False

            return Fetched([SimpleNamespace(text="Bonjour le monde", start=1.0)])

    class FakeTranscriptList:
        def find_transcript(self, languages):
            raise NoTranscriptFound(VIDEO_ID, languages, {})

        def __iter__(self):
            return iter([FakeTranscript()])

    class FakeClient:
        def list(self, video_id):
            nonlocal list_calls
            list_calls += 1
            return FakeTranscriptList()

    async def inline_run_sync(func, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(yt, "_build_client", lambda http_client=None: FakeClient())
    monkeypatch.setattr(yt.anyio.to_thread, "run_sync", inline_run_sync)
    monkeypatch.setattr(yt, "_transcript_cache", yt.TTLCache(0, 8))

    out = run(yt.fetch_transcript(f"https://www.youtube.com/watch?v={VIDEO_ID}", languages="en"))
    assert list_calls == 1
    assert "Bonjour le monde" in out
