"""
Page-fetching MCP tool.

Exposes `fetch_page`: reads one or more web page URLs (returning markdown or a
structured metadata summary), represents prominent images with explicit textual
stand-ins, or, when handed a YouTube video URL, returns that video's transcript.
Direct image URLs return metadata/embedded descriptions rather than raw bytes.
PDF/Office/OpenDocument/RTF/EPUB documents are normally routed to
Apache Tika (with Firecrawl text recovery for HTML-blocked document URLs); Reddit
posts and listings go through the Reddit helper's source chain. An optional
`query` does server-side extractive filtering (only the passages matching a
keyword/regex), `section` extracts a single heading, and `offset` pages through
content too long to return at once.

The HTTP fetching this sits on lives in `tools/web_fetch.py`; the HTML→content
extraction in `tools/web_extract.py`; the YouTube transcript logic in
`tools/youtube_transcript.py`; Reddit acquisition (OAuth JSON, the Arctic Shift
archive, RSS, Brave excerpts, oEmbed) in `tools/reddit.py`. The companion `search_web` tool is in
`tools/web_search.py`.
"""

import asyncio
from bisect import bisect_right
import json
import logging
import re
import time
from functools import partial
from typing import Annotated
from urllib.parse import unquote, urlparse

import anyio
import regex as safe_regex
from bs4 import BeautifulSoup
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from pydantic import BeforeValidator, Field

from config import web_search_settings as cfg, server_settings, youtube_settings
from .output_schemas import FETCH_PAGE_OUTPUT_SCHEMA
from .serialize import to_json, log_call, debug_enabled, redact_secrets, structured_result
from .tool_annotations import READ_ONLY_EXTERNAL_TOOL
from .youtube_transcript import is_youtube_video_url, fetch_transcript
from .reddit import (
    RedditPostDeletedError,
    acquire_reddit,
    expand_reddit_shortlink,
    is_reddit_shortlink,
    is_reddit_url,
    reddit_notes,
    reddit_query_text,
    reddit_source_url,
)
from .web_fetch import (
    _is_image_resource,
    _is_tika_document,
    _redact_backend_secrets,
    _sniff_document_bytes,
    _tika_extract,
)
from .page_acquire import acquire_page as _acquire_page
from .web_extract import (
    _find_section,
    _heading_anchor_records,
    _markdown_from_soup,
    _page_title,
    _plain_text_from_soup,
    _structured_from_html,
    _standalone_image_description,
    _structured_section_from_html,
    _trim_flagged,
)

log = logging.getLogger(__name__)

# Error convention: every genuine failure raises ToolError, which FastMCP turns
# into a result with `isError: true`, so a model can't mistake the failure for
# page data. A valid-but-empty result is NOT a failure and is returned as normal
# JSON. See the README "Error handling" section.

# The model-facing tool description. Built at registration time so the sibling
# tool reference (search_web) carries the client's tool-name prefix — the same
# prefix the model sees on that tool (see ServerSettings.tool_prefix). The
# return-shape part is a plain string so its JSON braces don't need escaping; the
# prefix is spliced in with `+` rather than an f-string for the same reason.
def _fetch_page_desc(prefix: str) -> str:
    return (
        "Read one web page, document, or YouTube video transcript.\n\n"
        "BASIC USE — this is all most calls need: pass one URL to get that page as "
        "markdown (headings, lists, tables, and links are kept, links as absolute "
        "URLs you can fetch). Prominent images become inline `[Image at this "
        "location: ...]` markers where the image appeared, using page-provided "
        "alt text, captions, or metadata (not visual analysis). Headings include "
        "visible `{#anchor}` markers for precise citations. Source heading IDs can "
        "be appended to the page URL; generated `cite-*` anchors are stable only "
        "within the returned extraction. Structured headings include `citation_url` "
        "when the source provides a real fragment. A direct image URL returns the "
        "same explicit placeholder plus any embedded description. A YouTube video "
        "URL is detected automatically and returns the video's "
        "transcript. The parameters below are optional "
        "refinements — omit them all to get the whole page.\n\n"
        "PAGE OUTLINE / SECTION WORKFLOW:\n"
        "For a " + prefix + "search_web result or a user-supplied URL, call this "
        "tool with mode=\"structured\" to get the page's headings/toc without "
        "returning the full text; then call it again with "
        "section=<heading> (and the default text mode) to read only that section. "
        "Do not fetch the outline first when you already have it.\n\n"
        "OPTIONAL PARAMETERS (leave unset unless you need them):\n"
        "• query — a keyword/phrase or regex (case-insensitive). Returns extractive "
        "match windows plus line ranges, surrounding heading, and quality "
        "(`exact_line`, `literal_substring`, or `regex_pattern`). Use "
        "max_matches/context_lines to control size. Set include_match_toc=true "
        "for a compact TOC of matching headings, transcript timestamps, or line "
        "ranges only. YouTube matches retain [M:SS] timestamps. Zero matches "
        "return an empty result (match_count 0), not an error.\n"
        "• section — a heading's text. Returns only the content under that "
        "heading (in structured mode, only that section's sub-headings/toc).\n"
        '• mode — "text" (the default) returns the page content; "structured" '
        "returns the page outline and metadata (title, description, headings, toc, "
        "JSON-LD, prominent image descriptions).\n"
        "• offset — for CONTINUING a long page only. If a result comes back marked "
        '"truncated", call again with offset set to the "next_offset" value from '
        "that result to read the next chunk. Do NOT set it on a first fetch. HTML "
        "continuations echo the nearest `continuation_anchor`. Offset works for "
        "every format, including JSON and long documents.\n\n"
        "Reads ONE URL per call — to read several pages, call this tool once per "
        "URL. In scripting/codemode clients, independent URLs can be fetched in "
        "parallel and filtered before returning the needed content to the model. "
        "Use it to read an " + prefix + "search_web result in depth, or to read "
        "documents (PDF/Word/Excel/RTF/EPUB).\n\n"
        "Returns JSON {url,original_url?,status?,content_type?,via?,format,content,"
        "anchor?,citation_url?,query?,"
        "match_count?,match_metadata?,matching_toc?,sections?,truncated?,offset?,"
        "continuation_anchor?,next_offset?,"
        "content_length?,content_format?,note?} "
        "(format: "
        "\"youtube_transcript\"|"
        '"markdown"|"text"|"structured"|"section"|"document_text"|"image"|"json").'
    )


# ---------------------------------------------------------------------------
# Content paging / truncation hints
#
# Hints appended to a fetch_page result whose content had to be truncated to fit
# cfg.max_page_chars. `_OFFSET_HINT` always applies: `offset=` is the guaranteed
# way to read the rest of *any* truncated content (it works on JSON and on a
# headingless document, which `query=`/`section=` can't narrow). `_NARROW_HINT`
# is added only for formats those two params can target, so the model can jump
# straight to what it needs instead of paging.
# ---------------------------------------------------------------------------

_OFFSET_HINT = (
    "Content was truncated to fit the size limit; the rest was dropped. To read "
    "the next chunk, retry with `offset=<next_offset>` (the value echoed below)."
)
_NARROW_HINT = (
    " To jump straight to the relevant part instead, retry with `query=` (a "
    "keyword/phrase or regex — returns only the matching passages) or `section=` "
    "(a heading — returns only that section)."
)
_QUERY_NARROW_HINT = (
    " To jump straight to the relevant part instead, retry with `query=` (a "
    "keyword/phrase or regex — returns only the matching passages)."
)
_SECTION_NARROW_HINT = (
    " To narrow the scope to one heading instead, retry with `section=`."
)
_CITATION_ANCHOR_RE = re.compile(r"\{#([^{}\s]+)\}")


def _join_note(existing: str | None, extra: str) -> str:
    """Append `extra` to an existing note (space-separated), or return it alone."""
    return f"{existing} {extra}" if existing else extra


def _youtube_page_limit() -> int:
    """Effective character cap for YouTube transcripts (honors both settings)."""
    caps = [c for c in (cfg.max_page_chars, youtube_settings.max_characters) if c > 0]
    return min(caps) if caps else 0


def _set_content(
    payload: dict,
    content: str,
    *,
    hint: bool = True,
    suggest_query: bool | None = None,
    suggest_section: bool | None = None,
    offset: int = 0,
    max_chars: int | None = None,
) -> None:
    """Slice `content` from `offset`, trim to the page-size cap, store on `payload`.

    `offset` (a character position, default 0) lets the model page through
    content too long to return at once: the rest of a truncated response is
    reachable by re-fetching with ``offset=`` set to the ``next_offset`` echoed
    here. When trimming actually dropped text, set ``payload["truncated"] = True``,
    ``payload["next_offset"]`` to where the next chunk begins, and
    ``payload["content_length"]`` to the full content's size in characters; also fold
    the offset hint into ``payload["note"]``. When `hint` (or explicit
    `suggest_query`/`suggest_section`) is set, additionally add the applicable
    narrowing hints without suggesting parameters that are unsupported or already set.
    """
    total = len(content)
    start = offset if offset > 0 else 0
    if start and start >= total:
        # The model paged past the end — return empty content and say so rather
        # than silently looking like a successful empty fetch.
        payload["content"] = ""
        payload["note"] = _join_note(
            payload.get("note"),
            f"offset {start} is at or past the end of the {total}-char content.",
        )
        return

    limit = cfg.max_page_chars if max_chars is None else max_chars
    body = content[start:] if start else content
    trimmed, truncated = _trim_flagged(body, limit)
    payload["content"] = trimmed
    if start:
        payload["offset"] = start
        anchors = list(_CITATION_ANCHOR_RE.finditer(content[:start]))
        if anchors:
            payload["continuation_anchor"] = anchors[-1].group(1)
    if truncated:
        payload["truncated"] = True
        payload["next_offset"] = start + limit
        payload["content_length"] = total
        payload["note"] = _join_note(payload.get("note"), _OFFSET_HINT)
        want_query = hint if suggest_query is None else suggest_query
        want_section = hint if suggest_section is None else suggest_section
        if want_query and want_section:
            payload["note"] = payload["note"] + _NARROW_HINT
        elif want_query:
            payload["note"] = payload["note"] + _QUERY_NARROW_HINT
        elif want_section:
            payload["note"] = payload["note"] + _SECTION_NARROW_HINT


# ---------------------------------------------------------------------------
# Query (lexical / regex) filtering
#
# `fetch_page`'s optional `query` does server-side extractive filtering: rather
# than returning a whole page (or transcript), it returns only the segments that
# lexically match the query, each with a little surrounding context. This keeps a
# long page or video transcript from flooding the model's context window when it
# only needs the parts about one topic.
# ---------------------------------------------------------------------------

# ReDoS guard. The model's `query` is compiled as arbitrary regex and run over
# every segment of a page, so a pathological pattern (catastrophic backtracking)
# against a long page could pin the CPU. Three bounds keep that in check:
#   * patterns that are over-long or contain a classically dangerous shape are
#     refused as regex and matched as a literal substring instead (see
#     `_compile_query`), and
#   * every `regex` search receives the remaining per-call wall-clock budget, so
#     even one pathological segment is interrupted inside the engine, and
#   * exhausting that budget raises rather than returning incomplete results.
# The matching itself is also offloaded to a worker thread (`_query_payload`),
# consistent with the sync-in-async convention.
_MAX_REGEX_QUERY_CHARS = 200

# Classic catastrophic-backtracking shape: a group that itself contains a
# quantifier and is then immediately quantified — (a+)+, (.*)+, (x* )*. We refuse
# to compile these as regex and fall back to a literal search rather than risk an
# exponential match.
_NESTED_QUANTIFIER_RE = re.compile(r"\([^()]*[+*][^()]*\)\s*[+*{]")

# Wall-clock budget for a single query's complete scan over a page's segments.
# Each search receives only the remaining time, so the bound covers one
# catastrophic match as well as cumulative work across a long page.
_QUERY_MATCH_BUDGET_SECONDS = 2.0


class QueryMatchTimeoutError(RuntimeError):
    """A model-supplied query exhausted its total regex matching budget."""


def _resolve_query_control(
    requested: int | None,
    *,
    default: int,
    maximum: int,
    minimum: int,
) -> int:
    """Resolve a model-requested query control against its safe configured cap."""
    value = default if requested is None or isinstance(requested, bool) else requested
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(value, maximum))


def _compile_query(query: str):
    """Compile the model's `query` into a case-insensitive pattern.

    The query may be a plain keyword/phrase or a regular expression. It is matched
    as a literal substring (via ``regex.escape``) when it is not valid regex (e.g.
    unbalanced brackets in `cost (usd)`), or when it trips the ReDoS guard — too
    long, or containing a nested-quantifier shape prone to catastrophic
    backtracking — so a naive query still works while a dangerous one can't stall
    the server.
    """
    if len(query) <= _MAX_REGEX_QUERY_CHARS and not _NESTED_QUANTIFIER_RE.search(query):
        try:
            return safe_regex.compile(query, safe_regex.IGNORECASE)
        except safe_regex.error:
            pass
    return safe_regex.compile(safe_regex.escape(query), safe_regex.IGNORECASE)


def _segment_text(text: str) -> list[str]:
    """Split readable text (or a transcript) into the units query matching works on.

    A segment is one line of `_plain_text_from_html` output (≈ a paragraph) or
    one transcript caption line (which carries its [timestamp] when timestamps
    are enabled). Blank lines are dropped.
    """
    return [s for s in (ln.strip() for ln in text.split("\n")) if s]


_HEADING_ANCHOR_LINE_RE = re.compile(
    r"^(?:#{1,6}\s+)?(.+?)\s+\{#([^{}\s]+)\}\s*$"
)
_TRANSCRIPT_TIMESTAMP_RE = re.compile(r"^\[((?:\d+:)?\d{1,2}:\d{2})\]")
_MATCH_QUALITY_RANK = {"regex_pattern": 0, "literal_substring": 1, "exact_line": 2}


def _heading_from_line(
    line: str,
    line_idx: int,
    heading_lookup: dict[str, dict] | None = None,
) -> dict | None:
    match = _HEADING_ANCHOR_LINE_RE.match(line)
    if not match:
        return None
    anchor = match.group(2)
    heading = {
        "text": match.group(1).strip(),
        "anchor": anchor,
        "line": line_idx + 1,
    }
    if heading_lookup and anchor in heading_lookup:
        heading.update(heading_lookup[anchor])
        heading["line"] = line_idx + 1
    return heading


def _heading_key(heading: dict | None) -> str | None:
    if not heading:
        return None
    return heading.get("anchor") or heading.get("text")


def _match_quality(line: str, query: str) -> str:
    """Small lexical-quality label; regex-only matches are explicitly identified."""
    normalized_line = " ".join(line.casefold().split())
    normalized_query = " ".join(query.casefold().split())
    if normalized_query and normalized_line == normalized_query:
        return "exact_line"
    if query.casefold() in line.casefold():
        return "literal_substring"
    return "regex_pattern"


def _extract_matches(
    text: str,
    query: str,
    *,
    context: int,
    max_windows: int,
    default_heading: dict | None = None,
    heading_lookup: dict[str, dict] | None = None,
    match_segments: list[str | None] | None = None,
) -> tuple[list[dict], int, int]:
    """Find matching nonblank lines and return bounded, metadata-rich windows.

    `match_segments`, when given, holds the text to match for each segment of
    `text` (aligned with `_segment_text(text)`); None marks a context-only line
    that is shown in windows but never matched, such as a byline. A length
    mismatch is ignored and every segment is matched as displayed.
    """
    segments = _segment_text(text)
    if not segments:
        return [], 0, 0
    if match_segments is None or len(match_segments) != len(segments):
        match_segments = list(segments)

    pattern = _compile_query(query)
    # Give every search only the time remaining in the shared budget. Unlike a
    # deadline check after `re.search`, `regex` can interrupt catastrophic
    # backtracking within a single segment. Never return partial scan results.
    deadline = time.monotonic() + _QUERY_MATCH_BUDGET_SECONDS
    match_idxs = []
    for i, seg in enumerate(match_segments):
        if seg is None:
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise QueryMatchTimeoutError(
                f"Query matching exceeded {_QUERY_MATCH_BUDGET_SECONDS:g} seconds."
            )
        try:
            if pattern.search(seg, timeout=remaining):
                match_idxs.append(i)
        except TimeoutError as exc:
            raise QueryMatchTimeoutError(
                f"Query matching exceeded {_QUERY_MATCH_BUDGET_SECONDS:g} seconds."
            ) from exc
    if not match_idxs:
        return [], 0, 0

    # Resolve each match's surrounding heading in one pass. Do not merge windows
    # across heading boundaries: keeping sections separate makes their metadata
    # and optional matching-only TOC precise.
    match_set = set(match_idxs)
    match_headings: dict[int, dict | None] = {}
    heading_positions = []
    current_heading = default_heading
    for idx, segment in enumerate(segments):
        line_heading = _heading_from_line(segment, idx, heading_lookup)
        if line_heading:
            current_heading = line_heading
            heading_positions.append(idx)
        if idx in match_set:
            match_headings[idx] = current_heading

    bounds: list[dict] = []
    for idx in match_idxs:
        heading = match_headings[idx]
        section_start = heading["line"] - 1 if heading and heading.get("line") else 0
        next_heading_pos = bisect_right(heading_positions, idx)
        section_end = (
            heading_positions[next_heading_pos] - 1
            if next_heading_pos < len(heading_positions)
            else len(segments) - 1
        )
        start = max(section_start, idx - context)
        end = min(section_end, idx + context)
        heading_key = _heading_key(match_headings[idx])
        if (
            bounds
            and start <= bounds[-1]["end"] + 1
            and heading_key == bounds[-1]["heading_key"]
        ):
            bounds[-1]["end"] = max(bounds[-1]["end"], end)
            bounds[-1]["match_idxs"].append(idx)
        else:
            bounds.append(
                {
                    "start": start,
                    "end": end,
                    "heading_key": heading_key,
                    "match_idxs": [idx],
                }
            )

    windows = []
    for bound in bounds[:max_windows]:
        start = bound["start"]
        end = bound["end"]
        window_match_idxs = bound["match_idxs"]
        first_match = window_match_idxs[0]
        heading = match_headings[first_match]
        lines = segments[start : end + 1]
        if heading and heading.get("line") and heading["line"] - 1 < start:
            lines.insert(0, segments[heading["line"] - 1])
        qualities = [
            _match_quality(match_segments[idx] or segments[idx], query)
            for idx in window_match_idxs
        ]
        quality = max(qualities, key=_MATCH_QUALITY_RANK.__getitem__)
        windows.append(
            {
                "content": "\n".join(lines),
                "line_start": start + 1,
                "line_end": end + 1,
                "match_lines": [idx + 1 for idx in window_match_idxs],
                "heading": heading,
                "match_quality": quality,
                "_first_match_text": segments[first_match],
            }
        )
    return windows, len(match_idxs), len(bounds)


def _format_match_windows(windows: list[str]) -> str:
    """Join match windows, labeling separate extractive passages."""
    if len(windows) == 1:
        return windows[0]
    total = len(windows)
    return "\n\n".join(
        f"───── match {i} of {total} ─────\n{w}" for i, w in enumerate(windows, 1)
    )


def _matching_toc(windows: list[dict], kind: str) -> list[dict]:
    """Build a compact TOC containing only sections represented by matches."""
    entries: dict[tuple, dict] = {}
    for window_number, window in enumerate(windows, 1):
        heading = window.get("heading")
        if heading:
            key = ("heading", heading.get("anchor") or heading.get("text"))
            label = heading.get("text") or "Untitled section"
            extra = {
                field: heading[field]
                for field in ("anchor", "citation_url")
                if heading.get(field)
            }
        else:
            timestamp_match = _TRANSCRIPT_TIMESTAMP_RE.match(
                window.get("_first_match_text") or ""
            )
            if timestamp_match and "transcript" in kind:
                timestamp = timestamp_match.group(1)
                key = ("timestamp", timestamp)
                label = f"Transcript at {timestamp}"
                extra = {"timestamp": timestamp}
            else:
                key = ("lines", window["line_start"], window["line_end"])
                label = f"Lines {window['line_start']}-{window['line_end']}"
                extra = {}
        entry = entries.get(key)
        if entry is None:
            entry = {
                "label": label,
                **extra,
                "match_count": 0,
                "windows": [],
            }
            entries[key] = entry
        entry["match_count"] += len(window["match_lines"])
        entry["windows"].append(window_number)
    return list(entries.values())


async def _query_payload(
    text: str,
    query: str,
    url: str,
    *,
    kind: str,
    max_matches: int,
    context_lines: int,
    include_match_toc: bool,
    default_heading: dict | None = None,
    heading_lookup: dict[str, dict] | None = None,
    match_segments: list[str | None] | None = None,
) -> dict:
    """Filter text into bounded match windows plus line/heading metadata."""
    try:
        windows, match_count, total_windows = await anyio.to_thread.run_sync(
            partial(
                _extract_matches,
                text,
                query,
                context=context_lines,
                max_windows=max_matches,
                default_heading=default_heading,
                heading_lookup=heading_lookup,
                match_segments=match_segments,
            )
        )
    except QueryMatchTimeoutError:
        raise ToolError(
            f"Query regex {query!r} took too long to evaluate on {url}. "
            "Use a simpler regex or a literal keyword/phrase."
        )
    if not windows:
        payload = {
            "query": query,
            "match_count": 0,
            "sections": 0,
            "context_lines": context_lines,
            "line_numbering": "1-based nonblank lines in searched content",
            "match_metadata": [],
            "content": "",
            "note": (
                f"No {kind} matching query {query!r} found on {url}. "
                "This is an empty result, not a fetch failure — the page was "
                "retrieved successfully. Try a simpler keyword or a different "
                "spelling, loosen the regex, or omit `query` to retrieve the "
                "full content."
            ),
        }
        if include_match_toc:
            payload["matching_toc"] = []
        return payload

    metadata = []
    for window_number, window in enumerate(windows, 1):
        metadata.append(
            {
                "window": window_number,
                "line_start": window["line_start"],
                "line_end": window["line_end"],
                "match_lines": window["match_lines"],
                "heading": window.get("heading"),
                "match_quality": window["match_quality"],
            }
        )
    payload = {
        "query": query,
        "match_count": match_count,
        "sections": len(windows),
        "context_lines": context_lines,
        "line_numbering": "1-based nonblank lines in searched content",
        "match_metadata": metadata,
        "content": _format_match_windows([window["content"] for window in windows]),
    }
    if include_match_toc:
        payload["matching_toc"] = _matching_toc(windows, kind)
    if total_windows > len(windows):
        payload["note"] = (
            f"{total_windows} matching sections found; showing the first "
            f"{len(windows)}. Increase `max_matches` within its cap or refine "
            "`query` to narrow the results."
        )
    return payload


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------

def _provenance(
    url: str,
    fetch_url: str,
    status: int | None,
    ctype: str | None,
    via: str | None,
) -> dict:
    """Diagnostic fetch fields (original_url / status / content_type / via) to
    splice into a fetch_page payload.

    On the happy path — HTTP 200, a direct fetch, and an un-rewritten URL — these
    just burn the model's context window, so they're omitted. They reappear only
    when something the model should know about deviated from that path (a non-200
    status, a FlareSolverr fallback, a rewritten URL), or when MCP_DEBUG forces
    the full picture for troubleshooting.
    """
    debug = debug_enabled()
    out: dict = {}
    if debug or fetch_url != url:
        out["original_url"] = url
    error = status is not None and status != 200
    if debug or error:
        out["status"] = status
        if ctype is not None:
            out["content_type"] = ctype
    if via is not None and (debug or via != "direct"):
        out["via"] = via
    return out


# ---------------------------------------------------------------------------
# Single-URL fetch
# ---------------------------------------------------------------------------

# `_render_text_mode` and `_parse_section` parse the page HTML and run
# markdownify — both CPU-bound — so callers offload them to a worker thread
# (`anyio.to_thread.run_sync`), per the sync-in-async convention: on the
# single-process server an inline parse of a large page would stall every other
# in-flight tool call. Each parses the HTML exactly once and pulls the title from
# the same soup, rather than the old title-parse-then-render-parse double pass.

def _render_text_mode(
    html: str, base_url: str
) -> tuple[str | None, str, str, dict[str, dict]]:
    """Return ``(title, body, format, heading_lookup)`` for text mode.

    The title is read before the markdown/plain render mutates the soup, so the
    document is parsed a single time. CPU-bound — offload via the caller.
    """
    soup = BeautifulSoup(html, "lxml")
    title = _page_title(soup)
    heading_lookup = {
        record["anchor"]: dict(record)
        for record in _heading_anchor_records(soup, base_url).values()
    }
    if cfg.markdown:
        return (
            title,
            _markdown_from_soup(soup, base_url, cfg.max_image_descriptions),
            "markdown",
            heading_lookup,
        )
    return (
        title,
        _plain_text_from_soup(soup, base_url, cfg.max_image_descriptions),
        "text",
        heading_lookup,
    )


def _soup_is_contentless(soup: BeautifulSoup) -> bool:
    """Check whether an already-parsed soup lacks any readable words, without markdownify."""
    root = soup.find("article") or soup.find("main") or soup.body or soup
    for t in soup(["script", "style", "noscript", "template", "iframe", "svg"]):
        t.decompose()
    return _is_contentless(root.get_text(" ", strip=True))


def _parse_section(
    html: str, section: str, base_url: str = ""
) -> tuple[str | None, dict | None, list[str], dict[str, dict], bool]:
    """Parse page HTML once for section mode.

    Returns ``(title, section_data, available_headings, heading_lookup, is_contentless)``.
    ``section_data`` is the `_find_section` result (or None when the heading wasn't
    found, in which case ``available_headings`` lists the page's headings for the
    error message). `base_url` is threaded to `_find_section` so the section's
    reference/citation links resolve to followable URLs. CPU-bound — offload via
    the caller.
    """
    soup = BeautifulSoup(html, "lxml")
    title = _page_title(soup)
    anchor_records = _heading_anchor_records(soup, base_url)
    heading_lookup = {
        record["anchor"]: dict(record)
        for record in anchor_records.values()
    }
    section_data = _find_section(
        soup,
        section,
        base_url,
        cfg.max_image_descriptions,
        anchor_records=anchor_records,
    )
    if section_data is not None:
        is_contentless = (
            _is_contentless(section_data["text"]) and _soup_is_contentless(soup)
        )
        return title, section_data, [], heading_lookup, is_contentless
    available = [
        h.get_text(" ", strip=True)
        for h in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"])
    ]
    available = [a for a in (a.strip() for a in available) if a][: cfg.max_enrich_headings]
    is_contentless = _soup_is_contentless(soup)
    return title, None, available, heading_lookup, is_contentless


# A run of two or more letters — i.e. an actual word. A rendered body without
# even one has no readable text and is an empty shell, even when it isn't
# strictly whitespace: a JS page that only partly rendered (a direct fetch of a
# client-side app, or a FlareSolverr snapshot taken before a lazy XHR resolved)
# can leave stray punctuation like "; ;" that defeats a bare `.strip()` test.
_WORD_RE = re.compile(r"[^\W\d_]{2,}")


def _is_contentless(body: str) -> bool:
    """True if `body` has no readable text (not one word of 2+ letters)."""
    return not _WORD_RE.search(body)


def _standalone_image_marker(
    url: str, ctype: str, text: str | None, body: bytes | None
) -> tuple[str, dict]:
    """Build explicit text standing in for a directly fetched image."""
    description, source = _standalone_image_description(text, body)
    filename = unquote((urlparse(url).path or "").rsplit("/", 1)[-1]).strip()
    filename = filename[:200] if filename else None
    media_type = (ctype or "").split(";", 1)[0].strip().lower() or "image"

    fields: dict = {"media_type": media_type}
    if filename:
        fields["filename"] = filename
    if description:
        fields["description"] = description
        fields["description_source"] = source
        marker = f"[Image at this location: {description}]"
    else:
        identity = f' file "{filename}"' if filename else ""
        marker = (
            f"[Image at this location: standalone image{identity} ({media_type}); "
            "no alt text, caption, or embedded description was available.]"
        )
    return marker, fields


def _unsupported_media_error(
    fetch_url: str, status: int | None, ctype: str, size: int | None
) -> ToolError:
    """Actionable ToolError for fetched bytes this tool cannot extract."""
    details = []
    if status is not None:
        details.append(f"HTTP {status}")
    details.append(f"Content-Type {ctype!r}" if ctype else "no Content-Type header")
    if size is not None:
        details.append(f"{size} bytes")
    return ToolError(
        f"{fetch_url} was fetched successfully ({', '.join(details)}), but this "
        "tool cannot extract that media type. fetch_page can read HTML/text/JSON, "
        "standalone image metadata, YouTube transcripts, and document files such "
        "as PDF, Word, Excel, "
        "PowerPoint, OpenDocument, RTF, and EPUB via Tika. Use a browser/direct "
        "download for this file, or fetch a text/HTML/document version of the "
        "same content."
    )




async def _fetch_youtube_payload(
    url: str,
    *,
    query: str | None,
    offset: int,
    max_matches: int,
    context_lines: int,
    include_match_toc: bool,
) -> dict:
    """Build a fetch_page payload for a YouTube video transcript."""
    # Force timestamps on when filtering so each matched caption line carries
    # the [M:SS] marker the caller is usually after.
    transcript = await fetch_transcript(url, force_timestamps=bool(query))
    payload = {
        "url": url,
        **_provenance(url, url, 200, None, None),
        "format": "youtube_transcript",
    }
    yt_limit = _youtube_page_limit()
    if query:
        # Keep the metadata header (video id/language/source) for context and
        # filter only the transcript body that follows the "---" rule.
        header, sep, body = transcript.partition("\n---\n")
        qres = await _query_payload(
            body or transcript,
            query,
            url,
            kind="transcript segment",
            max_matches=max_matches,
            context_lines=context_lines,
            include_match_toc=include_match_toc,
        )
        filtered = f"{header}{sep}{qres.pop('content')}" if sep else qres.pop("content")
        payload.update(qres)
        _set_content(payload, filtered, offset=offset, hint=False, max_chars=yt_limit)
    else:
        _set_content(payload, transcript, offset=offset, hint=False, max_chars=yt_limit)
        if payload.get("truncated"):
            payload["note"] = _join_note(
                payload.get("note"),
                "To jump straight to relevant transcript lines instead, retry with `query=`.",
            )
    return payload


async def _fetch_reddit_payload(
    url: str,
    *,
    query: str | None,
    offset: int,
    max_matches: int,
    context_lines: int,
    include_match_toc: bool,
    reddit_url: str | None = None,
) -> dict:
    """Acquire and format a Reddit post or listing payload.

    ``reddit_url`` is the canonical Reddit URL to acquire when it differs from
    the caller's ``url`` (an expanded redd.it shortlink); ``url`` stays the
    reported ``original_url``.
    """
    target = reddit_url or url
    try:
        fetched, compact, reddit_source, reddit_trace = await acquire_reddit(target)
    except RedditPostDeletedError as exc:
        raise ToolError(f"{url}: {exc}")
    except Exception as exc:
        detail = _redact_backend_secrets(exc, cfg.reddit_client_secret)
        raise ToolError(f"Fetch failed for {url}: {detail}")

    source_url = reddit_source_url(target, reddit_source, fetched)
    status = fetched.get("status")
    ctype = (fetched.get("content_type") or "").lower()
    payload = {
        "url": source_url,
        **_provenance(url, source_url, status, ctype, fetched.get("via")),
        "format": "json",
    }
    if query:
        # Search a readable rendering (one heading per post/comment/item)
        # rather than the single-line JSON, so matches are extractive windows
        # that name the comment they came from.
        searchable, heading_lookup, match_segments = await anyio.to_thread.run_sync(
            reddit_query_text, compact
        )
        qres = await _query_payload(
            searchable,
            query,
            url,
            kind="Reddit titles or text",
            max_matches=max_matches,
            context_lines=context_lines,
            include_match_toc=include_match_toc,
            heading_lookup=heading_lookup,
            match_segments=match_segments,
        )
        payload["format"] = "text"
        matched = qres.pop("content")
        query_note = qres.pop("note", None)
        payload.update(qres)
        if query_note:
            payload["note"] = query_note
        _set_content(payload, matched, hint=False, offset=offset)
    else:
        _set_content(payload, to_json(compact), hint=False, offset=offset)
        if payload.get("truncated"):
            payload["note"] = _join_note(
                payload.get("note"),
                "To find specific comments instead of paging, retry with "
                "`query=` (a keyword/phrase or regex).",
            )
    for note in reddit_notes(
        compact, reddit_source, reddit_trace, debug=debug_enabled()
    ):
        payload["note"] = _join_note(payload.get("note"), note)
    return payload


async def _extract_document_payload(
    url: str,
    fetch_url: str,
    fetched: dict,
    *,
    status: int | None,
    ctype: str,
    via: str | None,
    query: str | None,
    offset: int,
    max_matches: int,
    context_lines: int,
    include_match_toc: bool,
) -> dict:
    """Extract and format a document (PDF/Office/EPUB/etc.) via Tika or Firecrawl."""
    if fetched.get("resource_kind") == "document_text":
        extracted = fetched.get("text") or ""
        if not extracted:
            raise ToolError(
                f"Document recovery returned no text (url={fetch_url}, status={status})."
            )
    else:
        body = fetched.get("bytes")
        if not body and fetched.get("text"):
            body = fetched["text"].encode("utf-8", errors="replace")
        if not body:
            raise ToolError(f"Document returned no content (url={fetch_url}, status={status}).")
        try:
            extracted = await anyio.to_thread.run_sync(
                partial(
                    _tika_extract,
                    body,
                    cfg.tika_url,
                    timeout=cfg.tika_timeout_seconds,
                    ocr_strategy=cfg.tika_ocr_strategy,
                    ocr_retry=cfg.tika_ocr_retry,
                    max_output_bytes=cfg.max_download_bytes,
                )
            )
        except Exception as exc:
            detail = _redact_backend_secrets(exc)
            raise ToolError(f"Document extraction failed for {fetch_url}: {detail}")
    doc_payload = {
        "url": fetch_url,
        **_provenance(url, fetch_url, status, ctype or "application/octet-stream", via),
        "format": "document_text",
        "content_format": "markdown",
    }
    if query:
        qres = await _query_payload(
            extracted,
            query,
            fetch_url,
            kind="document content",
            max_matches=max_matches,
            context_lines=context_lines,
            include_match_toc=include_match_toc,
        )
        doc_payload.update(qres)
        _set_content(doc_payload, qres["content"], offset=offset, hint=False)
    else:
        _set_content(
            doc_payload,
            extracted,
            offset=offset,
            suggest_query=True,
            suggest_section=False,
        )
    return doc_payload


async def _extract_image_payload(
    url: str,
    fetch_url: str,
    fetched: dict,
    *,
    status: int | None,
    ctype: str,
    via: str | None,
    section: str | None,
    query: str | None,
    offset: int,
    max_matches: int,
    context_lines: int,
    include_match_toc: bool,
) -> dict:
    """Format an explicit metadata placeholder for a standalone image."""
    if section:
        raise ToolError(
            "A standalone image has no heading sections; omit `section`."
        )
    marker, image_fields = await anyio.to_thread.run_sync(
        _standalone_image_marker,
        fetch_url,
        ctype,
        fetched.get("text"),
        fetched.get("bytes"),
    )
    image_payload = {
        "url": fetch_url,
        **_provenance(url, fetch_url, status, ctype, via),
        "format": "image",
        **image_fields,
        "note": (
            "The content marker is returned in place of the image. Any "
            "description comes from embedded metadata, not visual analysis."
        ),
    }
    if query:
        qres = await _query_payload(
            marker,
            query,
            fetch_url,
            kind="image metadata",
            max_matches=max_matches,
            context_lines=context_lines,
            include_match_toc=include_match_toc,
        )
        marker = qres.pop("content")
        extra_note = qres.pop("note", None)
        image_payload.update(qres)
        if extra_note:
            image_payload["note"] = _join_note(image_payload.get("note"), extra_note)
    _set_content(image_payload, marker, hint=False, offset=offset)
    return image_payload


async def _extract_structured_payload(
    url: str,
    fetch_url: str,
    text: str,
    *,
    status: int | None,
    ctype: str,
    via: str | None,
    section: str | None,
    firecrawl_title: str | None,
) -> dict:
    """Extract structured metadata (whole page or single heading subtree)."""
    if section:
        try:
            structured, available = await anyio.to_thread.run_sync(
                _structured_section_from_html,
                text,
                fetch_url,
                section,
                cfg.max_image_descriptions,
                cfg.max_enrich_headings,
            )
        except Exception as e:
            raise ToolError(f"Failed to parse HTML for {fetch_url}: {e}")
        if structured is None:
            available = available[: cfg.max_enrich_headings]
            available_str = "; ".join(available) if available else "(none found)"
            raise ToolError(
                f"Section '{section}' not found on {fetch_url}. "
                f"Available headings: {available_str}. "
                "Retry with one of those headings, or omit `section` to fetch "
                "the whole page."
            )
    else:
        try:
            structured = await anyio.to_thread.run_sync(
                _structured_from_html,
                text,
                fetch_url,
                cfg.max_image_descriptions,
                cfg.max_enrich_headings,
            )
        except Exception as e:
            raise ToolError(f"Failed to parse HTML for {fetch_url}: {e}")
    if firecrawl_title:
        structured["title"] = firecrawl_title
    # Cap headings and the (heading-derived) toc together so they stay aligned.
    if structured.get("headings"):
        structured["headings"] = structured["headings"][: cfg.max_enrich_headings]
    if structured.get("toc"):
        structured["toc"] = structured["toc"][: cfg.max_enrich_headings]
    return {
        "url": fetch_url,
        **_provenance(url, fetch_url, status, ctype, via),
        "format": "structured",
        "content": structured,
    }


async def _extract_section_payload(
    url: str,
    fetch_url: str,
    text: str,
    *,
    status: int | None,
    ctype: str,
    via: str | None,
    section: str,
    firecrawl_title: str | None,
    query: str | None,
    offset: int,
    max_matches: int,
    context_lines: int,
    include_match_toc: bool,
) -> dict:
    """Extract one heading's section in text mode (with optional in-section query)."""
    try:
        soup_title, section_data, available, heading_lookup, is_contentless = (
            await anyio.to_thread.run_sync(
                _parse_section, text, section, fetch_url
            )
        )
        soup_title = firecrawl_title or soup_title
    except Exception as e:
        raise ToolError(f"Failed to parse HTML for {fetch_url}: {e}")
    if is_contentless:
        raise ToolError(
            f"{fetch_url} produced no extractable text after page acquisition."
        )
    if section_data is None:
        available_str = "; ".join(available) if available else "(none found)"
        raise ToolError(
            f"Section '{section}' not found on {fetch_url}. "
            f"Available headings: {available_str}. "
            "Retry with one of those headings, or omit `section` to fetch "
            "the whole page."
        )

    section_payload = {
        "url": fetch_url,
        **_provenance(url, fetch_url, status, ctype, via),
        "format": "section",
        "title": soup_title,
        "matched_heading": section_data["matched_heading"],
        "anchor": section_data["anchor"],
        "level": section_data["level"],
        "next_heading": section_data["next_heading"],
        "next_heading_anchor": section_data["next_heading_anchor"],
    }
    for field in ("source_fragment", "citation_url"):
        if field in section_data:
            section_payload[field] = section_data[field]
    if query:
        default_heading = {
            "text": section_data["matched_heading"],
            "anchor": section_data["anchor"],
        }
        if section_data.get("citation_url"):
            default_heading["citation_url"] = section_data["citation_url"]
        qres = await _query_payload(
            section_data["text"],
            query,
            fetch_url,
            kind="content in that section",
            max_matches=max_matches,
            context_lines=context_lines,
            include_match_toc=include_match_toc,
            default_heading=default_heading,
            heading_lookup=heading_lookup,
        )
        section_payload.update(qres)
        section_body = (
            f"# {section_data['matched_heading']} {{#{section_data['anchor']}}}\n\n"
            f"{qres['content']}"
        ).strip()
    else:
        section_body = (
            f"# {section_data['matched_heading']} {{#{section_data['anchor']}}}\n\n"
            f"{section_data['text']}"
        ).strip()
    _set_content(
        section_payload,
        section_body,
        offset=offset,
        suggest_query=not query,
        suggest_section=False,
    )
    return section_payload


async def _fetch_one(
    url: str,
    mode: str = "text",
    section: str | None = None,
    query: str | None = None,
    offset: int = 0,
    max_matches: int | None = None,
    context_lines: int | None = None,
    include_match_toc: bool = False,
) -> dict:
    """Fetch a single URL and return its result payload dict.

    Shared by fetch_page for both the one-URL and list-of-URLs paths. Raises
    ToolError on a genuine failure (caught per-URL in the batch path).
    `offset` resumes truncated content at that character position.
    """
    if not url or not isinstance(url, str):
        raise ToolError("Missing url.")
    url = url.strip()
    if not re.match(r"^https?://", url, re.I):
        raise ToolError(f"Invalid URL: {url}")

    query = (query or "").strip() or None
    resolved_max_matches = _resolve_query_control(
        max_matches,
        default=cfg.max_query_matches,
        maximum=cfg.max_query_matches,
        minimum=1,
    )
    resolved_context_lines = _resolve_query_control(
        context_lines,
        default=cfg.query_context_segments,
        maximum=cfg.max_query_context_lines,
        minimum=0,
    )

    mode = (mode or "text").lower().strip()
    if mode not in ("text", "structured"):
        raise ToolError(f"Invalid mode '{mode}'. Use 'text' or 'structured'.")

    # A YouTube video URL has no useful scrapeable page content — the actual
    # content is the spoken transcript. Detect it and return the transcript
    # directly (via the YouTube helper) instead of fetching the watch page,
    # so the model needs only this one tool for both web pages and videos.
    if is_youtube_video_url(url):
        return await _fetch_youtube_payload(
            url,
            query=query,
            offset=offset,
            max_matches=resolved_max_matches,
            context_lines=resolved_context_lines,
            include_match_toc=include_match_toc,
        )

    section = (section or "").strip() or None

    if is_reddit_shortlink(url):
        expanded = expand_reddit_shortlink(url)
        if expanded is None:
            # Never fall through to the browser: the redirect target is
            # www.reddit.com HTML, which only serves a bot challenge.
            raise ToolError(
                f"Unsupported Reddit shortlink {url}: expected "
                "https://redd.it/<post id>. Pass the full reddit.com post URL instead."
            )
        return await _fetch_reddit_payload(
            url,
            query=query,
            offset=offset,
            max_matches=resolved_max_matches,
            context_lines=resolved_context_lines,
            include_match_toc=include_match_toc,
            reddit_url=expanded,
        )

    if is_reddit_url(url):
        return await _fetch_reddit_payload(
            url,
            query=query,
            offset=offset,
            max_matches=resolved_max_matches,
            context_lines=resolved_context_lines,
            include_match_toc=include_match_toc,
        )

    fetch_url = url
    try:
        # The acquisition module owns the complete browser-first policy: direct
        # resource probe, FlareSolverr, quality assessment, optional classifier,
        # circuit breaker, hedge, and Firecrawl fallback.
        fetched = await _acquire_page(fetch_url)
    except Exception as exc:
        detail = _redact_backend_secrets(exc)
        detail = detail.strip() or type(exc).__name__
        raise ToolError(f"Fetch failed for {fetch_url}: {detail}")

    if fetched is None:  # Defensive invariant for type checkers and future edits.
        raise ToolError(f"Fetch failed for {fetch_url}: no acquisition result")

    resolved_url = fetched.get("url")
    if isinstance(resolved_url, str) and resolved_url.strip():
        fetch_url = resolved_url.strip()

    status = fetched["status"]
    ctype = (fetched.get("content_type") or "").lower()
    via = fetched.get("via")

    # Direct non-HTML resources do not go through browser recovery. Never return
    # an HTTP error payload as if it were the requested JSON/document/text file.
    if status is not None and status >= 400:
        raise ToolError(
            f"{fetch_url} returned HTTP {status}; page content was not returned."
        )

    # Firecrawl's `html` format is cleaned page HTML and may omit the document
    # head. A body-level widget can then contain the first remaining <title>
    # element (Best Buy's embedded reCAPTCHA does this), which BeautifulSoup's
    # broad `soup.title` lookup would mistake for the page title. Firecrawl
    # provides the canonical page title separately in response metadata, so
    # retain it as the authoritative title for this fetch source.
    firecrawl_title = (
        fetched.get("title").strip()
        if via == "firecrawl"
        and isinstance(fetched.get("title"), str)
        and fetched["title"].strip()
        else None
    )

    # Document handling: PDF, Office, OpenDocument, RTF, EPUB, etc. are routed
    # to Apache Tika 4 and returned as Markdown, regardless of requested mode.
    if (
        fetched.get("resource_kind") in ("document", "document_text")
        or _is_tika_document(ctype, fetch_url)
        or _sniff_document_bytes(fetched.get("bytes"))
    ):
        return await _extract_document_payload(
            url,
            fetch_url,
            fetched,
            status=status,
            ctype=ctype,
            via=via,
            query=query,
            offset=offset,
            max_matches=resolved_max_matches,
            context_lines=resolved_context_lines,
            include_match_toc=include_match_toc,
        )

    # Standalone images return an explicit metadata placeholder rather than
    # failing as unsupported binary media.
    if (
        fetched.get("resource_kind") == "image"
        or _is_image_resource(ctype, fetch_url, fetched.get("bytes"))
    ):
        return await _extract_image_payload(
            url,
            fetch_url,
            fetched,
            status=status,
            ctype=ctype,
            via=via,
            section=section,
            query=query,
            offset=offset,
            max_matches=resolved_max_matches,
            context_lines=resolved_context_lines,
            include_match_toc=include_match_toc,
        )

    if fetched.get("bytes") is not None and fetched.get("text") is None:
        raise _unsupported_media_error(
            fetch_url, status, ctype, len(fetched.get("bytes") or b"")
        )

    text = fetched.get("text") or ""

    # JSON responses
    if "json" in ctype:
        try:
            compact = json.loads(text)
            json_payload = {
                "url": fetch_url,
                **_provenance(url, fetch_url, status, ctype or "application/json", via),
                "format": "json",
            }
            # query=/section= can't narrow JSON, so flag truncation without
            # the retry hint that points at them — but offset= still pages it.
            _set_content(json_payload, to_json(compact), hint=False, offset=offset)
            return json_payload
        except Exception:
            pass

    # HTML / text: each branch parses the HTML exactly once.
    if mode == "structured" and not query:
        return await _extract_structured_payload(
            url,
            fetch_url,
            text,
            status=status,
            ctype=ctype,
            via=via,
            section=section,
            firecrawl_title=firecrawl_title,
        )

    if section:
        return await _extract_section_payload(
            url,
            fetch_url,
            text,
            status=status,
            ctype=ctype,
            via=via,
            section=section,
            firecrawl_title=firecrawl_title,
            query=query,
            offset=offset,
            max_matches=resolved_max_matches,
            context_lines=resolved_context_lines,
            include_match_toc=include_match_toc,
        )

    try:
        soup_title, plain, text_format, heading_lookup = await anyio.to_thread.run_sync(
            _render_text_mode, text, fetch_url
        )
        soup_title = firecrawl_title or soup_title
    except Exception as e:
        raise ToolError(f"Failed to parse HTML for {fetch_url}: {e}")

    # Acquisition already rejected empty/block/error renders. Keep a final
    # extraction-level invariant in case a parser removes all nominally visible
    # content.
    if _is_contentless(plain):
        raise ToolError(
            f"{fetch_url} produced no extractable text after page acquisition."
        )

    # An undetected/bypassed block can't reach here: a detected wall on the
    # direct response already raised above, and a FlareSolverr success has
    # via="flaresolverr". So no block note is needed on this path.
    text_payload = {
        "url": fetch_url,
        **_provenance(url, fetch_url, status, ctype, via),
        "format": text_format,
        "title": soup_title,
    }

    if query:
        qres = await _query_payload(
            plain,
            query,
            fetch_url,
            kind="content",
            max_matches=resolved_max_matches,
            context_lines=resolved_context_lines,
            include_match_toc=include_match_toc,
            heading_lookup=heading_lookup,
        )
        content = qres.pop("content")
        if soup_title:
            content = f"{soup_title}\n\n{content}"
        text_payload.update(qres)
        _set_content(
            text_payload,
            content,
            offset=offset,
            suggest_query=False,
            suggest_section=True,
        )
    else:
        if soup_title:
            plain = f"{soup_title}\n\n{plain}"
        _set_content(text_payload, plain, offset=offset)

    return text_payload


def register(mcp: FastMCP) -> None:
    @mcp.tool(
        description=_fetch_page_desc(server_settings.tool_prefix),
        annotations=READ_ONLY_EXTERNAL_TOOL,
        output_schema=FETCH_PAGE_OUTPUT_SCHEMA,
    )
    async def fetch_page(
        url: str,
        mode: str = "text",
        section: str | None = None,
        query: str | None = None,
        max_matches: Annotated[
            int | None,
            Field(
                description=(
                    f"Maximum match windows returned when query is set, up to "
                    f"{cfg.max_query_matches} (larger is clamped); omit for the max."
                )
            ),
        ] = None,
        context_lines: Annotated[
            int | None,
            Field(
                description=(
                    f"Surrounding nonblank lines on each side of each query match, "
                    f"0-{cfg.max_query_context_lines}; default "
                    f"{min(cfg.query_context_segments, cfg.max_query_context_lines)}."
                )
            ),
        ] = None,
        include_match_toc: bool = False,
        # Pydantic's lax mode coerces JSON true/false to 1/0 before the body
        # runs, so drop booleans at validation time (they mean "no offset").
        offset: Annotated[
            int | None,
            BeforeValidator(lambda v: None if isinstance(v, bool) else v),
        ] = None,
    ) -> ToolResult:
        """Fetch one web page / YouTube transcript. The model-facing guidance
        lives in the @mcp.tool(description=...) above.

        :param url: One http/https URL to read.
        :param mode: "text" (default; returns the page content) or "structured"
            (returns the page outline and metadata, including headings/toc). Omit
            for "text".
        :param section: Optional. A heading's text to return only that section.
            Omit to get the whole page.
        :param query: Optional. A keyword/phrase or regex; returns only the
            matching passages. Omit to get the whole page.
        :param include_match_toc: With query, include a compact TOC containing
            only matching headings/timestamps/line ranges.
        :param offset: Optional, for continuing a truncated result only. Set it
            to the "next_offset" value from a previous response to read the next
            chunk. Leave unset on a first fetch.
        """
        log_call(
            log, "fetch_page", url=url, mode=mode, section=section, query=query,
            max_matches=max_matches, context_lines=context_lines,
            include_match_toc=include_match_toc, offset=offset,
        )

        # One URL per call. Reading several pages is done by calling the tool
        # again rather than batching, which small models handled unreliably.
        # `_fetch_one` validates the URL (scheme/blank) and raises ToolError.
        resolved_offset = (
            offset
            if isinstance(offset, int) and not isinstance(offset, bool) and offset > 0
            else 0
        )
        payload = await _fetch_one(
            url,
            mode,
            section,
            query,
            resolved_offset,
            max_matches=max_matches,
            context_lines=context_lines,
            include_match_toc=include_match_toc,
        )
        return structured_result(log, "fetch_page", payload)
