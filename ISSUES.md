# Repository Audit Issues

Tracked findings from the codebase audit. Items are ordered by severity and priority.

## High Severity (Security & Major Correctness)

- [x] **1. DNS-rebinding SSRF check is non-functional in production (`"peername"` vs `"server_addr"`)**
  - **Location:** `tools/web_fetch.py` (`_peer_ip`, `_assert_peer_allowed`), `tests/test_web_fetch.py`
  - **Issue:** `_peer_ip` queries `stream.get_extra_info("peername")`. In `httpcore 1.0.9` (`AnyIOStream.get_extra_info`, `SyncStream.get_extra_info`, `TLSinTLSStream.get_extra_info`), `"peername"` is not a recognized key — only `"server_addr"`, `"client_addr"`, `"ssl_object"`, `"socket"`, and `"is_readable"` are supported. Every real connection returns `None`, causing `_assert_peer_allowed` to silently skip validation. Unit tests missed it because the fake stream asserted `name == "peername"`.
  - **Fix:** Query `getter("server_addr")` first (falling back to `"peername"` only if needed for custom transports) and update unit tests to match `httpcore` `AnyIOStream` semantics.

- [x] **2. SSRF bypass via RFC 3986 vs. WHATWG URL parser differential (backslashes in authority)**
  - **Location:** `tools/web_fetch.py` (`_assert_url_allowed`), `tools/page_acquire.py` (`_acquire_page`)
  - **Issue:** `_assert_url_allowed` relies on Python's RFC 3986 `urllib.parse.urlparse`. For URLs such as `http://169.254.169.254\@example.com/` or `http://tika:9998\@example.com/`, `urlparse` sees `hostname="example.com"` (public → allowed) and `username="169.254.169.254\\"`. When the raw URL is forwarded to FlareSolverr (Chromium) or Firecrawl (Node WHATWG `URL`), `\` is normalized to `/`, navigating straight to the internal host.
  - **Fix:** Reject backslashes, ASCII control characters, and whitespace in the raw URL / `parsed.netloc` (and reject userinfo `@` or validate authority strictly) in `_assert_url_allowed`.

- [x] **3. SSRF IP filter allows NAT64-embedded private IPv4, IPv4-compatible IPv6, and multicast**
  - **Location:** `tools/web_fetch.py` (`_ip_of`, `_addr_is_blocked`)
  - **Issue:** `_addr_is_blocked` only checks `if ip.is_global: return False`. In Python 3.13 `ipaddress`, `64:ff9b::169.254.169.254` / `64:ff9b::10.0.0.1` (NAT64 Well-Known Prefix `64:ff9b::/96`), `::127.0.0.1` (deprecated IPv4-compatible IPv6), `224.0.0.1`, and `ff02::1` (multicast) all have `is_global == True` while `is_reserved` or `is_multicast` is `True`.
  - **Fix:** Require `ip.is_global and not ip.is_multicast and not ip.is_reserved`, and unwrap `64:ff9b::/96` (and deprecated IPv4-compatible `::/96` non-zero/non-loopback) embedded IPv4 addresses in `_ip_of` so IPv4 allowlist/blocklist rules apply consistently.

- [ ] **4. Decompression-bomb DoS bypasses `max_download_bytes`**
  - **Location:** `tools/web_fetch.py` (`_httpx_fetch`, `_direct_resource_fetch`, `_flaresolverr_fetch`, `_firecrawl_fetch`, `_tika_parse`)
  - **Issue:** `httpx 0.29.0`'s `GZipDecoder`, `DeflateDecoder`, `BrotliDecoder`, `ZStandardDecoder`, and `MultiDecoder` decompress each chunk with no `max_length`. A single small compressed chunk (e.g., zstd or stacked gzip) expands to hundreds of MiB/GiB in RAM *before* `aiter_bytes()` yields once and before `total > max_bytes` executes.
  - **Fix:** Stream `resp.aiter_raw()` with bounded incremental decompression (`max_length=remaining`) and reject stacked `Content-Encoding` headers.

- [ ] **5. Email recipient allowlist bypass & multi-address MIME header injection**
  - **Location:** `tools/email.py` (`_ADDR_RE`, `_recipient_allowed`, `_build_message`)
  - **Issue:** `_ADDR_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")` allows `,`, `;`, `<`, `>`, `"`, `:`, and `\x00`. With `EMAIL_ALLOWED_RECIPIENTS="corp.com"`, `"localuser,a@corp.com"` passes `_ADDR_RE` and `_recipient_allowed` (domain `"corp.com"`), counts as 1 recipient against `max_recipients`, and is parsed by `EmailMessage` into two RFC 5322 addresses in `To:`/`Cc:`/`Reply-To:`.
  - **Fix:** Forbid RFC 5322 delimiters and ASCII control chars in `_ADDR_RE` and verify via `email.utils.getaddresses([addr])` that each value parses to exactly one bare `addr-spec` equal to `addr`.

- [ ] **6. Unanchored coordinate regex misparses ordinary street addresses as lat/lon**
  - **Location:** `tools/geocoding.py` (`_parse_coordinates`)
  - **Issue:** Line 425 runs an unanchored `re.search` for two numbers separated by space, comma, or slash before Nominatim geocoding. Examples: `"2/15 Collins St, Melbourne"` → `(2.0, 15.0)` (Republic of the Congo), `"Unit 5, 100 Broadway, New York"` → `(5.0, 100.0)` (Malaysia), `"75 001 Paris, France"` → `(75.0, 1.0)` (Arctic Ocean). Line 411 also recurses on `ll=`/`sll=` without a depth bound.
  - **Fix:** Use `re.fullmatch` for plain coordinate inputs (keeping URL-specific extractors separate) and eliminate unbounded recursion.

- [ ] **7. Overpass QL string unescaping strips `re.escape` backslashes (defeats regex DoS protection & fails on newlines)**
  - **Location:** `tools/geocoding.py` (`_build_filters`)
  - **Issue:** `re.escape(...)` emits single backslashes (`\.\*`), which the Overpass QL double-quoted string parser unescapes before passing the pattern to POSIX ERE — passing raw `.*` through. Newlines (`\n`/`\r`) also aren't stripped, causing Overpass HTTP 400 syntax errors.
  - **Fix:** Strip control characters, escape only POSIX ERE metacharacters, and double-escape backslashes (`\\`) for the Overpass QL string layer.

- [ ] **8. Race condition in `acquire_page` inflight waiter tracking can orphan tasks and leak concurrency slots**
  - **Location:** `tools/page_acquire.py` (`acquire_page`)
  - **Issue:** `_acquire_waiters` is keyed by `url` rather than by task, while `completed()` pops `_acquire_inflight[url]` before old waiters resume and run `finally:`. A new caller creating `task2` shares `_acquire_waiters[url]` with exiting waiters of `task1`; if the new caller cancels first, it sees `waiters > 1` and fails to cancel/evict `task2`, leaving an orphaned render holding a FlareSolverr/Firecrawl slot. Line 549 also checks `if task is None:` without `or task.done()`.
  - **Fix:** Track waiter counts per task in an `_Inflight(task, waiters)` object stored in `_acquire_inflight[url]` and check `entry is None or entry.task.done()`.

- [ ] **9. Single 404/400 HTML Reddit URL poisons the global 6-hour RSS retirement latch**
  - **Location:** `tools/reddit.py` (`_rss_response_means_retired`, `_fetch_reddit_rss`, `_acquire_reddit_unqueued`)
  - **Issue:** An invalid Reddit path returning HTTP 404 or 400 HTML produces `text=""` from `_acquire_page` / `UnexpectedResourceHTMLError`. `_rss_response_means_retired` only exempts `429` and `>= 500`, sees `"<feed" not in ""`, and trips `_mark_reddit_rss_retired()`, disabling Reddit RSS process-wide for 6 hours for all subsequent valid URLs.
  - **Fix:** Do not latch global retirement on per-URL `400`/`404` responses (require HTTP `410` or repeated failures across distinct valid URLs).

- [ ] **10. YouTube transcript fetches have no HTTP timeout (can permanently hang worker threads) and leak `requests.Session`s**
  - **Location:** `tools/youtube_transcript.py` (`_build_client`, `fetch_transcript`)
  - **Issue:** `YouTubeTranscriptApi()` creates a fresh `requests.Session` per call and makes `.get()`/`.post()` calls with no `timeout`. A stalled TCP connection hangs an AnyIO worker thread indefinitely, and sessions are never closed.
  - **Fix:** Pass a `requests.Session` wrapper that enforces a default timeout via `http_client=` and close it in a `finally:` block.

- [ ] **11. Reddit OAuth & Arctic Shift: 3xx redirects break, token refresh has no lock / never invalidates on 401 / can cache `"None"`**
  - **Location:** `tools/reddit.py` (`_reddit_token`, `_fetch_reddit_oauth`, `_reddit_archive_get_once`)
  - **Issue:** `_fetch_reddit_oauth` and `_reddit_archive_get_once` use `httpx.AsyncClient` with `follow_redirects=False` and only check `status >= 400`, so `301`/`302` shortlinks (`/comments/<id>`, `/u/<name>`) crash in `json.loads`. `_reddit_token()` lacks an async lock, never clears `_reddit_access_token` on HTTP `401`, and `str(data["access_token"]).strip()` coerces JSON `null` to `"None"` and caches it.
  - **Fix:** Handle redirects safely, add an async lock around token refresh, clear cached token on 401, and require `isinstance(data.get("access_token"), str)`.

- [ ] **12. `_fetch_reddit_oembed` escalates `/oembed` to FlareSolverr on 5s probe timeout or HTML 403/429**
  - **Location:** `tools/reddit.py` (`_fetch_reddit_oembed`), `tools/page_acquire.py` (`_known_direct_url`)
  - **Issue:** `/oembed` is not in `_known_direct_url`, so `_acquire_page` gives it `direct_probe_timeout_seconds` (5s) and escalates timeouts/HTML errors to FlareSolverr — wasting 20–60s, poisoning `reddit.com`'s circuit breaker, and failing `json.loads` on Chromium's `<html><pre>` wrapper.
  - **Fix:** Fetch `/oembed` directly without HTML/browser escalation.

- [ ] **13. Incomplete secret redaction across Wolfram Alpha, YouTube proxy, Tika, and classifier logs**
  - **Location:** `tools/wolfram_alpha.py` (`query_wolfram_alpha`), `tools/youtube_transcript.py` (`fetch_transcript`), `tools/fetch_page.py` (`_fetch_one`), `tools/web_fetch.py` (`_redact_backend_secrets`), `tools/page_quality.py` (`classify_ambiguous_page`)
  - **Issue:**
    - `wolfram_alpha.py:272` passes unstripped `cfg.app_id` instead of stripped `app_id` to `redact_secrets` on `httpx.HTTPError`, leaking the AppID when configured with surrounding whitespace.
    - `youtube_transcript.py:268-272` passes full `cfg.http_proxy_url` rather than extracting its `userinfo`/decoded password.
    - `fetch_page.py:967-969` bypasses `_redact_backend_secrets` for Tika errors, and `_redact_backend_secrets` only extracts `unquote(password)`/`userinfo` for `reddit_archive_api_url` (missing percent-encoded passwords and token-as-username in other backend URLs, and unguarded against `ValueError`).
    - `page_quality.py:267` logs raw `exc` without `_redact_backend_secrets`.
  - **Fix:** Normalize secret extraction in `_redact_backend_secrets` across all backend URLs (with `try/except ValueError`), use it in Tika/classifier error paths, pass stripped `app_id` in Wolfram, and extract proxy `userinfo`/password in YouTube.

- [ ] **14. `audit_deps.py` GitHub REST fallback overwrites `rep["name"]`, corrupting OSV CVE lookups**
  - **Location:** `scripts/audit_deps.py` (`repo_health`, `main`)
  - **Issue:** When `gh` is unavailable or fails, `repo_health` returns the raw GitHub repo JSON and `rep.update(health)` overwrites `rep["name"]` (PyPI name) with GitHub's repo name (e.g., `certifi` → `python-certifi`, `fastmcp-slim` → `fastmcp`) *before* `osv_report`, silently missing CVEs, breaking `stars` (`stargazers_count` vs `stars`), and polluting `--json`.
  - **Fix:** Project the REST response in `repo_health` to `{archived, pushed_at, stars, issues, full_name}` matching the `gh --jq` output.

---

## Medium Severity (Logic, Reliability & Data Integrity)

- [ ] **15. Pooled direct-fetch `httpx.AsyncClient` persists cookies across requests and MCP clients**
  - **Location:** `tools/web_fetch.py` (`_fetch_client`)
  - **Issue:** Default `CookieJar` accumulates `Set-Cookie` headers indefinitely (memory leak) and leaks session cookies across different authenticated MCP clients.
  - **Fix:** Disable cookie persistence on the pooled direct-fetch client.

- [ ] **16. Protocol-relative URLs bypass `_assert_fetched_url_allowed`, while checking `ogUrl` causes false `SSRFError`s**
  - **Location:** `tools/web_fetch.py` (`_assert_fetched_url_allowed`, `_firecrawl_fetch`)
  - **Issue:** `if not parsed.scheme: return` skips `//169.254.169.254/...` (`netloc` non-empty). Conversely, `_firecrawl_fetch` SSRF-checks page-authored `<meta property="og:url">`, causing false `SSRFError`s on public sites with dev/staging `og:url` tags.
  - **Fix:** Validate protocol-relative URLs with non-empty `netloc` and stop treating `ogUrl` metadata as a fetched navigation URL.

- [ ] **17. Final redirected URL is discarded across transports**
  - **Location:** `tools/web_fetch.py` (`_httpx_fetch`, `_direct_resource_fetch`, `_render_with_flaresolverr`, `_render_with_firecrawl`), `tools/page_acquire.py` (`_acquire_page`, `_direct_result`)
  - **Issue:** If an extensionless URL redirects to a `.pdf` returning an HTML challenge, `_direct_resource_fetch` uses `current` (`.pdf`) and returns `is_html=False`, but `_acquire_page` passes pre-redirect `url` to `_direct_result`, bypassing `html_at_document_url`, Firecrawl, and quality checks — caching and returning the raw HTML challenge. Discarding final URLs also breaks relative link/image resolution in `web_extract.py`.
  - **Fix:** Return and propagate the final resolved URL from direct and browser transports.

- [ ] **18. Authoritative 404/410/451 HTML at document URLs hits Firecrawl; `_firecrawl_document` feeds Markdown into HTML DOM assessor without `probe_status`**
  - **Location:** `tools/page_acquire.py` (`_acquire_page`, `_firecrawl_document`)
  - **Issue:** Because `_direct_resource_fetch` returns `is_html=False` for document URLs serving HTML, 404/410/451 HTML error pages skip `_AUTHORITATIVE_HTML_ERROR_STATUSES` and spend paid Firecrawl credits. `_firecrawl_document` then passes Markdown to HTML-parsing `assess_page` without `probe_status`, breaking soft-404 detection and misclassifying short documents as `UNCERTAIN`/`BLOCKED`.
  - **Fix:** Check `_AUTHORITATIVE_HTML_ERROR_STATUSES` before escalating `html_at_document_url` to Firecrawl, and assess recovered Markdown appropriately (with `probe_status`).

- [ ] **19. Legitimate long articles with embedded CAPTCHA/verification widgets are falsely rejected as `BLOCKED`**
  - **Location:** `tools/page_quality.py` (`deterministic_assessment`)
  - **Issue:** `if challenge_language and (interactive > 0 or (word_count < 120 and paragraphs < 2)):` ORs `interactive > 0` outside the low-content check, rejecting substantive articles that mention `"captcha"`/`"access denied"`/`"security check"` and contain any newsletter/comment Turnstile/reCAPTCHA form.
  - **Fix:** Gate the `interactive > 0` branch on low document content/structure so substantive `<article>`/`<main>` pages are not falsely blocked.

- [ ] **20. Unbounded recursive JSON-LD traversal crashes with `RecursionError`**
  - **Location:** `tools/web_extract.py` (`_toc_from_jsonld`, `_description_from_jsonld`, `_metadata_image_descriptions`)
  - **Issue:** Deeply nested untrusted JSON-LD (~1,500 nested arrays, ~3 KB) parses fine in `json.loads` but crashes recursive `walk(obj)` with `RecursionError` on every HTML extraction path.
  - **Fix:** Replace recursive `walk` with an iterative stack with a depth/node bound.

- [ ] **21. `_heading_text` leaks HTML comments and `<script>`/`<style>`/`<svg>` text**
  - **Location:** `tools/web_extract.py` (`_heading_text`)
  - **Issue:** `heading.find_all(string=True)` yields `bs4.Comment` nodes (common in React/Vue SSR) and `<script>`/`<style>`/`<svg>` text, polluting headings/TOC/anchors and breaking `section=` lookup.
  - **Fix:** Skip non-plain `NavigableString` subclasses (`Comment`, `ProcessingInstruction`, `Declaration`, `Doctype`, `Stylesheet`, `Script`) and text inside `script`/`style`/`noscript`/`template`/`svg`.

- [ ] **22. DOM extraction ordering & scoping bugs in `web_extract.py`**
  - **Location:** `tools/web_extract.py` (`_markdown_from_soup`, `_prominent_image_records`, `_find_section`)
  - **Issue:**
    - `<aside>` and site `<footer>` are decomposed *before* footnote `id_map` is built, breaking citations to footnotes inside `<aside>`/`<footer>`.
    - `_replace_prominent_images` runs before `<noscript>`/`<template>` are decomposed, duplicating lazy-loaded fallback images and consuming `max_images`.
    - `_find_section` walks past `<article>`/`<main>` into sidebars/footers on the last section, and its fallback for `<div>`-based sections duplicates nested text at every DOM depth with an `O(N²)` membership check.
  - **Fix:** Build footnote `id_map` before decomposing `<aside>`/`<footer>`; exclude `noscript`/`template`/`script`/`style`/`svg` before image replacement; scope `_find_section` to main content and deduplicate leaf blocks cleanly.

- [ ] **23. Hedging stall, unsafe `_cancel`, and swallowed `SSRFError` in `page_acquire.py`**
  - **Location:** `tools/page_acquire.py` (`_firecrawl`, `_firecrawl_document`, `_cancel`, `_hedged_browser_fetch`)
  - **Issue:** If `browser_task` fails quickly during hedged fetch, `_hedged_browser_fetch` sleeps for the full remaining `firecrawl_hedge_delay_seconds`. `_cancel(task)` can raise out of the first cancel before cancelling the second task and omits retrieving exceptions on already-done losing tasks. `_firecrawl`/`_firecrawl_document` swallow `SSRFError`/`DownloadTooLargeError` instead of re-raising like `_browser`.
  - **Fix:** Cancel the hedge sleep immediately when `browser_task` fails, make `_cancel` exception-safe and always retrieve completed task exceptions, and re-raise `SSRFError`/`DownloadTooLargeError` in Firecrawl helpers.

- [ ] **24. Multi-byte UTF-8 split at byte 4096 breaks JSON sniffing; Chromium error detector false-positives**
  - **Location:** `tools/web_fetch.py` (`_sniff_textlike_ctype`, `_chromium_network_error_code`)
  - **Issue:** `body[:4096].decode("utf-8")` fails when a multi-byte UTF-8 char straddles byte 4096, rejecting valid JSON with generic `Content-Type`. `_chromium_network_error_code` rejects legitimate articles discussing `"This site can't be reached"` + `ERR_*` and runs `html.lower()` on the full HTML on the event loop.
  - **Fix:** Use `codecs.getincrementaldecoder("utf-8")().decode(sample, final=False)` for sniffing; require small/error-page markers (`chrome-error://` / `id="main-frame-error"`) in `_chromium_network_error_code`.

- [ ] **25. Stock Data (`stock_data.py`) calculation, parsing, and cancellation bugs**
  - **Location:** `tools/stock_data.py` (`_metric_matches`, `_yfinance_profile`, `_yfinance_insider_transactions`, `_yfinance_earnings`, `_yfinance_ownership`, `_fmp_earnings`, `_finnhub_search`, `get_company_data`)
  - **Issue:**
    - `_metric_matches` has `label_key in target` without empty-key guard (empty labels match everything; `"EBIT"` matches `"ebitda"`; `"Cash"` matches `"freecashflow"`).
    - `_yfinance_profile` multiplies `dividend_yield < 1` by 100, inflating sub-1% yields by 100× on current `yfinance`.
    - `pd.NaT.strftime()` raises `ValueError` (crashing `insiders` or aborting loops), and `NaN` is truthy in `or` fallbacks (`Text` / `Transaction`).
    - `asyncio.gather(..., return_exceptions=True)` swallows `asyncio.CancelledError` (`BaseException`, not `Exception`).
    - `_fmp_earnings` computes `surprise / estimate * 100` instead of `abs(estimate)`, flipping the sign when `epsEstimated < 0`.
    - `_finnhub_search` slices `[:10]` before `_resolve_symbol` looks for an exact ticker match.
  - **Fix:** Guard empty `label_key` and remove inverted substring match; stop scaling percent-valued `dividendYield`; add a `pd.isna`-safe date/text helper; re-raise non-`Exception` `BaseException`s; use `abs(estimate)`; promote exact Finnhub matches before slicing.

- [ ] **26. Geocoding category substring hijacking & secondary `_nearby_towns` failure discarding POI results**
  - **Location:** `tools/geocoding.py` (`_build_filters`, `find_nearby_places`)
  - **Issue:** `if key in text:` matches `"bar"` in `"Barbecue"`/`"Barnes & Noble"`, `"pub"` in `"Publix"`, `"park"` in `"Warby Parker"`, `"vet"` in `"Velvet Taco"`, `"atm"` in `"Oatmeal"`, `"mall"` in `"Small plates"`. Separately, an Overpass failure in the secondary `_nearby_towns` call propagates `ToolError` and discards already-succeeded POI results.
  - **Fix:** Match category keys on word boundaries; catch `ToolError` around `_nearby_towns` and degrade to `nearby_towns: []`.

- [ ] **27. Brave retry logic applies `X-RateLimit-Reset` on non-429 errors with remaining quota**
  - **Location:** `tools/web_search.py` (`_retry_after_seconds`, `_post_brave_with_retry`)
  - **Issue:** On 502/503/504 responses carrying `X-RateLimit-Remaining > 0`, `exhausted_resets` is empty so `_retry_after_seconds` falls back to `min(resets)`, delaying or aborting retries unnecessarily.
  - **Fix:** Only use `X-RateLimit-Reset` on HTTP 429 or when `exhausted_resets` is non-empty.

- [ ] **28. YouTube / Reddit / `fetch_page` edge bugs**
  - **Location:** `tools/youtube_transcript.py`, `tools/reddit.py`, `tools/fetch_page.py`
  - **Issue:**
    - `youtube_transcript.py:58,87,108`: Case-sensitive scheme check misses `HTTPS://...`; `/shorts|embed|live|v/` regex lacks a `(?:/|$)` boundary, truncating non-ID paths.
    - `youtube_transcript.py:226-233`: `max_characters` truncates before `fetch_page`'s `query=` filter and hides `truncated`/`next_offset`.
    - `reddit.py:200-202`: `_is_reddit_search_url` false-positives on posts with slug `/search`, `r/search`, `u/search`.
    - `reddit.py:140-158`: `_RedditRequestQueue.acquire` checks archive cache only before locking (TOCTOU sleeps on concurrent cache hits).
    - `reddit.py:381-451`: OAuth listings are uncompacted (breaking `query=`) and uncached (re-fetching on every `offset=` page).
    - `fetch_page.py:818-822,987-989,1190,1218`: Truncation hints suggest `section=` on documents (which ignore `section=`) or `query=`/`section=` when already set.

- [ ] **29. Wolfram parser bugs (CRLF, overwritten assumptions, empty sections)**
  - **Location:** `tools/wolfram_alpha.py` (`_structure_result`, `_parse_assumptions`)
  - **Issue:** `re.split(r"\n[ \t]*\n", ...)` breaks on `\r\n\r\n`; a later empty `Assumption:` block overwrites earlier parsed `assumptions` with `None`; image-only sections leave `last_key` pointing at the prior section so unlabeled blocks are misattributed.
  - **Fix:** Normalize `\r\n` → `\n`, preserve/merge `assumptions`, and reset `last_key = None` on empty/skipped labeled sections.

- [ ] **30. `send_email` uncaught `OSError` leaks `EMAIL_ATTACHMENT_ROOT` & empty `To:` header on all-filtered `recipients`**
  - **Location:** `tools/email.py` (`_jail_attachment_path`, `_prepare_attachments`, `_build_message`)
  - **Issue:** `_jail_attachment_path` runs outside `try/except OSError` (`ENAMETOOLONG`/`ELOOP`/`EACCES` escape and leak `EMAIL_ATTACHMENT_ROOT`), and `.expanduser()` on caller input can raise `RuntimeError` if `HOME` is unset. When all `recipients` are invalid/disallowed but `cc`/`bcc` survive, `msg["To"] = ""` emits a blank `To:` header.
  - **Fix:** Catch `(OSError, ValueError, RuntimeError)` inside `_jail_attachment_path`, drop `.expanduser()` on untrusted paths, and omit blank `To:` (or require at least one valid/allowed `to` recipient).

- [ ] **31. `audit_deps.py` multi-line `# via` misclassification, OSV outage exit 0, and `REPO-IDLE` ignored by `--fail-on stale`**
  - **Location:** `scripts/audit_deps.py` (`parse_lock`, `main`)
  - **Issue:** Single-line `# via` regex misclassifies 8/18 direct packages in `requirements-dev.txt`; OSV errors are overwritten by `repo_health` errors, mislabelled as repo lookup failures, and exit `0` under `--fail-on vulnerable`; `REPO-IDLE` (rank 5) is ignored by `--fail-on stale` (threshold 4).
  - **Fix:** Support multi-line `# via` blocks and `-r` includes in `.in` files; track `osv_error` separately and fail closed under `--fail-on vulnerable`; include `REPO-IDLE` under `--fail-on stale`.

- [ ] **32. CI Trivy image scan races `docker-publish.yml` on push to `main`**
  - **Location:** `.github/workflows/codeql.yml` (`image-scan`)
  - **Issue:** Runs on `push: branches: [main]` in parallel with `docker-publish.yml`, pulling `:latest` before the new image is published and scanning the previous image.
  - **Fix:** Trigger `image-scan` on `workflow_run` after `Build and Publish Docker image` completes (plus the weekly schedule), or run Trivy as a job inside `docker-publish.yml` after push.

---

## Low Severity & Edge Cases

- [ ] **33. Case-sensitive `Bearer ` auth scheme check** (`auth.py:79-86`) — violates RFC 9110 / RFC 6750 case-insensitive scheme matching.
- [ ] **34. Unvalidated config string enums & import-time logging** (`config.py:155-159, 292-319`, `server.py:49, 228`, `tools/web_search.py:555-599`) — invalid `log_level` crashes `uvicorn.run` with `KeyError`; invalid Brave default strings crash `build_server()` with `ToolError` instead of `ConfigError`; `config.py` logs before `logging.basicConfig`.
- [ ] **35. LLM classifier `NaN` confidence bypass & prompt delimiter breakout** (`tools/page_quality.py:225, 248-261`) — check `math.isfinite(confidence)` and neutralize `</untrusted_page_text>`.
- [ ] **36. Case-sensitive `javascript:`/`data:` checks & non-http schemes in `web_extract.py`** (`tools/web_extract.py:446, 708, 829`).
- [ ] **37. `_page_title` whitespace/comment bugs & `_heading_anchor_records` duplicate `-2` anchor collisions** (`tools/web_extract.py:155-158, 288-294`).
- [ ] **38. Circuit breaker tracks/warns when Firecrawl is unconfigured & unbounded `_open_circuits`/per-host URLs** (`tools/page_acquire.py:88-129`).
- [ ] **39. No total wall-clock deadline across redirects in `_httpx_fetch`/`_direct_resource_fetch`; `_firecrawl_fetch` masks non-2xx HTML gateway errors as `"invalid JSON"`** (`tools/web_fetch.py:756-776, 990-999`).
- [ ] **40. Incomplete Reddit exclusion in `_firecrawl`** (`tools/page_acquire.py:218`) — misses `old.reddit.com`, `np.reddit.com`, `m.reddit.com`.
- [ ] **41. Misc `fetch_page` / `reddit` edge cases** — YouTube bypasses `mode` validation (`fetch_page.py:791-827`); `offset=True` accepted as `int` (`fetch_page.py:1286`); stale `provenance?` doc (`fetch_page.py:130`); unescaped `{#...}` in Reddit bodies (`reddit.py:1131-1135`); blank-username Basic auth (`reddit.py:678`); un-`unquote`d listing segments (`reddit.py:856-862`); unguarded `float(created_utc)` (`reddit.py:1024`).
- [ ] **42. Misc `stock_data` / `geocoding` / `email` / `show_tool` / `Dockerfile` edge cases** — non-string `sections` JSON items (`stock_data.py:1875-1882`); missing `dict`/`list` guards in `_yfinance_news`/`_finnhub_earnings`/`_finnhub_news`; `_nearby_towns` substring exclusion (`geocoding.py:911`); `0.0` coords treated as falsy (`geocoding.py:652-653`); coordinate vs OSM URL precedence (`geocoding.py:1035-1036`); unclamped `math.asin` in `_haversine_m` (`geocoding.py:301`); dead `status="failed"` branch (`email.py:583-585`); `show_tool.py --json` with no tool name (`scripts/show_tool.py:48-60`); `Dockerfile:37` `COPY --chown=appuser:appuser . .` makes code writable by runtime user.

---

## Performance, Resource Leaks & Refactoring

- [ ] **43. Blocking CPU work on the async event loop** — standalone SVG `BeautifulSoup(..., "xml")` (`fetch_page.py:1005-1007`), `_decode_body` `UnicodeDammit` (`page_acquire.py:388`), `_cache_page` `.encode("utf-8")` size check (`web_fetch.py:67`).
- [ ] **44. Redundant parsing & network calls** — double HTML parse + discarded Markdown in `mode="structured"`/`section=` (`fetch_page.py:1065-1137`); double HTTP GET when FlareSolverr is disabled (`page_acquire.py:411, 474-481`); double `client.list()` on fallback-language YouTube videos (`youtube_transcript.py:184-199`); double BeautifulSoup parse in `page_quality.py:116,197`; double JSON-LD parse & whole-page `_inline_link_urls` in `web_extract.py`; uncached `yfinance` calls & unnecessary ticker searches in `stock_data.py`.
- [ ] **45. Unpooled/unclosed HTTP clients, shutdown ordering & unbounded caches** — unpooled `httpx.AsyncClient` in `reddit.py`, `web_fetch.py` (FlareSolverr/Firecrawl), `page_quality.py`; untracked per-thread `requests.Session` and unbounded `_cache` in `stock_data.py`; `_reddit_archive_cache` ignores `cache_max_item_bytes`; duplicated `id(loop)`-keyed client pools in `geocoding.py` and `wolfram_alpha.py`; `_LifespanCleanup` runs `close_clients` before forwarding `lifespan.shutdown` (`server.py:145-157`).
- [ ] **46. Algorithmic, duplication & dead-code cleanup** — `O(W * M)` loop in `_extract_matches` (`fetch_page.py:424-433`); 474-line `_fetch_one` duplication and mixed `asyncio.to_thread`/`anyio.to_thread`; ~180 lines of duplicated Nominatim helpers in `geocoding.py`; duplicated redirect loops in `web_fetch.py`; dead `_declared_textlike` (`web_fetch.py:252-260`) and `_normalize_reddit_url` (`reddit.py:205-215`); hardcoded `max_items = 40` in `web_extract.py:187,900`; unclosed file handles and unhandled PyPI exceptions in `scripts/audit_deps.py`.
