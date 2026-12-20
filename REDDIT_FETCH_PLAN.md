# Restoring Reddit coverage in `fetch_page`

**Status:** Steps 1–3 implemented 2026-12-20; step 4 (independent provider) pending live evaluation · **Live investigation:** 2026-12-20 UTC

## Problem

The live MCP server returned the title and author of [r/LocalLLaMA post `1ypk7s2`](https://www.reddit.com/r/LocalLLaMA/comments/1ypk7s2/looked_into_claude_code_cli_after_the_strata_0235/), but not the post body or comments. The call succeeded because Reddit's oEmbed endpoint still served metadata. The response explained the limitation in `note`, but a client looking only at success or `format: "json"` could mistake it for a retrieved thread. A `query=` with zero matches could likewise be mistaken for a search of the entire discussion.

The primary failure was a gap in upstream coverage, not URL parsing. A second, quieter failure affected listings: `/new/` returned plausible results several days behind real time.

## Evidence from the live investigation

| Check | Observed result |
| --- | --- |
| Original URL and shorter `/r/LocalLLaMA/comments/1ypk7s2/` | Both resolved to the same oEmbed title and author. Neither returned the body or comments. |
| Recent posts [r/androiddev](https://www.reddit.com/r/androiddev/comments/1yoson4/) and [r/UXandUI](https://www.reddit.com/r/UXandUI/comments/1ypewa9/) | Also metadata only. |
| Older [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/comments/1x1wxdt/) and [r/LocalLLM](https://www.reddit.com/r/LocalLLM/comments/1wuyj56/) threads | Arctic Shift returned bodies and comments. |
| Arctic Shift [post lookup](https://arctic-shift.photon-reddit.com/api/posts/ids?ids=1ypk7s2) and [comment tree](https://arctic-shift.photon-reddit.com/api/comments/tree?link_id=t3_1ypk7s2&limit=500) | Both returned `{"data":[]}`. An archive miss is not evidence of deletion. |
| Newest global Arctic Shift records | [Posts](https://arctic-shift.photon-reddit.com/api/posts/search?sort=desc&limit=3&fields=id,created_utc) stopped at **2026-12-17 18:10:21 UTC**; [comments](https://arctic-shift.photon-reddit.com/api/comments/search?sort=desc&limit=3&fields=id,created_utc) at **18:11:07 UTC**. The [maintainer reported new blocking](https://github.com/ArthurHeitmann/arctic_shift/issues/99#issuecomment-7825556412). These are observations, not permanent cutoffs. |
| Other sources | RSS returned 429 or an empty `404` Atom feed, including on a known-good thread. Direct JSON and embed HTML were blocked. Brave found no exact-ID excerpts; PullPush had no copy. The live response did not establish whether OAuth was configured. |

Reddit [announced RSS retirement](https://www.reddit.com/r/modnews/comments/1wubgvt/continuing_our_infrastructure_updates_whats/) and [closed new public API requests](https://www.reddit.com/r/redditdev/comments/1wubcvf/moving_data_api_apps_to_the_developer_platform/), with remaining public access scheduled to end in March 2027. Keep existing authorized OAuth access first, but don't depend on obtaining new credentials.

## Recommended changes, in order

### 1. Make partial results explicit

In `tools/reddit.py` and `tools/fetch_page.py`, expose what was actually retrieved, independent of output format. Add optional top-level fields to `FETCH_PAGE_OUTPUT_SCHEMA` in `tools/output_schemas.py` in the same change:

- `reddit_source`: `oauth`, `archive`, `brave`, or `oembed`.
- `reddit_coverage`: `thread`, `listing`, `excerpts`, or `metadata_only`. A thread is a snapshot, not a guarantee that every comment was retrieved. Preserve existing comment-count, removal, and incompleteness indicators.

Include these fields on normal, `query=`, and `offset=` responses. Preserve existing `content`, provenance, and `note`. For partial results, say what was searchable; a zero-match response must not imply that unavailable text was searched. Keep metadata useful as a labeled success, and retain `ToolError` for genuine failures. Don't recommend retrying solely because one fallback returned 429 when others lack coverage.

### 2. Detect stale archive listings without slowing every fetch

- On an archive miss or a potentially stale listing, check the newest **global** record for the relevant type (posts or comments). A quiet subreddit, a narrow search, or an old post's `archived_at` cannot establish an outage.
- Cache the observation per archive endpoint and record type. Start with a 15-minute check interval and a 6-hour lag warning threshold. Bound the request time, coalesce concurrent checks, and never add network calls to the existing archive cache-hit path.
- When lag exceeds the threshold, include the observed UTC timestamp in `note` and warn that newer items may be missing. Preserve the warning on cached listings while the observation is current. If the check fails, treat freshness as unknown, not stale or healthy. Clear warnings when ingestion catches up.
- Keep serving older threads. Never infer deletion from a missing archive entry or assume that a resumed archive backfilled the gap.

### 3. Stop spending requests on retired RSS feeds

`_rss_response_means_retired()` deliberately excludes all 404s because individual missing posts can also return Atom errors. **Do not turn one 404 into a global shutdown.**

Disable rss path entirely as reddit no longer offers it as a path anymore. Remove the dead code from this. 

### 4. Validate an independent source before integrating it

No tested anonymous fallback recovered the target body. The first three changes improve accuracy and latency; **they do not restore missing content**.

1. Evaluate authorized providers against the original URL, recent posts in multiple subreddits, an older control, a link-only post, and a removed post. Verify submission ID, actual body, comment IDs and tree coverage, freshness, latency, rate limits, cost, and permitted use. Confirm the provider does not rely on the same stalled archive.
2. Only if a provider passes, add an opt-in adapter after an archive miss and before excerpt/metadata fallbacks. For confirmed stale listings, prefer the provider's current listing if supported; retain the archive snapshot if the provider fails. Keep OAuth first and avoid extra paid requests for successful historical reads.
3. Normalize results to the existing compact Reddit shape. Preserve citation links, query matching, pagination, removal handling, bounded downloads, request queueing, and credential redaction. Document which URLs or IDs leave the server. Do not send traffic to a new provider by default.

## Verification and rollout

- **Offline tests:** Extend `tests/test_fetch_page_helpers.py` and `tests/test_fetch_page_tool.py` with mocked source responses and clocks. Cover metadata-only and excerpt queries, a legitimate link-only post, missing comments, stale and recovered global data, a quiet subreddit, failed freshness probes, cache hits, RSS opt-out, and fallback ordering. Validate every new result shape through the existing schema-checking fixtures.
- **Configuration and docs:** Add settings to `config.py` and `config.example.yaml`, test defaults and overrides in `tests/test_config.py`, and update `README.md` and `AGENTS.md`. Remove any assumption that the archive is always near real time. Verify the advertised API with `python scripts/show_tool.py fetch_page --json` and run `pytest`.
- **Manual smoke test, separate from CI:** Repeat the table above through the deployed MCP server, plus a newly published post and a `query=` for a known body phrase. Record source, coverage, latest archive timestamp, and latency. Recheck the original ID separately even if new ingestion resumes.

**Acceptance criteria:** Clients can distinguish metadata from a thread without parsing prose; stale listings carry an explicit timestamp; disabled RSS makes no requests; historical retrieval still works. Report fresh-post recovery only after a live test returns verified body text and available comments, not merely a successful MCP response.
