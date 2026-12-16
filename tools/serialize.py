"""
Shared JSON serialization and debug helpers for the tool modules.

Every tool returns its payload through :func:`structured_result`, which uses
:func:`to_json` for the text content and mirrors the normalized object into MCP
``structuredContent``. This keeps the output format consistent across the whole
server and makes it directly usable by scripting clients:

- **Default (MCP_DEBUG off):** compact JSON with no insignificant whitespace,
  to keep results as small as possible in the model's context window.
- **Debug (MCP_DEBUG on):** indented, human-readable JSON, plus verbose
  DEBUG-level logging of each tool call (see :func:`log_call`) to stdout.

`ensure_ascii` is always False so non-ASCII text is preserved literally rather
than escaped, and `default=str` lets non-JSON-native values (datetimes,
Decimals, etc.) serialize instead of raising.
"""

import json
import logging
import math
from typing import Any

from fastmcp.tools import ToolResult

from config import server_settings


def debug_enabled() -> bool:
    """True when the server is running in debug mode (MCP_DEBUG)."""
    return server_settings.debug


def clamp_int(
    value: Any,
    *,
    maximum: int,
    minimum: int = 1,
    default: int | None = None,
) -> int:
    """Clamp a model-supplied integer to ``[minimum, maximum]``.

    ``None``, booleans, and non-integers fall back to ``default`` (or
    ``maximum`` when omitted), itself capped at ``maximum``.
    """
    fallback = maximum if default is None else min(default, maximum)
    if value is None or isinstance(value, bool):
        return max(minimum, fallback)
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return max(minimum, fallback)
    return max(minimum, min(parsed, maximum))


def _replace_nonfinite(value: Any) -> Any:
    """Replace NaN/Infinity recursively so every emitted payload is valid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _replace_nonfinite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_nonfinite(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_replace_nonfinite(item) for item in value)
    return value


def redact_secrets(text: Any, *secrets: str) -> str:
    """Redact configured credential values before an exception reaches a tool.

    Handles both the raw secret and its URL-encoded form (httpx may include
    the AppID percent-encoded in exception strings that embed the request URL).
    """
    import urllib.parse

    rendered = str(text)
    for secret in secrets:
        if not secret:
            continue
        rendered = rendered.replace(secret, "REDACTED")
        encoded = urllib.parse.quote(secret, safe="")
        if encoded != secret:
            rendered = rendered.replace(encoded, "REDACTED")
    return rendered


def url_credential_secrets(raw_url: str | None) -> tuple[str, ...]:
    """Extract userinfo/password credential fragments from a URL for redaction.

    Handles percent-encoded passwords, blank-username passwords (``:pass@``),
    and token-as-username URLs (``token@``), while ignoring malformed URLs so
    error reporting never crashes.
    """
    import urllib.parse

    if not raw_url:
        return ()
    try:
        netloc = urllib.parse.urlparse(raw_url).netloc
    except ValueError:
        return ()
    userinfo, sep, _host = netloc.rpartition("@")
    if not sep or not userinfo:
        return ()
    user, colon, password = userinfo.partition(":")
    candidates: list[str] = [userinfo, urllib.parse.unquote(userinfo)]
    if colon and password:
        candidates.extend([password, urllib.parse.unquote(password)])
    elif user:
        candidates.extend([user, urllib.parse.unquote(user)])
    return tuple(c for c in candidates if c)


def to_json(payload: Any, *, default=str) -> str:
    """Serialize a tool result to a JSON string.

    Compact by default; indented (``indent=2``) when debug mode is enabled. Use
    this for every structured tool result instead of calling ``json.dumps``
    directly so the compact/pretty switch stays centralized.
    """
    payload = _replace_nonfinite(payload)
    if server_settings.debug:
        return json.dumps(
            payload, ensure_ascii=False, indent=2, default=default, allow_nan=False
        )
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        default=default,
        allow_nan=False,
    )


def structured_result(
    logger: logging.Logger,
    tool: str,
    payload: Any,
) -> ToolResult:
    """Return identical JSON text and native MCP structured content.

    The text block preserves the compact/debug formatting expected by ordinary
    MCP clients. ``structured_content`` lets programmatic clients—and Pi
    codemode in particular—filter and compose results without reparsing a JSON
    string. Round-tripping through JSON also guarantees both representations
    have exactly the same non-finite/default-string normalization.
    """
    serialized = log_result(logger, tool, to_json(payload))
    return ToolResult(
        content=serialized,
        structured_content=json.loads(serialized),
    )


def log_call(logger: logging.Logger, tool: str, **params: Any) -> None:
    """In debug mode, log a tool invocation and its arguments. No-op otherwise.

    Keeps the ``if server_settings.debug`` check and argument formatting in one
    place so tool functions can announce themselves with a single line.
    """
    if not server_settings.debug:
        return
    if params:
        rendered = ", ".join(f"{k}={v!r}" for k, v in params.items())
        logger.debug("tool call %s(%s)", tool, rendered)
    else:
        logger.debug("tool call %s()", tool)


def log_result(logger: logging.Logger, tool: str, result: str) -> str:
    """In debug mode, log a one-line summary of a tool's return value.

    Logs the serialized size and a short preview so stdout shows what each call
    produced (useful for spotting oversized responses) without dumping a huge
    payload. Returns ``result`` unchanged so it can wrap a ``return`` statement.
    No-op when debug is off.
    """
    if server_settings.debug:
        preview = result if len(result) <= 200 else result[:200] + "…"
        logger.debug("tool result %s: %d chars; %s", tool, len(result), preview)
    return result
