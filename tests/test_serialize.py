"""Tests for tools/serialize.py — centralized JSON output and debug logging."""

import json
import logging
import math

import tools.serialize as serialize
from tools.serialize import to_json, log_call, log_result, debug_enabled, redact_secrets


def _set_debug(monkeypatch, value):
    monkeypatch.setattr(serialize.server_settings, "debug", value)


def test_to_json_compact_when_debug_off(monkeypatch):
    _set_debug(monkeypatch, False)
    out = to_json({"a": 1, "b": [1, 2]})
    # Compact: no spaces after separators.
    assert out == '{"a":1,"b":[1,2]}'


def test_to_json_indented_when_debug_on(monkeypatch):
    _set_debug(monkeypatch, True)
    out = to_json({"a": 1})
    assert "\n" in out
    assert json.loads(out) == {"a": 1}


def test_to_json_preserves_non_ascii(monkeypatch):
    _set_debug(monkeypatch, False)
    out = to_json({"city": "São Paulo", "emoji": "🚀"})
    assert "São Paulo" in out
    assert "🚀" in out


def test_to_json_default_str_for_unserializable(monkeypatch):
    _set_debug(monkeypatch, False)

    class Weird:
        def __str__(self):
            return "weird-value"

    out = to_json({"x": Weird()})
    assert "weird-value" in out


def test_to_json_replaces_nonfinite_floats(monkeypatch):
    _set_debug(monkeypatch, False)
    out = to_json({"values": [math.nan, math.inf, -math.inf, 1.5]})
    assert out == '{"values":[null,null,null,1.5]}'
    assert json.loads(out) == {"values": [None, None, None, 1.5]}


def test_redact_secrets_replaces_every_configured_value():
    out = redact_secrets("token=abc proxy=http://user:pass@host", "abc", "pass")
    assert "abc" not in out
    assert "pass" not in out
    assert out == "token=REDACTED proxy=http://user:REDACTED@host"


def test_debug_enabled_reflects_setting(monkeypatch):
    _set_debug(monkeypatch, True)
    assert debug_enabled() is True
    _set_debug(monkeypatch, False)
    assert debug_enabled() is False


def test_log_result_returns_input_unchanged(monkeypatch):
    _set_debug(monkeypatch, False)
    log = logging.getLogger("test")
    payload = '{"x":1}'
    assert log_result(log, "tool", payload) is payload


def test_log_call_and_result_emit_when_debug(monkeypatch, caplog):
    _set_debug(monkeypatch, True)
    log = logging.getLogger("test.serialize")
    log.setLevel(logging.DEBUG)
    with caplog.at_level(logging.DEBUG, logger="test.serialize"):
        log_call(log, "mytool", a=1, b="x")
        log_result(log, "mytool", "result-body")
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "mytool" in messages


def test_log_call_silent_when_debug_off(monkeypatch, caplog):
    _set_debug(monkeypatch, False)
    log = logging.getLogger("test.serialize.off")
    with caplog.at_level(logging.DEBUG, logger="test.serialize.off"):
        log_call(log, "mytool", a=1)
    assert caplog.records == []


def test_url_credential_secrets_extracts_encoded_and_token_userinfo():
    from tools.serialize import redact_secrets, url_credential_secrets

    secrets = url_credential_secrets("https://user:p%40ss@host.example:9998/tika")
    assert "p%40ss" in secrets
    assert "p@ss" in secrets
    assert redact_secrets("failed with p@ss and p%40ss", *secrets) == (
        "failed with REDACTED and REDACTED"
    )
    assert "tok123" in url_credential_secrets("https://tok123@host.example/v1")
    assert "onlypass" in url_credential_secrets("https://:onlypass@host.example/v1")
    assert url_credential_secrets("http://[::1/") == ()


def test_clamp_int_handles_bounds_defaults_and_booleans():
    from tools.serialize import clamp_int

    assert clamp_int(None, maximum=10) == 10
    assert clamp_int(None, maximum=10, default=4) == 4
    assert clamp_int(None, maximum=10, default=50) == 10
    assert clamp_int(True, maximum=10, default=4) == 4
    assert clamp_int(False, maximum=10, default=4) == 4
    assert clamp_int("bad", maximum=10, default=4) == 4
    assert clamp_int(-5, maximum=10, minimum=0) == 0
    assert clamp_int(0, maximum=10, minimum=1) == 1
    assert clamp_int(99, maximum=10) == 10
