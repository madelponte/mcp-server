"""Tests for tools/stock_data.py — helpers, provider resolution, dispatch."""

import json

import pytest
from fastmcp.exceptions import ToolError

import tools.stock_data as stock
from tools.cache import TTLCache
from tools.stock_data import (
    _safe_float,
    _safe_int,
    _ts_to_iso,
    _format_large_number,
    _clamp_amount,
    _resolve_provider,
    _is_special_symbol,
    _is_plain_ticker,
    _retrieval_error,
    _resolve_symbol,
    _fetch_section,
    _gather_sections,
    _scrub_secrets,
    _provider_error,
    _coerce_string_list,
    _filter_financials,
)
from conftest import run


@pytest.fixture(autouse=True)
def _clear_stock_cache(monkeypatch):
    """Isolate stock tests from cross-test TTLCache hits."""
    monkeypatch.setattr(stock, "_cache", TTLCache(60, 512))


# --------------------------- safe coercion ---------------------------

def test_safe_float():
    assert _safe_float("3.14") == 3.14
    assert _safe_float(2) == 2.0
    assert _safe_float(None) is None
    assert _safe_float("") is None
    assert _safe_float("abc") is None


def test_safe_int():
    assert _safe_int("5") == 5
    assert _safe_int(5.0) == 5
    assert _safe_int(None) is None
    assert _safe_int("") is None
    assert _safe_int("xyz") is None


def test_ts_to_iso():
    assert _ts_to_iso(0) is None  # falsy
    assert _ts_to_iso(None) is None
    out = _ts_to_iso(1_600_000_000)
    assert out is not None and out.startswith("2020-")


def test_ts_to_iso_invalid():
    assert _ts_to_iso("not-a-ts") is None


# --------------------------- _format_large_number ---------------------------

def test_format_large_number_scales():
    assert _format_large_number(3.2e12) == "3.20T"
    assert _format_large_number(5e9) == "5.00B"
    assert _format_large_number(2.5e6) == "2.50M"
    assert _format_large_number(1500) == "1.50K"
    assert _format_large_number(42) == "42.00"


def test_format_large_number_negative():
    assert _format_large_number(-2e9) == "-2.00B"


def test_format_large_number_none():
    assert _format_large_number(None) is None
    assert _format_large_number("bad") is None


# --------------------------- _clamp_amount ---------------------------

def test_clamp_amount_none_uses_max():
    assert _clamp_amount(None, 4) == 4


def test_clamp_amount_within_range():
    assert _clamp_amount(2, 4) == 2


def test_clamp_amount_above_max():
    assert _clamp_amount(100, 4) == 4


def test_clamp_amount_below_one():
    assert _clamp_amount(0, 4) == 1
    assert _clamp_amount(-5, 4) == 1


def test_clamp_amount_invalid_uses_max():
    assert _clamp_amount("x", 4) == 4


# --------------------------- _resolve_provider ---------------------------

def test_resolve_provider_passthrough():
    assert _resolve_provider("finnhub") == "finnhub"
    assert _resolve_provider("yfinance") == "yfinance"


def test_resolve_provider_auto_default_prefers_finnhub_when_keyed(monkeypatch):
    monkeypatch.setattr(stock.cfg, "finnhub_api_key", "key")
    assert _resolve_provider("auto") == "finnhub"


def test_resolve_provider_auto_default_no_key_uses_yfinance(monkeypatch):
    monkeypatch.setattr(stock.cfg, "finnhub_api_key", "")
    assert _resolve_provider("auto") == "yfinance"


def test_resolve_provider_auto_financials_prefers_fmp_when_keyed(monkeypatch):
    monkeypatch.setattr(stock.cfg, "fmp_api_key", "key")
    assert _resolve_provider("auto", for_financials=True) == "fmp"


def test_resolve_provider_auto_financials_no_key_uses_yfinance(monkeypatch):
    monkeypatch.setattr(stock.cfg, "fmp_api_key", "")
    assert _resolve_provider("auto", for_financials=True) == "yfinance"


# --------------------------- symbol shape predicates ---------------------------

@pytest.mark.parametrize("s", ["BTC-USD", "^GSPC", "EURUSD=X", "RY.TO"])
def test_is_special_symbol_true(s):
    assert _is_special_symbol(s) is True


@pytest.mark.parametrize("s", ["AAPL", "Apple Inc", "", "MSFT"])
def test_is_special_symbol_false(s):
    assert _is_special_symbol(s) is False


@pytest.mark.parametrize("s", ["AAPL", "MSFT", "BRKB"])
def test_is_plain_ticker_true(s):
    assert _is_plain_ticker(s) is True


@pytest.mark.parametrize("s", ["Apple Inc", "TOOLONGTICKER", "BTC-USD", ""])
def test_is_plain_ticker_false(s):
    assert _is_plain_ticker(s) is False


# --------------------------- _retrieval_error ---------------------------

def test_retrieval_error_with_errors():
    msg = _retrieval_error("quote", "AAPL", ["finnhub: boom", "yfinance: nope"])
    assert "AAPL" in msg
    assert "finnhub: boom" in msg


def test_retrieval_error_without_errors():
    msg = _retrieval_error("quote", "AAPL", [])
    assert msg == "Could not retrieve quote for AAPL."


# --------------------------- secret redaction ---------------------------

def test_scrub_secrets_redacts_fmp_apikey():
    raw = (
        "402 Client Error: Payment Required for url: "
        "https://financialmodelingprep.com/stable/income-statement"
        "?symbol=BTC-USD&limit=4&apikey=SUPERSECRETKEY"
    )
    scrubbed = _scrub_secrets(raw)
    assert "SUPERSECRETKEY" not in scrubbed
    assert "apikey=REDACTED" in scrubbed
    # Non-secret query params are preserved for diagnostics.
    assert "symbol=BTC-USD" in scrubbed


def test_scrub_secrets_redacts_finnhub_token():
    raw = "HTTPError for url: https://finnhub.io/api/v1/quote?symbol=AAPL&token=abc123"
    scrubbed = _scrub_secrets(raw)
    assert "abc123" not in scrubbed
    assert "token=REDACTED" in scrubbed


def test_provider_error_redacts_embedded_key():
    exc = Exception("boom for url: https://x/stable/q?apikey=LEAK&api_key=ALSOLEAK")
    out = _provider_error("fmp", exc)
    assert "LEAK" not in out and "ALSOLEAK" not in out
    assert out.startswith("fmp: Exception:")


# --------------------------- financial metric filtering ---------------------------

def test_coerce_string_list_accepts_common_shapes():
    assert _coerce_string_list(["revenue", " Revenue ", "gross profit"]) == [
        "revenue",
        "gross profit",
    ]
    assert _coerce_string_list(["revenue, gross profit"]) == [
        "revenue",
        "gross profit",
    ]
    assert _coerce_string_list("revenue, gross profit") == [
        "revenue",
        "gross profit",
    ]
    assert _coerce_string_list('["revenue","free cash flow"]') == [
        "revenue",
        "free cash flow",
    ]


def test_filter_financials_matches_provider_label_styles():
    result = {
        "provider": "fmp",
        "symbol": "AAPL",
        "statement": "income",
        "period": "annual",
        "periods": [
            {
                "period_end": "2025-09-30",
                "data": {
                    "revenue": 100,
                    "costOfRevenue": 60,
                    "grossProfit": 40,
                    "freeCashFlow": 25,
                    "operatingExpenses": 10,
                },
            }
        ],
    }
    filtered = _filter_financials(
        result, ["Revenue", "gross profit", "free cash flow", "not a metric"]
    )
    assert filtered["periods"][0]["data"] == {
        "revenue": 100,
        "grossProfit": 40,
        "freeCashFlow": 25,
    }
    assert filtered["metrics_filter"]["matched"] == {
        "Revenue": ["revenue"],
        "gross profit": ["grossProfit"],
        "free cash flow": ["freeCashFlow"],
    }
    assert filtered["metrics_filter"]["unmatched"] == ["not a metric"]


# --------------------------- sections coercion ---------------------------

def _capture_sections(monkeypatch):
    """Stub _fetch_company so the tool's section normalization can be inspected
    without resolving symbols or hitting any provider."""
    captured = {}

    async def fake_fetch(query, sections, *rest):
        captured["sections"] = sections
        return {"symbol": query, "sections": sections, "data": {}}

    monkeypatch.setattr(stock, "_fetch_company", fake_fetch)
    return captured


def test_sections_accepts_comma_separated_string(monkeypatch, tool_fns):
    captured = _capture_sections(monkeypatch)
    run(tool_fns["get_company_data"](symbol="AAPL", sections="quote,profile,financials"))
    assert captured["sections"] == ["quote", "profile", "financials"]


def test_sections_accepts_list_with_comma_joined_entry(monkeypatch, tool_fns):
    captured = _capture_sections(monkeypatch)
    run(tool_fns["get_company_data"](symbol="AAPL", sections=["quote,profile"]))
    assert captured["sections"] == ["quote", "profile"]


def test_sections_plain_list_still_works(monkeypatch, tool_fns):
    captured = _capture_sections(monkeypatch)
    run(tool_fns["get_company_data"](symbol="AAPL", sections=["quote", "profile"]))
    assert captured["sections"] == ["quote", "profile"]


def test_sections_accepts_json_encoded_string_array(monkeypatch, tool_fns):
    # Small models often pass the array JSON-encoded as a string instead of an
    # actual list; decode it rather than splitting it into bogus section names.
    captured = _capture_sections(monkeypatch)
    run(tool_fns["get_company_data"](symbol="AAPL", sections='["quote","profile"]'))
    assert captured["sections"] == ["quote", "profile"]


def test_sections_string_with_spaces_and_dupes_is_cleaned(monkeypatch, tool_fns):
    captured = _capture_sections(monkeypatch)
    run(tool_fns["get_company_data"](symbol="AAPL", sections=" Quote , profile ,quote"))
    assert captured["sections"] == ["quote", "profile"]


def test_sections_invalid_string_still_raises(monkeypatch, tool_fns):
    _capture_sections(monkeypatch)
    with pytest.raises(ToolError):
        run(tool_fns["get_company_data"](symbol="AAPL", sections="quote,bogus"))


def test_financial_metrics_forwarded_from_tool(monkeypatch, tool_fns):
    captured = {}

    async def fake_fetch(query, sections, statement, period, periods, news_items,
                         insider_weeks, history_bars, news_days, history_interval,
                         financial_metrics):
        captured["financial_metrics"] = financial_metrics
        return {"symbol": query, "sections": sections, "data": {"financials": {}}}

    monkeypatch.setattr(stock, "_fetch_company", fake_fetch)
    run(
        tool_fns["get_company_data"](
            symbol="AAPL",
            sections=["financials"],
            financial_metrics="revenue, gross profit",
        )
    )
    assert captured["financial_metrics"] == ["revenue", "gross profit"]


# --------------------------- _resolve_symbol ---------------------------

def test_resolve_symbol_special_passthrough():
    assert _resolve_symbol("btc-usd") == ("BTC-USD", None)


def test_resolve_symbol_empty_raises():
    with pytest.raises(ToolError):
        _resolve_symbol("  ")


def test_resolve_symbol_exact_ticker_short_circuits(monkeypatch):
    monkeypatch.setattr(
        stock, "_search_symbols",
        lambda q, lim: ([{"symbol": "AAPL", "description": "Apple Inc"}], [], "finnhub"),
    )
    assert _resolve_symbol("AAPL") == ("AAPL", None)


def test_resolve_symbol_name_resolves_to_first_hit(monkeypatch):
    results = [
        {"symbol": "AAPL", "description": "Apple Inc", "type": "Common Stock"},
        {"symbol": "APLE", "description": "Apple Hospitality", "type": "REIT"},
    ]
    monkeypatch.setattr(stock, "_search_symbols", lambda q, lim: (results, [], "finnhub"))
    symbol, match = _resolve_symbol("Apple")
    assert symbol == "AAPL"
    assert match["query"] == "Apple"
    assert match["matched"]["symbol"] == "AAPL"
    assert match["alternatives"][0]["symbol"] == "APLE"


def test_resolve_symbol_provider_down_but_ticker_shaped(monkeypatch):
    monkeypatch.setattr(stock, "_search_symbols", lambda q, lim: ([], ["finnhub: down"], None))
    assert _resolve_symbol("AAPL") == ("AAPL", None)


def test_resolve_symbol_provider_down_and_name_raises(monkeypatch):
    monkeypatch.setattr(stock, "_search_symbols", lambda q, lim: ([], ["finnhub: down"], None))
    with pytest.raises(ToolError):
        _resolve_symbol("Some Company Name")


def test_resolve_symbol_no_results_name_raises(monkeypatch):
    monkeypatch.setattr(stock, "_search_symbols", lambda q, lim: ([], [], "finnhub"))
    with pytest.raises(ToolError):
        _resolve_symbol("Nonexistent Company")


def test_resolve_symbol_no_results_ticker_passthrough(monkeypatch):
    monkeypatch.setattr(stock, "_search_symbols", lambda q, lim: ([], [], "finnhub"))
    assert _resolve_symbol("ZZZZ") == ("ZZZZ", None)


# --------------------------- _fetch_section ---------------------------

def test_fetch_section_primary_success():
    result, errors = _fetch_section(
        "finnhub",
        {"finnhub": lambda s: {"ok": True, "provider": "finnhub"}},
        lambda s: {"ok": True, "provider": "yfinance"},
        ("AAPL",),
    )
    assert result["provider"] == "finnhub"
    assert errors == []


def test_fetch_section_provider_not_in_map_uses_yfinance():
    result, errors = _fetch_section(
        "fmp",  # not in the primary map
        {"finnhub": lambda s: {"provider": "finnhub"}},
        lambda s: {"provider": "yfinance"},
        ("AAPL",),
    )
    assert result["provider"] == "yfinance"


def test_fetch_section_primary_none_falls_back(monkeypatch):
    monkeypatch.setattr(stock.cfg, "prefer_yfinance_fallback", True)
    result, errors = _fetch_section(
        "finnhub",
        {"finnhub": lambda s: None},  # primary returns nothing
        lambda s: {"provider": "yfinance"},
        ("AAPL",),
    )
    assert result["provider"] == "yfinance"


def test_fetch_section_primary_raises_then_falls_back(monkeypatch):
    monkeypatch.setattr(stock.cfg, "prefer_yfinance_fallback", True)

    def boom(s):
        raise RuntimeError("provider exploded")

    result, errors = _fetch_section(
        "finnhub",
        {"finnhub": boom},
        lambda s: {"provider": "yfinance"},
        ("AAPL",),
    )
    assert result["provider"] == "yfinance"
    assert any("finnhub" in e for e in errors)


# --------------------------- provider parsing (mocked HTTP) ---------------------------

def test_finnhub_quote_parses(monkeypatch):
    monkeypatch.setattr(stock.cfg, "finnhub_api_key", "key")
    monkeypatch.setattr(
        stock, "_http_get_json",
        lambda url, params=None: {"c": 100.0, "pc": 90.0, "o": 95.0, "h": 101.0, "l": 94.0, "t": 1_600_000_000},
    )
    out = stock._finnhub_quote("AAPL")
    assert out["price"] == 100.0
    assert out["previous_close"] == 90.0
    assert out["change"] == 10.0
    assert round(out["change_percent"], 2) == 11.11


def test_finnhub_quote_all_zeros_returns_none(monkeypatch):
    monkeypatch.setattr(stock.cfg, "finnhub_api_key", "key")
    monkeypatch.setattr(
        stock, "_http_get_json",
        lambda url, params=None: {"c": 0, "o": 0, "h": 0},
    )
    assert stock._finnhub_quote("AAPL") is None


def test_fmp_quote_parses_list(monkeypatch):
    monkeypatch.setattr(stock.cfg, "fmp_api_key", "key")
    monkeypatch.setattr(
        stock, "_http_get_json",
        lambda url, params=None: [{"name": "Apple", "price": 150.0, "change": 1.0,
                                   "marketCap": 3e12, "volume": 1000}],
    )
    out = stock._fmp_quote("AAPL")
    assert out["price"] == 150.0
    assert out["market_cap_formatted"] == "3.00T"


def test_fmp_quote_empty_returns_none(monkeypatch):
    monkeypatch.setattr(stock.cfg, "fmp_api_key", "key")
    monkeypatch.setattr(stock, "_http_get_json", lambda url, params=None: [])
    assert stock._fmp_quote("AAPL") is None


# --------------------------- _finnhub_peers ---------------------------

def test_finnhub_peers_drops_self_dedupes_and_caps(monkeypatch):
    monkeypatch.setattr(stock.cfg, "finnhub_api_key", "key")
    monkeypatch.setattr(
        stock, "_http_get_json",
        lambda url, params=None: ["AAPL", "MSFT", "msft", "GOOGL", "AMZN"],
    )
    out = stock._finnhub_peers("AAPL", limit=2)
    # Self ("AAPL") dropped, case-insensitive de-dupe of MSFT, capped to 2.
    assert out["peers"] == ["MSFT", "GOOGL"]
    assert out["provider"] == "finnhub"


def test_finnhub_peers_only_self_returns_none(monkeypatch):
    monkeypatch.setattr(stock.cfg, "finnhub_api_key", "key")
    monkeypatch.setattr(stock, "_http_get_json", lambda url, params=None: ["AAPL"])
    assert stock._finnhub_peers("AAPL", limit=10) is None


def test_finnhub_peers_empty_returns_none(monkeypatch):
    monkeypatch.setattr(stock.cfg, "finnhub_api_key", "key")
    monkeypatch.setattr(stock, "_http_get_json", lambda url, params=None: [])
    assert stock._finnhub_peers("AAPL", limit=10) is None


# --------------------------- _http_get_json caching ---------------------------

def test_http_get_json_caches(monkeypatch):
    monkeypatch.setattr(stock, "_cache", TTLCache(60))
    calls = {"n": 0}

    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"ok": True}

    def fake_get(url, params=None, timeout=None, headers=None):
        calls["n"] += 1
        return FakeResp()

    class FakeSession:
        get = staticmethod(fake_get)

    monkeypatch.setattr(stock, "_session_for_thread", lambda: FakeSession())
    a = stock._http_get_json("https://x.com/api", {"q": 1})
    b = stock._http_get_json("https://x.com/api", {"q": 1})
    assert a == b == {"ok": True}
    assert calls["n"] == 1  # second call served from cache


def test_http_get_json_cache_key_does_not_retain_credentials(monkeypatch):
    cache = TTLCache(60)
    monkeypatch.setattr(stock, "_cache", cache)

    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"ok": True}

    class FakeSession:
        @staticmethod
        def get(*args, **kwargs):
            return FakeResp()

    monkeypatch.setattr(stock, "_session_for_thread", lambda: FakeSession())
    stock._http_get_json("https://x.com/api", {"symbol": "AAPL", "token": "SECRET"})
    assert all("SECRET" not in key for key in cache._data)


# --------------------------- _yfinance_dividends / _yfinance_ownership ---------------------------

def test_yfinance_dividends_parses_and_orders(monkeypatch):
    import pandas as pd

    class FakeTicker:
        dividends = pd.Series(
            [0.22, 0.23, 0.24],
            index=pd.to_datetime(["2024-02-01", "2024-05-01", "2024-08-01"]),
        )
        splits = pd.Series([4.0], index=pd.to_datetime(["2020-08-31"]))

    monkeypatch.setattr(stock, "_yfinance_ticker", lambda s: FakeTicker())
    out = stock._yfinance_dividends("AAPL", max_events=24)
    # Most recent dividend first.
    assert out["dividends"][0]["date"] == "2024-08-01"
    assert out["dividends"][0]["amount"] == 0.24
    assert out["dividend_count"] == 3
    assert out["splits"][0]["ratio"] == 4.0


def test_yfinance_dividends_caps_events(monkeypatch):
    import pandas as pd

    idx = pd.to_datetime([f"2020-01-{d:02d}" for d in range(1, 11)])

    class FakeTicker:
        dividends = pd.Series(range(1, 11), index=idx).astype(float)
        splits = pd.Series(dtype=float)

    monkeypatch.setattr(stock, "_yfinance_ticker", lambda s: FakeTicker())
    out = stock._yfinance_dividends("AAPL", max_events=3)
    assert len(out["dividends"]) == 3


def test_yfinance_dividends_none_when_empty(monkeypatch):
    import pandas as pd

    class FakeTicker:
        dividends = pd.Series(dtype=float)
        splits = pd.Series(dtype=float)

    monkeypatch.setattr(stock, "_yfinance_ticker", lambda s: FakeTicker())
    assert stock._yfinance_dividends("AAPL", max_events=24) is None


def test_yfinance_ownership_parses(monkeypatch):
    import pandas as pd

    major = pd.DataFrame(
        {"Value": [0.0007, 0.62]},
        index=["insidersPercentHeld", "institutionsPercentHeld"],
    )
    inst = pd.DataFrame([
        {"Date Reported": pd.Timestamp("2024-03-31"), "Holder": "Vanguard",
         "Shares": 1234, "pctHeld": 0.08, "Value": 5000},
    ])

    class FakeTicker:
        major_holders = major
        institutional_holders = inst

    monkeypatch.setattr(stock, "_yfinance_ticker", lambda s: FakeTicker())
    out = stock._yfinance_ownership("AAPL", max_holders=10)
    assert out["ownership_summary"]["institutionsPercentHeld"] == 0.62
    assert out["institutional_holders"][0]["holder"] == "Vanguard"
    assert out["institutional_holders"][0]["date_reported"] == "2024-03-31"


def test_yfinance_ownership_none_when_empty(monkeypatch):
    import pandas as pd

    class FakeTicker:
        major_holders = pd.DataFrame()
        institutional_holders = pd.DataFrame()

    monkeypatch.setattr(stock, "_yfinance_ticker", lambda s: FakeTicker())
    assert stock._yfinance_ownership("AAPL", max_holders=10) is None


# --------------------------- insider transactions ---------------------------

def test_safe_float_rejects_non_finite():
    # NaN/Infinity are valid floats but serialize to invalid JSON tokens, so the
    # shared coercion must drop them to None.
    assert stock._safe_float(float("nan")) is None
    assert stock._safe_float(float("inf")) is None
    assert stock._safe_float(float("-inf")) is None
    assert stock._safe_float(3.5) == 3.5


def test_yfinance_insiders_nan_value_and_neutral_count(monkeypatch):
    import json
    import pandas as pd
    from tools.serialize import to_json

    today = pd.Timestamp.today().normalize()
    # 1 sell + 2 neutral (a gift and a conversion), matching the bug report; the
    # neutral gift carries a NaN Value (yfinance's marker for an absent number).
    df = pd.DataFrame([
        {"Start Date": today, "Insider": "ALICE", "Position": "CEO",
         "Transaction": "Sale", "Text": "Sale", "Shares": 116, "Value": 5000.0},
        {"Start Date": today, "Insider": "NEWSTEAD JENNIFER", "Position": "Dir",
         "Transaction": "Gift", "Text": "Gift", "Shares": 10, "Value": float("nan")},
        {"Start Date": today, "Insider": "BOB", "Position": "CFO",
         "Transaction": "Conversion", "Text": "Conversion", "Shares": 5, "Value": 200.0},
    ])

    class FakeTicker:
        insider_transactions = df

    monkeypatch.setattr(stock, "_yfinance_ticker", lambda s: FakeTicker())
    out = stock._yfinance_insider_transactions("AAPL", weeks=52)

    # Bug 2: neutral transactions are counted and the breakdown reconciles.
    s = out["summary"]
    assert s["total_transactions"] == 3
    assert s["buy_transactions"] == 0
    assert s["sell_transactions"] == 1
    assert s["neutral_transactions"] == 2
    assert (
        s["buy_transactions"] + s["sell_transactions"] + s["neutral_transactions"]
        == s["total_transactions"]
    )

    # Bug 1: the NaN Value becomes null, and the serialized payload is valid JSON
    # (no bare NaN token that would break a strict parser).
    nan_row = next(t for t in out["transactions"] if t["name"] == "NEWSTEAD JENNIFER")
    assert nan_row["value"] is None
    serialized = to_json(out)
    assert "NaN" not in serialized
    json.loads(serialized)


def test_finnhub_insiders_counts_neutral(monkeypatch):
    monkeypatch.setattr(stock.cfg, "finnhub_api_key", "KEY")
    payload = {"data": [
        {"name": "A", "change": -116, "transactionDate": "2026-06-20", "transactionCode": "S"},
        {"name": "B", "change": 0, "transactionDate": "2026-06-20", "transactionCode": "A"},
        {"name": "C", "change": 0, "transactionDate": "2026-06-20", "transactionCode": "M"},
    ]}
    monkeypatch.setattr(stock, "_http_get_json", lambda url, params=None: payload)
    out = stock._finnhub_insider_transactions("AAPL", weeks=52)
    s = out["summary"]
    assert (s["buy_transactions"], s["sell_transactions"], s["neutral_transactions"]) == (0, 1, 2)
    assert (
        s["buy_transactions"] + s["sell_transactions"] + s["neutral_transactions"]
        == s["total_transactions"]
    )


def test_new_sections_are_valid():
    for sec in ("peers", "dividends", "ownership"):
        assert sec in stock.VALID_SECTIONS
        assert sec in stock._SECTION_FETCHERS


# --------------------------- _gather_sections (async) ---------------------------

def test_gather_sections_clamps_and_collects(monkeypatch):
    captured = {}

    def fake_quote(symbol, opts):
        captured["opts"] = opts
        return {"provider": "x", "symbol": symbol}, []

    def fake_news(symbol, opts):
        return None, ["finnhub: empty"]

    monkeypatch.setitem(stock._SECTION_FETCHERS, "quote", fake_quote)
    monkeypatch.setitem(stock._SECTION_FETCHERS, "news", fake_news)

    data, errors = run(_gather_sections(
        "AAPL", ["quote", "news"], "income", "annual",
        periods=9999, news_items=9999, insider_weeks=None,
        history_bars=None, news_days=None, history_interval="1d",
    ))
    assert "quote" in data
    assert errors["news"] == ["finnhub: empty"]
    # periods clamped to the configured financial cap.
    assert captured["opts"]["financial_periods"] == stock.cfg.max_financial_periods
    assert captured["opts"]["news_items"] == stock.cfg.max_news_items


# --------------------------- get_company_data tool (validation) ---------------------------

def test_get_company_data_invalid_section_raises(tool_fns):
    fn = tool_fns["get_company_data"]
    with pytest.raises(ToolError) as exc:
        run(fn(symbol="AAPL", sections=["bogus"]))
    assert "Invalid section" in str(exc.value)


def test_get_company_data_invalid_statement_raises(tool_fns):
    fn = tool_fns["get_company_data"]
    with pytest.raises(ToolError):
        run(fn(symbol="AAPL", sections=["financials"], statement="bogus"))


def test_get_company_data_empty_symbol_raises(tool_fns):
    fn = tool_fns["get_company_data"]
    with pytest.raises(ToolError):
        run(fn(symbol="   "))


def test_get_company_data_single_happy_path(monkeypatch, tool_fns):
    async def fake_fetch_company(raw_query, *args):
        return {"symbol": raw_query.upper(), "sections": ["quote"],
                "data": {"quote": {"price": 1.0}}}

    monkeypatch.setattr(stock, "_fetch_company", fake_fetch_company)
    fn = tool_fns["get_company_data"]
    out = json.loads(run(fn(symbol="AAPL", sections=["quote"])))
    assert out["symbol"] == "AAPL"
    assert out["data"]["quote"]["price"] == 1.0


def test_get_company_data_resolved_name_with_partial_errors(monkeypatch, tool_fns):
    # Real _fetch_company: a company name resolves via symbol search, one
    # section succeeds and one fails, so resolved_from and errors both appear.
    def fake_search(query, limit):
        return [{"symbol": "AAPL", "description": "Apple Inc"}], [], "finnhub"

    def fake_quote(symbol, opts):
        return {"provider": "x", "symbol": symbol, "price": 1.0}, []

    def fake_news(symbol, opts):
        return None, ["finnhub: empty"]

    monkeypatch.setattr(stock, "_search_symbols", fake_search)
    monkeypatch.setitem(stock._SECTION_FETCHERS, "quote", fake_quote)
    monkeypatch.setitem(stock._SECTION_FETCHERS, "news", fake_news)
    fn = tool_fns["get_company_data"]
    out = json.loads(run(fn(symbol="Apple", sections=["quote", "news"])))
    assert out["symbol"] == "AAPL"
    assert out["resolved_from"]["query"] == "Apple"
    assert out["resolved_from"]["matched"]["symbol"] == "AAPL"
    assert out["data"]["quote"]["price"] == 1.0
    assert out["errors"] == {"news": ["finnhub: empty"]}


def test_get_company_data_decodes_json_string_list(monkeypatch, tool_fns):
    async def fake_fetch_company(raw_query, *args):
        return {"symbol": raw_query.upper(), "sections": ["quote"], "data": {"quote": {}}}

    monkeypatch.setattr(stock, "_fetch_company", fake_fetch_company)
    fn = tool_fns["get_company_data"]
    # A list passed as a JSON-encoded string should be decoded into a batch.
    out = json.loads(run(fn(symbol='["AAPL","MSFT"]', sections=["quote"])))
    assert "results" in out
    symbols = {r["symbol"] for r in out["results"]}
    assert symbols == {"AAPL", "MSFT"}


def test_get_company_data_skips_beyond_max_symbols(monkeypatch, tool_fns):
    monkeypatch.setattr(stock.cfg, "max_symbols", 1)

    async def fake_fetch_company(raw_query, *args):
        return {"symbol": raw_query.upper(), "sections": ["quote"], "data": {"quote": {}}}

    monkeypatch.setattr(stock, "_fetch_company", fake_fetch_company)
    fn = tool_fns["get_company_data"]
    out = json.loads(run(fn(symbol=["AAPL", "MSFT"], sections=["quote"])))
    assert out["results"][0]["symbol"] == "AAPL"
    # MSFT skipped past the per-call limit.
    assert any("Skipped" in r.get("error", "") for r in out["results"])
    assert "note" in out


def test_metric_matches_rejects_empty_and_inverted_substrings():
    """#25: Empty label never matches, and shorter unrelated labels don't match longer targets."""
    assert stock._metric_matches("", stock._metric_targets("ebitda")) is False
    assert stock._metric_matches("---", stock._metric_targets("revenue")) is False
    assert stock._metric_matches("EBIT", stock._metric_targets("ebitda")) is False
    assert stock._metric_matches("Cash", stock._metric_targets("free_cash_flow")) is False
    assert stock._metric_matches("EBITDA", stock._metric_targets("ebitda")) is True
    assert stock._metric_matches("Total Revenue", stock._metric_targets("revenue")) is True
    assert stock._metric_matches("Cost Of Revenue", stock._metric_targets("revenue")) is False


def test_yfinance_profile_preserves_sub_one_percent_dividend_yield(monkeypatch):
    """#25: Current yfinance already returns dividendYield as a percentage; don't multiply by 100."""
    class _Ticker:
        info = {
            "longName": "Apple Inc.",
            "symbol": "AAPL",
            "dividendYield": 0.42,
            "profitMargins": 0.25,
        }

    monkeypatch.setattr(stock, "_yfinance_ticker", lambda s: _Ticker())
    out = stock._yfinance_profile("AAPL")
    assert out["key_metrics"]["dividend_yield_percent"] == 0.42
    assert out["key_metrics"]["profit_margin_percent"] == 25.0


def test_yfinance_insiders_and_ownership_tolerate_nat_and_nan(monkeypatch):
    """#25: pd.NaT dates and float('nan') Text/Transaction must not crash or mask fallback text."""
    import pandas as pd

    class _Ticker:
        insider_transactions = pd.DataFrame([
            {
                "Start Date": pd.NaT,
                "Text": float("nan"),
                "Transaction": "Sale at price 150",
                "Insider": "Alice",
                "Position": float("nan"),
                "Shares": 100,
                "Value": 15000.0,
            }
        ])
        major_holders = None
        institutional_holders = pd.DataFrame([
            {
                "Holder": "Vanguard",
                "Shares": 1000,
                "Date Reported": pd.NaT,
                "pctHeld": 0.08,
                "Value": 100000.0,
            }
        ])

    monkeypatch.setattr(stock, "_yfinance_ticker", lambda s: _Ticker())
    insiders = stock._yfinance_insider_transactions("AAPL", weeks=12)
    assert insiders is not None
    tx = insiders["transactions"][0]
    assert tx["transaction_date"] is None
    assert tx["direction"] == "sell"
    assert tx["transaction_type"] == "Sale at price 150"
    assert tx["position"] is None

    own = stock._yfinance_ownership("AAPL", max_holders=5)
    assert own["institutional_holders"][0]["date_reported"] is None


def test_fmp_earnings_uses_abs_estimate_for_negative_eps(monkeypatch):
    """#25: Beating a negative EPS estimate produces a positive surprise_percent."""
    monkeypatch.setattr(
        stock,
        "_fmp_get",
        lambda path, params: [
            {"date": "2026-01-31", "epsActual": -0.5, "epsEstimated": -1.0}
        ],
    )
    out = stock._fmp_earnings("LOSS", limit=4)
    row = out["earnings"][0]
    assert row["surprise"] == 0.5
    assert row["surprise_percent"] == 50.0


def test_finnhub_search_promotes_exact_symbol_before_slicing(monkeypatch):
    """#25: Exact ticker match past index `limit` must be promoted before slicing."""
    monkeypatch.setattr(stock, "_finnhub_require_key", lambda: "tok")
    raw = [{"symbol": f"F.{i}", "description": f"Foreign {i}", "type": "ETP"} for i in range(12)]
    raw.append({"symbol": "F", "description": "FORD MOTOR CO", "type": "Common Stock"})
    monkeypatch.setattr(stock, "_http_get_json", lambda url, params: {"result": raw})
    out = stock._finnhub_search("F", limit=5)
    assert len(out) == 5
    assert out[0]["symbol"] == "F"


def test_get_company_data_propagates_cancelled_error(monkeypatch, tool_fns):
    """#25: Batch asyncio.gather must re-raise asyncio.CancelledError rather than swallowing it."""
    import asyncio

    async def cancel_fetch(raw_query, *args):
        if raw_query == "MSFT":
            raise asyncio.CancelledError()
        return {"symbol": raw_query, "sections": ["quote"], "data": {"quote": {}}}

    monkeypatch.setattr(stock, "_fetch_company", cancel_fetch)
    fn = tool_fns["get_company_data"]
    with pytest.raises(asyncio.CancelledError):
        run(fn(symbol=["AAPL", "MSFT"], sections=["quote"]))


def test_yfinance_results_are_cached(monkeypatch):
    """#44: Repeated yfinance fetches reuse the TTLCache instead of hitting Yahoo again."""
    calls = 0

    class FakeTicker:
        info = {"longName": "Apple Inc.", "symbol": "AAPL", "sector": "Technology"}

    def fake_ticker(sym):
        nonlocal calls
        calls += 1
        return FakeTicker()

    monkeypatch.setattr(stock, "_yfinance_ticker", fake_ticker)
    first = stock._yfinance_profile("AAPL")
    second = stock._yfinance_profile("AAPL")
    assert first == second
    assert calls == 1


def test_obvious_uppercase_ticker_skips_search_with_allcaps_name_fallback(monkeypatch):
    """#44: Canonical uppercase tickers skip search, while all-caps names still resolve on empty data."""
    search_calls = []

    def fake_search(query, limit):
        search_calls.append(query)
        if query == "APPLE":
            return [{"symbol": "AAPL", "description": "Apple Inc", "type": "Common Stock"}], [], "finnhub"
        return [], [], "finnhub"

    monkeypatch.setattr(stock, "_search_symbols", fake_search)
    assert _resolve_symbol("AAPL") == ("AAPL", None)
    assert search_calls == []

    # All-caps company name ("APPLE") falls back to search when initial sections fail.
    def fake_quote(symbol, opts):
        if symbol == "AAPL":
            return {"provider": "x", "symbol": "AAPL", "price": 200.0}, []
        return None, ["no data"]

    monkeypatch.setitem(stock._SECTION_FETCHERS, "quote", fake_quote)
    payload = run(
        stock._fetch_company(
            "APPLE", ["quote"], "income", "annual", None, None, None, None, None, "1d"
        )
    )
    assert payload["symbol"] == "AAPL"
    assert payload["resolved_from"]["query"] == "APPLE"
    assert search_calls == ["APPLE"]


def test_stock_close_clients_closes_tracked_sessions(monkeypatch):
    """#45: close_clients() closes every tracked thread-local requests.Session."""
    closed = []

    class FakeSession:
        def __init__(self):
            self.headers = {}

        def close(self):
            closed.append(self)

    monkeypatch.setattr(stock.requests, "Session", FakeSession)
    run(stock.close_clients())
    s1 = stock._session_for_thread()
    assert stock._session_for_thread() is s1
    run(stock.close_clients())
    assert s1 in closed
    s2 = stock._session_for_thread()
    assert s2 is not s1
    run(stock.close_clients())


def test_stock_rejects_non_string_sections_json_items_and_guards_malformed_provider_payloads(
    monkeypatch, tool_fns
):
    """#42: Non-string sections items raise ToolError; malformed news/earnings payloads return None."""
    with pytest.raises(ToolError, match="section name strings"):
        run(tool_fns["get_company_data"](symbol="AAPL", sections='[123, "quote"]'))

    monkeypatch.setattr(stock.cfg, "finnhub_api_key", "fh-key")
    monkeypatch.setattr(stock, "_http_get_json", lambda *a, **kw: {"error": "not a list"})
    assert stock._finnhub_earnings("AAPL", 4) is None
    assert stock._finnhub_news("AAPL", 4) is None

    monkeypatch.setattr(stock, "_http_get_json", lambda *a, **kw: ["not-a-dict", None])
    assert stock._finnhub_earnings("AAPL", 4) is None
    assert stock._finnhub_news("AAPL", 4) is None

    class BadNewsTicker:
        news = ["not-a-dict", {"content": "not-a-dict", "title": "Fallback title", "publisher": "Pub"}]

    monkeypatch.setattr(stock, "_yfinance_ticker", lambda sym: BadNewsTicker())
    res = stock._yfinance_news("AAPL", 5)
    assert res is not None
    assert res["count"] == 1
    assert res["articles"][0]["headline"] == "Fallback title"
