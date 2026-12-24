import datetime
import http.client
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock
from urllib.error import HTTPError, URLError

import polars as pl
import pytest

from fast_trade import run_backtest
from fast_trade.assetfeed import AssetFeedClient, add_mentions_column


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def chart_body(series, **extra):
    data = {
        "asset": {"class": "crypto", "identifier": "BTC", "name": "Bitcoin"},
        "kind": "mentions",
        "unit": "mentions per day",
        "days": 90,
        "series": series,
        **extra,
    }
    return json.dumps({"success": True, "data": data, "meta": None}).encode()


class StubClient:
    """Stands in for AssetFeedClient so no request is ever made."""

    def __init__(self, daily):
        self.daily = daily
        self.calls = []

    def mentions(self, identifier, asset_class="crypto", days=7):
        self.calls.append((identifier, asset_class, days))
        return self.daily


def daily_frame(rows):
    return pl.DataFrame(
        {"date": [r[0] for r in rows], "mentions": [r[1] for r in rows]},
        schema={"date": pl.Date, "mentions": pl.Float64},
    )


def hourly_df(start, hours, close=100.0):
    return pl.DataFrame(
        {
            "date": [start + datetime.timedelta(hours=h) for h in range(hours)],
            "open": [close] * hours,
            "high": [close] * hours,
            "low": [close] * hours,
            "close": [close] * hours,
            "volume": [1.0] * hours,
        }
    )


def test_request_uses_api_host_query_encoding_and_token_header():
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["token"] = request.get_header("X-api-token")
        captured["timeout"] = timeout
        return FakeResponse(chart_body([]))

    with mock.patch("fast_trade.assetfeed._urlopen", side_effect=fake_urlopen):
        AssetFeedClient(api_key="test-key", timeout=12).chart_data("crypto", "BTC", "mentions", 90)

    assert captured == {
        "url": "https://api.assetfeed.com/api/v2/get_chart_data?class=crypto&identifier=BTC&kind=mentions&days=90",
        "token": "test-key",
        "timeout": 12,
    }


def test_chart_data_asks_for_7_days_by_default():
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        return FakeResponse(chart_body([]))

    with mock.patch("fast_trade.assetfeed._urlopen", side_effect=fake_urlopen):
        AssetFeedClient(api_key="k").chart_data("crypto", "BTC", "mentions")

    assert captured["url"].endswith("days=7")


def test_constructor_reads_api_key_from_environment(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "environment-key")

    assert AssetFeedClient().api_key == "environment-key"
    assert AssetFeedClient(api_key="constructor-key").api_key == "constructor-key"
    assert AssetFeedClient(api_key=" padded-key\n").api_key == "padded-key"


def test_missing_api_key_fails_before_any_request(monkeypatch):
    monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)

    with mock.patch("fast_trade.assetfeed._urlopen") as fake_urlopen:
        with pytest.raises(RuntimeError, match="API key required"):
            AssetFeedClient().mentions("BTC")

    fake_urlopen.assert_not_called()


@pytest.mark.parametrize("api_key", ["secret\nkey", "secret key", "secret\x00key"])
def test_request_rejects_bad_api_key_without_echoing_it(api_key):
    with mock.patch("fast_trade.assetfeed._urlopen") as fake_urlopen:
        with pytest.raises(RuntimeError, match="invalid characters") as excinfo:
            AssetFeedClient(api_key=api_key).mentions("BTC")

    fake_urlopen.assert_not_called()
    assert "secret" not in str(excinfo.value)


def test_request_wraps_http_errors():
    error = HTTPError(
        "https://example.test", 403, "Forbidden", {}, io.BytesIO(b'{"error": {"code": "tier_restricted"}}')
    )

    with mock.patch("fast_trade.assetfeed._urlopen", side_effect=error):
        with pytest.raises(RuntimeError, match="does not include that many days, use 7 or fewer"):
            AssetFeedClient(api_key="k").mentions("BTC", days=365)


def test_request_wraps_url_and_timeout_errors():
    with mock.patch("fast_trade.assetfeed._urlopen", side_effect=URLError("no route")):
        with pytest.raises(RuntimeError, match="no route"):
            AssetFeedClient(api_key="k").mentions("BTC")

    with mock.patch("fast_trade.assetfeed._urlopen", side_effect=TimeoutError("slow")):
        with pytest.raises(RuntimeError, match="timed out"):
            AssetFeedClient(api_key="k").mentions("BTC")


@pytest.mark.parametrize(
    "body,message",
    [
        (b"not-json", "not valid JSON"),
        (b'["not", "an", "object"]', "not a JSON object"),
        (
            b'{"success": false, "error": {"code": "unavailable", "message": "No crypto found for identifier: ZZZ"}}',
            "unavailable: No crypto found for identifier: ZZZ",
        ),
        (b'{"success": true, "data": null}', "no data object"),
        (b'{"success": true, "data": {"unit": "x"}}', "no mentions series"),
        (b'{"success": true, "data": {"series": [{"value": 3}]}}', "malformed row"),
    ],
)
def test_bad_responses_raise_readable_errors(body, message):
    with mock.patch("fast_trade.assetfeed._urlopen", return_value=FakeResponse(body)):
        with pytest.raises(RuntimeError, match=message):
            AssetFeedClient(api_key="k").mentions("BTC")


def test_request_does_not_follow_redirects(monkeypatch):
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    paths = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            if self.path.startswith("/api/v2/"):
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/target")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = AssetFeedClient(
            api_key="secret-key", base_url=f"http://127.0.0.1:{server.server_port}/api/v2/"
        )
        with pytest.raises(RuntimeError, match="HTTP 302") as excinfo:
            client.mentions("BTC")
    finally:
        server.shutdown()
        server.server_close()

    assert len(paths) == 1 and paths[0].startswith("/api/v2/get_chart_data")
    assert "secret-key" not in str(excinfo.value)


def test_mentions_returns_a_daily_float_frame_and_keeps_null_days():
    body = chart_body(
        [
            {"date": "2026-01-01", "value": 12},
            {"date": "2026-01-02", "value": None},
            {"date": "2026-01-03", "value": 7},
        ]
    )

    with mock.patch("fast_trade.assetfeed._urlopen", return_value=FakeResponse(body)):
        frame = AssetFeedClient(api_key="k").mentions("BTC")

    assert frame.schema == {"date": pl.Date, "mentions": pl.Float64}
    assert frame["date"].to_list() == [
        datetime.date(2026, 1, 1),
        datetime.date(2026, 1, 2),
        datetime.date(2026, 1, 3),
    ]
    assert frame["mentions"].to_list() == [12.0, None, 7.0]


def test_add_mentions_column_gives_every_bar_of_a_day_that_days_count():
    df = hourly_df(datetime.datetime(2026, 1, 1), 48)
    stub = StubClient(daily_frame([(datetime.date(2026, 1, 1), 10.0), (datetime.date(2026, 1, 2), 30.0)]))

    out = add_mentions_column(df, "BTC", client=stub)

    assert stub.calls == [("BTC", "crypto", 7)]
    assert out.height == df.height
    assert out["date"].to_list() == df["date"].to_list()
    assert out["mentions"].to_list() == [10.0] * 24 + [30.0] * 24
    assert out.columns == df.columns + ["mentions"]
    assert out.schema["mentions"] == pl.Float64


def test_add_mentions_column_leaves_uncovered_days_null_not_zero():
    df = hourly_df(datetime.datetime(2026, 1, 1), 72)
    stub = StubClient(daily_frame([(datetime.date(2026, 1, 2), 30.0)]))

    out = add_mentions_column(df, "BTC", client=stub)

    assert out["mentions"].to_list() == [None] * 24 + [30.0] * 24 + [None] * 24


def test_lag_days_shows_each_bar_the_previous_days_count():
    df = hourly_df(datetime.datetime(2026, 1, 1), 48)
    stub = StubClient(daily_frame([(datetime.date(2026, 1, 1), 10.0), (datetime.date(2026, 1, 2), 30.0)]))

    out = add_mentions_column(df, "BTC", lag_days=1, client=stub)

    assert out["mentions"].to_list() == [None] * 24 + [10.0] * 24


def test_negative_lag_is_refused_because_it_looks_ahead():
    with pytest.raises(ValueError, match="lag_days"):
        add_mentions_column(hourly_df(datetime.datetime(2026, 1, 1), 2), "BTC", lag_days=-1, client=StubClient(None))


def test_add_mentions_column_passes_class_and_days_and_names_the_column():
    df = hourly_df(datetime.datetime(2026, 1, 1), 24)
    stub = StubClient(daily_frame([(datetime.date(2026, 1, 1), 5.0)]))

    out = add_mentions_column(df, "ETH", asset_class="crypto", days=30, column="eth_mentions", client=stub)

    assert stub.calls == [("ETH", "crypto", 30)]
    assert out["eth_mentions"].to_list() == [5.0] * 24
    assert "mentions" not in out.columns


def test_add_mentions_column_replaces_an_existing_column():
    df = hourly_df(datetime.datetime(2026, 1, 1), 24).with_columns(pl.lit(-1.0).alias("mentions"))
    stub = StubClient(daily_frame([(datetime.date(2026, 1, 1), 5.0)]))

    out = add_mentions_column(df, "BTC", client=stub)

    assert out.columns.count("mentions") == 1
    assert out["mentions"].to_list() == [5.0] * 24


def test_mentions_column_drives_yaml_style_rules_in_a_backtest():
    # price rises 100 -> 124 over 24 hours; rule: enter while mentions are above 20
    df = hourly_df(datetime.datetime(2026, 1, 1), 48).with_columns(
        (pl.Series(range(48)) + 100.0).alias("close")
    )
    stub = StubClient(daily_frame([(datetime.date(2026, 1, 1), 5.0), (datetime.date(2026, 1, 2), 50.0)]))
    df = add_mentions_column(df, "BTC", client=stub)

    backtest = {
        "freq": "1h",
        "start": "2026-01-01",
        "stop": "2026-01-02",
        "base_balance": 1000,
        "comission": 0,
        "datapoints": [{"name": "mentions", "transformer": "column", "args": ["mentions"]}],
        "enter": [["mentions", ">", 20]],
        "exit": [["mentions", "<", 20]],
    }
    result = run_backtest(backtest, df=df)

    entries = result["df"].filter(pl.col("action") == "e")
    assert entries.height >= 1
    assert entries["date"].min() >= datetime.datetime(2026, 1, 2)


def test_incomplete_current_day_is_dropped_by_default():
    df = hourly_df(datetime.datetime(2026, 1, 1), 72)
    stub = StubClient(
        daily_frame(
            [
                (datetime.date(2026, 1, 1), 10.0),
                (datetime.date(2026, 1, 2), 30.0),
                (datetime.date(2026, 1, 3), 4.0),  # today: counted so far only
            ]
        )
    )

    with mock.patch("fast_trade.assetfeed._utc_today", return_value=datetime.date(2026, 1, 3)):
        out = add_mentions_column(df, "BTC", client=stub)

    assert out["mentions"].to_list() == [10.0] * 24 + [30.0] * 24 + [None] * 24


def test_include_today_keeps_the_incomplete_day():
    df = hourly_df(datetime.datetime(2026, 1, 1), 72)
    stub = StubClient(
        daily_frame(
            [
                (datetime.date(2026, 1, 1), 10.0),
                (datetime.date(2026, 1, 2), 30.0),
                (datetime.date(2026, 1, 3), 4.0),
            ]
        )
    )

    with mock.patch("fast_trade.assetfeed._utc_today", return_value=datetime.date(2026, 1, 3)):
        out = add_mentions_column(df, "BTC", include_today=True, client=stub)

    assert out["mentions"].to_list() == [10.0] * 24 + [30.0] * 24 + [4.0] * 24


def test_lag_does_not_carry_the_incomplete_day_onto_tomorrow():
    # with lag_days=1 today's partial count would land on tomorrow's bars
    df = hourly_df(datetime.datetime(2026, 1, 2), 48)
    stub = StubClient(
        daily_frame([(datetime.date(2026, 1, 2), 30.0), (datetime.date(2026, 1, 3), 4.0)])
    )

    with mock.patch("fast_trade.assetfeed._utc_today", return_value=datetime.date(2026, 1, 3)):
        out = add_mentions_column(df, "BTC", lag_days=1, client=stub)

    assert out["mentions"].to_list() == [None] * 24 + [30.0] * 24


def test_default_call_fills_7_days_that_end_the_day_before_yesterday():
    today = datetime.date(2026, 1, 10)
    start = today - datetime.timedelta(days=8)
    series = [
        {"date": (start + datetime.timedelta(days=i)).isoformat(), "value": 10 + i} for i in range(7)
    ]
    assert series[-1]["date"] == (today - datetime.timedelta(days=2)).isoformat()
    urls = []

    def fake_urlopen(request, timeout):
        urls.append(request.full_url)
        return FakeResponse(chart_body(series, days=7))

    df = hourly_df(datetime.datetime.combine(start, datetime.time()), 9 * 24)

    with mock.patch("fast_trade.assetfeed._urlopen", side_effect=fake_urlopen):
        with mock.patch("fast_trade.assetfeed._utc_today", return_value=today):
            out = add_mentions_column(df, "BTC", client=AssetFeedClient(api_key="k"))

    assert len(urls) == 1 and urls[0].endswith("days=7")
    expected = [float(10 + i) for i in range(7) for _ in range(24)] + [None] * 48
    assert out["mentions"].to_list() == expected


def test_utc_today_is_a_plain_date():
    from fast_trade.assetfeed import _utc_today

    today = _utc_today()
    assert type(today) is datetime.date
    assert abs((today - datetime.datetime.now(datetime.timezone.utc).date()).days) <= 1


class BrokenResponse(FakeResponse):
    def __init__(self, error):
        super().__init__()
        self.error = error

    def read(self, *args):
        raise self.error


@pytest.mark.parametrize(
    "error",
    [http.client.IncompleteRead(b'{"success"'), ConnectionResetError("reset by peer")],
)
def test_connection_lost_while_reading_raises_a_readable_error(error):
    with mock.patch("fast_trade.assetfeed._urlopen", return_value=BrokenResponse(error)):
        with pytest.raises(RuntimeError, match="AssetFeed request failed"):
            AssetFeedClient(api_key="k").mentions("bitcoin")


def test_server_closing_without_an_answer_raises_a_readable_error():
    error = http.client.RemoteDisconnected("Remote end closed connection without response")

    with mock.patch("fast_trade.assetfeed._urlopen", side_effect=error):
        with pytest.raises(RuntimeError, match="AssetFeed request failed"):
            AssetFeedClient(api_key="k").mentions("bitcoin")


def test_unreadable_error_body_still_reports_the_status():
    error = HTTPError("https://example.test", 429, "Too Many Requests", {}, BrokenResponse(ConnectionResetError()))

    with mock.patch("fast_trade.assetfeed._urlopen", side_effect=error):
        with pytest.raises(RuntimeError, match="HTTP 429"):
            AssetFeedClient(api_key="k").mentions("bitcoin")


@pytest.mark.parametrize("body", [b"\xff\xfe\x00", b'{"success": true, "data": ' + b"1" * 5000 + b"}"])
def test_undecodable_response_raises_a_readable_error(body):
    with mock.patch("fast_trade.assetfeed._urlopen", return_value=FakeResponse(body)):
        with pytest.raises(RuntimeError, match="not valid JSON"):
            AssetFeedClient(api_key="k").mentions("bitcoin")


@pytest.mark.parametrize("value", ["1e400", "NaN", "Infinity", "-Infinity", "1" + "0" * 400, "-5", "true"])
def test_impossible_counts_are_null(value):
    body = (
        '{"success": true, "data": {"series": ['
        f'{{"date": "2026-01-01", "value": {value}}}, {{"date": "2026-01-02", "value": 7}}]}}}}'
    ).encode()

    with mock.patch("fast_trade.assetfeed._urlopen", return_value=FakeResponse(body)):
        frame = AssetFeedClient(api_key="k").mentions("bitcoin")

    assert frame["mentions"].to_list() == [None, 7.0]


@pytest.mark.parametrize(
    "status, code, message",
    [
        (401, "invalid_api_key", "the API key was not accepted"),
        (403, "tier_restricted", "use 7 or fewer"),
        (403, "waitlist_access_required", "not allowed to read this data"),
        (429, "credits_exhausted", "no requests left for now"),
        (429, "insufficient_credits", "no requests left for now"),
        (429, "member_limit_reached", "no requests left for now"),
        (429, "rate_limited", "too many requests with this key"),
    ],
)
def test_refusals_say_what_happened_without_the_server_text(status, code, message):
    body = json.dumps({"success": False, "error": {"code": code, "message": "server wording"}})
    error = HTTPError("https://example.test", status, "Refused", {}, io.BytesIO(body.encode()))

    with mock.patch("fast_trade.assetfeed._urlopen", side_effect=error):
        with pytest.raises(RuntimeError, match=message) as excinfo:
            AssetFeedClient(api_key="test-key").mentions("BTC", days=30)

    assert "server wording" not in str(excinfo.value)
    assert "test-key" not in str(excinfo.value)
    assert excinfo.value.__suppress_context__


def test_a_longer_window_is_passed_on_to_the_api():
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        return FakeResponse(chart_body([]))

    with mock.patch("fast_trade.assetfeed._urlopen", side_effect=fake_urlopen):
        AssetFeedClient(api_key="test-key").mentions("BTC", days=365)

    assert captured["url"].endswith("&days=365")


def test_a_window_the_api_does_not_have_is_refused_before_any_request():
    with mock.patch("fast_trade.assetfeed._urlopen") as urlopen:
        with pytest.raises(ValueError, match="days must be one of 3, 7, 14, 30, 90, 180, 365"):
            AssetFeedClient(api_key="test-key").mentions("BTC", days=60)

    urlopen.assert_not_called()
