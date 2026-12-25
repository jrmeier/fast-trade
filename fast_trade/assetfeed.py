import datetime
import http.client
import json
import os
from typing import Any, Dict, List, Mapping, Optional
import urllib.error
import urllib.parse
import urllib.request

import polars as pl

from .utils import DATE_COL, ensure_date_column


Params = Mapping[str, Any]

MENTIONS_COL = "mentions"
DEFAULT_DAYS = 7
# The windows the API accepts; how far back a key can go depends on the key.
ALLOWED_DAYS = (3, 7, 14, 30, 90, 180, 365)
# A daily count outside 0..this is not believable and is left null.
MAX_DAILY_MENTIONS = 10**9


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so the X-Api-Token header is never sent to another URL."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _urlopen(request: urllib.request.Request, timeout: float):
    # A 3xx response surfaces as urllib.error.HTTPError instead of being followed.
    return urllib.request.build_opener(_NoRedirectHandler).open(request, timeout=timeout)


def _refusal(status: int, body: str) -> Optional[str]:
    """A plain explanation for the refusals a user can act on, ``None`` for any other error."""
    try:
        code = json.loads(body)["error"]["code"]
    except (ValueError, KeyError, TypeError):
        code = None
    if status == 401:
        return "the API key was not accepted. Check ASSETFEED_API_KEY."
    if code == "tier_restricted":
        return "this key does not include that many days, use 7 or fewer."
    if code in ("credits_exhausted", "insufficient_credits", "member_limit_reached"):
        return "this key has no requests left for now. Try again later or check the key in your AssetFeed account."
    if status == 429:
        return "too many requests with this key for now. Wait a while and try again."
    if status == 403:
        return "this key is not allowed to read this data. Check the key in your AssetFeed account."
    return None


def _check_api_key(api_key: str) -> None:
    # http.client echoes a bad header value in its error, so never pass one through.
    if any(not "!" <= char <= "~" for char in api_key):
        raise RuntimeError("AssetFeed API key contains whitespace or other invalid characters.")


class AssetFeedClient:
    """REST client for AssetFeed chart data (daily mentions, sentiment index, price)."""

    DEFAULT_BASE_URL = "https://api.assetfeed.com/api/v2/"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: int = 30,
    ) -> None:
        self.api_key = (api_key or os.getenv("ASSETFEED_API_KEY") or "").strip()
        self.base_url = base_url.rstrip("/") + "/"
        self.timeout = timeout

    def require_api_key(self) -> None:
        if self.api_key:
            return
        raise RuntimeError(
            "AssetFeed API key required. Set ASSETFEED_API_KEY, "
            "or pass api_key=... when creating AssetFeedClient."
        )

    def request(
        self,
        path: str,
        params: Optional[Params] = None,
        timeout: Optional[int] = None,
    ) -> Dict[str, Any]:
        self.require_api_key()
        _check_api_key(self.api_key)

        query = dict(params or {})
        url = urllib.parse.urljoin(self.base_url, path.lstrip("/"))
        if query:
            url = url + "?" + urllib.parse.urlencode(query)

        headers = {"Accept": "application/json", "X-Api-Token": self.api_key}
        req = urllib.request.Request(url, headers=headers)
        try:
            with _urlopen(req, timeout=timeout or self.timeout) as resp:
                payload = resp.read()
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except (OSError, http.client.HTTPException):
                body = exc.reason
            explanation = _refusal(exc.code, str(body))
            if explanation:
                raise RuntimeError(f"AssetFeed: {explanation} (HTTP {exc.code})") from None
            raise RuntimeError(
                f"AssetFeed request failed with HTTP {exc.code}: {body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"AssetFeed request failed for {url}: {exc.reason}"
            ) from exc
        except TimeoutError as exc:
            raise RuntimeError(
                f"AssetFeed request timed out for {url}"
            ) from exc
        except (OSError, http.client.HTTPException) as exc:
            # The connection dropped before or while the body was read.
            raise RuntimeError(
                f"AssetFeed request failed for {url}: {type(exc).__name__}: {exc}"
            ) from exc

        try:
            data = json.loads(payload.decode("utf-8"))
        except ValueError as exc:
            # Bad JSON, bad UTF-8 or an integer too long to parse.
            raise RuntimeError(
                f"AssetFeed response was not valid JSON for {url}: {getattr(exc, 'msg', exc)}"
            ) from exc
        if not isinstance(data, dict):
            raise RuntimeError(f"AssetFeed response for {url} was not a JSON object")
        if data.get("success") is False:
            error = data.get("error")
            error = error if isinstance(error, dict) else {}
            raise RuntimeError(
                f"AssetFeed request failed for {url}: "
                f"{error.get('code', 'error')}: {error.get('message', 'no message')}"
            )
        return data

    def chart_data(
        self,
        asset_class: str,
        identifier: str,
        kind: str,
        days: Optional[int] = DEFAULT_DAYS,
    ) -> Dict[str, Any]:
        """Return the ``data`` object of ``GET get_chart_data`` (series, unit, days, ...)."""
        if days is not None and days not in ALLOWED_DAYS:
            allowed = ", ".join(str(value) for value in ALLOWED_DAYS)
            raise ValueError(f"AssetFeed: days must be one of {allowed}")
        params: Dict[str, Any] = {
            "class": asset_class,
            "identifier": identifier,
            "kind": kind,
        }
        if days is not None:
            params["days"] = days
        data = self.request("get_chart_data", params).get("data")
        if not isinstance(data, dict):
            raise RuntimeError("AssetFeed response had no data object")
        return data

    def mentions(
        self,
        identifier: str,
        asset_class: str = "crypto",
        days: int = DEFAULT_DAYS,
    ) -> pl.DataFrame:
        """Daily mentions of an asset as a frame with a ``date`` (pl.Date) and ``mentions`` column."""
        data = self.chart_data(asset_class, identifier, "mentions", days)
        return _mentions_frame(data.get("series"))


def _utc_today() -> datetime.date:
    return datetime.datetime.now(datetime.timezone.utc).date()


def _mentions_frame(series: Any) -> pl.DataFrame:
    if not isinstance(series, list):
        raise RuntimeError("AssetFeed response had no mentions series")

    dates: List[str] = []
    values: List[Optional[float]] = []
    for row in series:
        if not isinstance(row, dict) or not isinstance(row.get("date"), str):
            raise RuntimeError("AssetFeed mentions series has a malformed row")
        value = row.get("value")
        dates.append(row["date"])
        # type() leaves out booleans; the range check also rejects NaN and infinity.
        usable = type(value) in (int, float) and 0 <= value <= MAX_DAILY_MENTIONS
        values.append(float(value) if usable else None)

    return pl.DataFrame(
        {DATE_COL: dates, MENTIONS_COL: values},
        schema={DATE_COL: pl.String, MENTIONS_COL: pl.Float64},
    ).with_columns(pl.col(DATE_COL).str.to_date("%Y-%m-%d"))


def add_mentions_column(
    df: pl.DataFrame,
    identifier: str,
    asset_class: str = "crypto",
    days: int = DEFAULT_DAYS,
    lag_days: int = 0,
    include_today: bool = False,
    column: str = MENTIONS_COL,
    client: Optional[AssetFeedClient] = None,
) -> pl.DataFrame:
    """Add the daily AssetFeed mention count of a coin to ``df`` as a column.

    The count is daily (UTC), so every bar of a day carries that day's value
    and the column can be used in ``enter``/``exit`` rules like any other
    column. Bars on days the series does not cover (older than ``days``) are
    null and never produce a signal.

    Data can run late (with a free key the newest day can be the day before
    yesterday), and bars after the last day returned are null. If the series
    includes the current UTC day, that point is still being counted and is
    dropped by default; ``include_today=True`` keeps it.

    The count of a day is only complete once the day is over. On intraday bars
    ``lag_days=0`` lets early bars see the whole day's count, so use
    ``lag_days=1`` to give each bar the previous day's count instead.

    Parameters
    ----------
    df: DataFrame with a ``date`` column (UTC)
    identifier: asset identifier AssetFeed knows, e.g. ``"BTC"``
    asset_class: AssetFeed asset class, ``"crypto"`` by default
    days: window to fetch, 7 by default (all a free key gives). With a key that
        includes a longer history pass 14, 30, 90, 180 or 365
    lag_days: shift the counts this many days forward before joining
    include_today: keep the incomplete count of the current UTC day (dropped by default)
    column: name of the new column
    client: optional AssetFeedClient, built from ``ASSETFEED_API_KEY`` when omitted

    Returns
    -------
    df, the same frame with a Float64 ``column`` added
    """
    if lag_days < 0:
        raise ValueError("lag_days must be 0 or greater, a negative lag would look ahead")

    client = client or AssetFeedClient()
    daily = client.mentions(identifier, asset_class=asset_class, days=days)
    if not include_today:
        daily = daily.filter(pl.col(DATE_COL) < _utc_today())
    daily = daily.with_columns(
        (pl.col(DATE_COL) + pl.duration(days=lag_days)).alias("_mentions_day")
    ).select("_mentions_day", pl.col(MENTIONS_COL).alias(column))

    df = ensure_date_column(df).drop(column, strict=False)
    return (
        df.with_columns(pl.col(DATE_COL).dt.date().alias("_mentions_day"))
        .join(daily.unique("_mentions_day"), on="_mentions_day", how="left")
        .drop("_mentions_day")
        .sort(DATE_COL)
    )
