"""Client and parser for Market Data's option-chain API (https://api.marketdata.app).

An optional, licensed alternative to ``rnd.io.yahoo``: Market Data sells OPRA
quotes (15-minute delayed on its Starter plan) through a documented REST API.
``scripts/live_fit.py`` uses it instead of Yahoo when ``MARKETDATA_TOKEN`` is set.

Endpoints used (docs: https://www.marketdata.app/docs/api/options/chain/):

    GET /v1/options/expirations/{underlying}/     list of expiration dates
    GET /v1/options/chain/{underlying}/           one row per contract, as parallel arrays

Authentication is the header ``Authorization: Bearer <token>``. Responses
carry ``"s": "ok"`` (or ``"no_data"``) and parallel arrays such as
``optionSymbol``, ``strike``, ``side``, ``bid``, ``ask``, ``bidSize``,
``askSize``, ``last``, ``volume``, ``openInterest``, ``iv`` and ``updated``.
With ``dateformat=unix`` every time is a unix timestamp in seconds.

Credits: delayed and live quotes cost one credit per contract returned, so a
request is narrowed to one expiration and ``strikeLimit`` strikes around the
money. ``mode=cached`` costs one credit per request; a cache miss returns 204
and is retried in ``mode=delayed``.

The account may be used from one IP address at a time; a request from a new
address can be refused with 403 for five minutes. ``fetch`` waits once and
retries, which covers a GitHub runner that starts while another job's address
is still registered.

``parse_chain`` returns the same long table as ``rnd.io.cboe.parse_cboe_delayed``,
so ``chain_from_table`` and ``asof_time`` work unchanged. The per-contract
``updated`` time (when Market Data last saw the quote) fills ``last_trade_time``,
so the snapshot's as-of time is the newest quote update it contains.
"""
from __future__ import annotations

import os
import time
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd

from .cboe import ET, parse_symbol

BASE_URL = os.environ.get("MARKETDATA_BASE_URL", "https://api.marketdata.app/v1")
FIELDS = {"bid": "bid", "ask": "ask", "bidSize": "bid_size", "askSize": "ask_size", "iv": "iv",
          "openInterest": "open_interest", "volume": "volume", "last": "last_trade_price"}


class MarketDataError(RuntimeError):
    """A request failed in a way a retry will not fix (bad token, plan, credits, parameters)."""


class CacheMiss(Exception):
    """mode=cached had nothing recent enough (HTTP 204, no credits charged)."""


def _token(token: Optional[str]) -> str:
    t = token or os.environ.get("MARKETDATA_TOKEN", "")
    if not t:
        raise MarketDataError("MARKETDATA_TOKEN is not set")
    return t


def fetch(path: str, params: dict, token: Optional[str] = None, session=None, timeout: float = 60,
          retries: int = 3, ip_wait_s: float = 305, sleep: Callable[[float], None] = time.sleep) -> dict:
    """GET ``BASE_URL + path`` and return the JSON body.

    200 and 203 (served from cache) are success. 204 raises ``CacheMiss``.
    403 (account in use from another IP) waits ``ip_wait_s`` once and retries.
    5xx and network errors back off and retry. 400/401/402/404/429 raise
    ``MarketDataError`` with the response text.
    """
    if session is None:
        import requests
        session = requests.Session()
    headers = {"Authorization": f"Bearer {_token(token)}", "Accept": "application/json"}
    params = {"dateformat": "unix", **params}
    waited_for_ip = False
    for attempt in range(retries + 1):
        try:
            r = session.get(BASE_URL + path, params=params, headers=headers, timeout=timeout)
        except Exception as e:  # noqa: BLE001 - network errors are retried
            if attempt == retries:
                raise MarketDataError(f"network error: {type(e).__name__}: {e}") from e
            sleep(2 ** attempt)
            continue
        code = r.status_code
        if code in (200, 203):
            body = r.json()
            if body.get("s") not in ("ok", "no_data"):
                raise MarketDataError(f"unexpected status field: {str(body)[:300]}")
            return body
        if code == 204:
            raise CacheMiss(path)
        if code == 403 and not waited_for_ip:
            waited_for_ip = True
            sleep(ip_wait_s)
            continue
        if code >= 500 and attempt < retries:
            sleep(2 ** attempt)
            continue
        raise MarketDataError(f"HTTP {code} for {path}: {r.text[:300]}")
    raise MarketDataError(f"gave up on {path}")


def expirations(underlying: str = "SPX", **kw) -> list:
    """Expiration dates listed for ``underlying`` (datetime.date, ascending)."""
    body = fetch(f"/options/expirations/{underlying}/", {}, **kw)
    out = []
    for v in body.get("expirations", []) or []:
        ts = pd.to_datetime(v, unit="s", utc=True).tz_convert(ET) if isinstance(v, (int, float)) \
            else pd.Timestamp(v)
        out.append(ts.date())
    return sorted(set(out))


def chain(underlying: str, expiration, strike_limit: Optional[int] = None, mode: str = "delayed",
          maxage: str = "20min", **kw) -> dict:
    """One expiration's chain. ``mode="cached"`` falls back to ``"delayed"`` on a cache miss or 402."""
    params = {"expiration": pd.Timestamp(expiration).strftime("%Y-%m-%d")}
    if strike_limit:
        params["strikeLimit"] = int(strike_limit)
    if mode == "cached":
        try:
            return fetch(f"/options/chain/{underlying}/", {**params, "mode": "cached", "maxage": maxage}, **kw)
        except CacheMiss:
            mode = "delayed"
        except MarketDataError as e:
            if "HTTP 402" not in str(e):
                raise
            mode = "delayed"
    return fetch(f"/options/chain/{underlying}/", {**params, "mode": mode}, **kw)


def merge(payloads: Iterable[dict]) -> dict:
    """Concatenate several chain responses (parallel arrays) into one."""
    out: dict = {"s": "ok"}
    for p in payloads:
        if p.get("s") != "ok":
            continue
        n = len(p.get("optionSymbol", []))
        for k, v in p.items():
            if isinstance(v, list) and len(v) == n:
                out.setdefault(k, []).extend(v)
    return out


def parse_chain(payload: dict) -> tuple[pd.DataFrame, dict]:
    """Return (long options table in the ``parse_cboe_delayed`` layout, metadata)."""
    syms = payload.get("optionSymbol") or []
    rows = []
    for i, s in enumerate(syms):
        p = parse_symbol(str(s))
        if p is None:
            continue
        for src, dst in FIELDS.items():
            col = payload.get(src)
            v = col[i] if isinstance(col, list) and i < len(col) else None
            p[dst] = float(v) if v is not None and v != "" else np.nan
        up = payload.get("updated")
        u = up[i] if isinstance(up, list) and i < len(up) else None
        p["last_trade_time"] = (pd.Timestamp(int(u), unit="s", tz="UTC").tz_convert(ET)
                                .strftime("%Y-%m-%dT%H:%M:%S") if u else None)
        rows.append(p)
    df = pd.DataFrame(rows)
    under = [x for x in (payload.get("underlyingPrice") or []) if x is not None]
    meta = {"source": "marketdata", "n_contracts": len(syms),
            "underlying_price": float(np.median(under)) if under else np.nan}
    return df, meta


def fetch_spx_chain(expiries: Iterable, strike_limit: int = 200, mode: Optional[str] = None,
                    underlying: str = "SPX", **kw) -> dict:
    """Merged chain for the given expiration dates (each narrowed to ``strike_limit`` strikes)."""
    mode = mode or os.environ.get("MARKETDATA_MODE", "delayed")
    return merge(chain(underlying, e, strike_limit=strike_limit, mode=mode, **kw) for e in expiries)
