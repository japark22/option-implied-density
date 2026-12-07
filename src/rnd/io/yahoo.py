"""SPX option chains from Yahoo Finance (through the ``yfinance`` package).

Why this exists: Cboe's public delayed-quote JSON, the original source, began
answering automated requests with HTTP 403 on 2026-11-20. Yahoo Finance shows
the same OPRA quotes, delayed about 15 minutes, and ``yfinance`` reads them
without an account. It is an unofficial interface, so it can change or be
blocked without notice; callers log a failure and skip the run.

``Ticker("^SPX").options`` lists expiration dates; ``option_chain(date)``
returns calls and puts with ``contractSymbol`` (OCC style, ``SPXW...`` for
PM-settled weeklies and dailies, ``SPX...`` for the AM-settled monthly),
``lastTradeDate`` (UTC), ``strike``, ``bid``, ``ask``, ``volume``,
``openInterest``, ``impliedVolatility`` and ``lastPrice``.

``fetch_chain`` stores those rows in a plain JSON payload (so a run can be
replayed with ``--file``); ``parse_chain`` turns it into the same long table
as ``rnd.io.cboe.parse_cboe_delayed``. ``last_trade_time`` is the contract's
last trade in ET, so ``asof_time`` (newest trade, capped at fetch time) means
exactly what it meant for the Cboe feed.
"""
from __future__ import annotations

from typing import Callable, Iterable, Optional, Union

import numpy as np
import pandas as pd

from .cboe import ET, parse_symbol

TICKER = "^SPX"
COLUMNS = ["contractSymbol", "lastTradeDate", "strike", "bid", "ask", "volume", "openInterest",
           "impliedVolatility", "lastPrice"]


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f


def listed_expiries(ticker: str = TICKER, yf=None) -> list:
    """Expiration dates Yahoo lists for ``ticker`` (datetime.date, ascending)."""
    if yf is None:
        import yfinance as yf
    return sorted(pd.Timestamp(d).date() for d in yf.Ticker(ticker).options)


def fetch_chain(select: Union[Iterable, Callable[[list], Iterable]], ticker: str = TICKER, yf=None) -> dict:
    """Download the chains for the chosen expiries.

    ``select`` is either a list of dates or a function from the listed dates to
    the ones to download (each expiry is one request).
    """
    if yf is None:
        import yfinance as yf
    t = yf.Ticker(ticker)
    listed = sorted(pd.Timestamp(d).date() for d in t.options)
    picks = sorted(set(select(listed) if callable(select) else (pd.Timestamp(e).date() for e in select)))
    contracts, underlying = [], {}
    for e in picks:
        oc = t.option_chain(e.strftime("%Y-%m-%d"))
        underlying = dict(oc.underlying or {}) or underlying
        for df in (oc.calls, oc.puts):
            if df is None or df.empty:
                continue
            d = df.reindex(columns=COLUMNS)
            for r in d.itertuples(index=False):
                ltd = pd.Timestamp(r.lastTradeDate) if pd.notna(r.lastTradeDate) else None
                contracts.append(dict(
                    contractSymbol=str(r.contractSymbol),
                    lastTradeDate=int(ltd.timestamp()) if ltd is not None else None,
                    strike=_num(r.strike), bid=_num(r.bid), ask=_num(r.ask), volume=_num(r.volume),
                    openInterest=_num(r.openInterest), impliedVolatility=_num(r.impliedVolatility),
                    lastPrice=_num(r.lastPrice)))
    keep = ("regularMarketPrice", "regularMarketTime", "symbol")
    return {"source": "yahoo", "ticker": ticker, "fetched_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "expiries": [str(e) for e in picks], "underlying": {k: underlying.get(k) for k in keep},
            "contracts": contracts}


def parse_chain(payload: dict) -> tuple[pd.DataFrame, dict]:
    """Return (long options table in the ``parse_cboe_delayed`` layout, metadata)."""
    rows = []
    for c in payload.get("contracts", []) or []:
        p = parse_symbol(str(c.get("contractSymbol", "")))
        if p is None:
            continue
        for src, dst in (("bid", "bid"), ("ask", "ask"), ("impliedVolatility", "iv"),
                         ("openInterest", "open_interest"), ("volume", "volume"), ("lastPrice", "last_trade_price")):
            v = c.get(src)
            p[dst] = float(v) if v is not None else np.nan
        p["bid_size"] = p["ask_size"] = np.nan        # Yahoo does not publish sizes
        t = c.get("lastTradeDate")
        p["last_trade_time"] = (pd.Timestamp(int(t), unit="s", tz="UTC").tz_convert(ET)
                                .strftime("%Y-%m-%dT%H:%M:%S") if t else None)
        rows.append(p)
    u = payload.get("underlying") or {}
    meta = {"source": "yahoo", "fetched_utc": payload.get("fetched_utc"),
            "underlying_price": u.get("regularMarketPrice"), "n_contracts": len(rows)}
    return pd.DataFrame(rows), meta
