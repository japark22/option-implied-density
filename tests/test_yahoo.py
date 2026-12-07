"""Offline tests for the Yahoo Finance chain reader (a stand-in for yfinance with its documented columns)."""
import importlib.util
import json
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd

from rnd.io import yahoo
from rnd.io.cboe import asof_time, chain_from_table
from rnd.synthetic import Lognormal, quote_chain

ET = "America/New_York"
Chain = namedtuple("Chain", "calls puts underlying")
LAST = pd.Timestamp("2026-10-08 16:14:59", tz=ET)


class FakeTicker:
    """Mimics yfinance.Ticker: ``options`` (YYYY-MM-DD strings) and ``option_chain(date)``."""
    def __init__(self, F=6700.0, hours={"2026-10-09": 23.75, "2026-10-16": 191.75, "2026-10-23": 359.75}):
        self.F, self.hours, self.requested = F, hours, []
        self.options = tuple(hours)

    def option_chain(self, date):
        self.requested.append(date)
        T = self.hours[date] / (24 * 365)
        ch = quote_chain(Lognormal(self.F, 0.15, T), np.arange(6400, 7000, 10.0), T, rel_spread=0.02, seed=1)
        ymd = pd.Timestamp(date).strftime("%y%m%d")
        out = {}
        for cp, bid, ask in (("C", ch.call_bid, ch.call_ask), ("P", ch.put_bid, ch.put_ask)):
            out[cp] = pd.DataFrame({
                "contractSymbol": [f"SPXW{ymd}{cp}{int(k * 1000):08d}" for k in ch.strikes],
                "lastTradeDate": [LAST.tz_convert("UTC") - pd.Timedelta(minutes=i % 5) for i in range(len(ch.strikes))],
                "strike": ch.strikes, "lastPrice": ask, "bid": bid, "ask": ask, "change": 0.0, "percentChange": 0.0,
                "volume": np.nan, "openInterest": 10, "impliedVolatility": 0.15, "inTheMoney": False,
                "contractSize": "REGULAR", "currency": "USD"})
        return Chain(out["C"], out["P"], {"regularMarketPrice": self.F, "regularMarketTime": 1791504000})


class FakeYF:
    def __init__(self):
        self.t = FakeTicker()

    def Ticker(self, sym):
        assert sym == "^SPX"
        return self.t


def test_fetch_only_requests_selected_expiries_and_parses_to_the_common_layout():
    yf = FakeYF()
    payload = yahoo.fetch_chain(lambda listed: listed[:2], yf=yf)
    assert yf.t.requested == ["2026-10-09", "2026-10-16"]
    json.dumps(payload)                                        # must be serialisable for --file replays
    df, meta = yahoo.parse_chain(payload)
    assert set(df["root"]) == {"SPXW"} and meta["underlying_price"] == 6700.0
    assert df["volume"].isna().all()                           # NaN volume survives as missing, not zero
    asof = asof_time(df, pd.Timestamp("2026-10-08 22:00", tz="UTC"))
    assert asof == LAST                                        # newest trade, read back in ET
    ch = chain_from_table(df, "2026-10-09", asof)
    assert len(ch.strikes) == 60


def test_live_fit_runs_on_a_yahoo_payload(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("live_fit_yh", root / "scripts" / "live_fit.py")
    live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    monkeypatch.setattr(live, "OUT", tmp_path / "live")
    payload = yahoo.fetch_chain(lambda listed: live.candidate_expiries(listed, LAST), yf=FakeYF())
    payload["fetched_utc"] = "2026-10-08T21:30:00+00:00"
    f = tmp_path / "yh.json"
    f.write_text(json.dumps(payload))
    monkeypatch.setattr(sys, "argv", ["live_fit.py", "--file", str(f), "--boot", "3"])
    live.main()
    h = pd.read_csv(tmp_path / "live" / "history.csv")
    assert set(h["label"]) == {"front", "week"} and (h["asof_et"] == "2026-10-08 16:14:59").all()
    assert (h["hard_arbitrage"] == 0).all()
