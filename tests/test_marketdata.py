"""Offline tests for the Market Data client and parser (fixtures use the documented field names)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rnd.io import marketdata as md
from rnd.io.cboe import asof_time, chain_from_table
from rnd.synthetic import Lognormal, quote_chain

ET = "America/New_York"


def _md_payload(F=6700.0, asof="2026-10-08 16:14:59", expiries=(("261009", 23.75), ("261016", 191.75))):
    """A chain response as documented: parallel arrays, unix seconds, OCC symbols."""
    up = int(pd.Timestamp(asof, tz=ET).timestamp())
    cols = {k: [] for k in ("optionSymbol", "underlying", "expiration", "side", "strike", "bid", "ask",
                            "bidSize", "askSize", "mid", "last", "volume", "openInterest",
                            "underlyingPrice", "iv", "updated")}
    for ymd, hours in expiries:
        T = hours / (24 * 365)
        ch = quote_chain(Lognormal(F, 0.15, T), np.arange(6400, 7000, 10.0), T, rel_spread=0.02, seed=1)
        exp_ts = int(pd.Timestamp("20" + ymd + " 16:00", tz=ET).timestamp())
        for i, k in enumerate(ch.strikes):
            for cp, b, a in (("C", ch.call_bid[i], ch.call_ask[i]), ("P", ch.put_bid[i], ch.put_ask[i])):
                cols["optionSymbol"].append(f"SPXW{ymd}{cp}{int(k * 1000):08d}")
                cols["underlying"].append("SPX")
                cols["expiration"].append(exp_ts)
                cols["side"].append("call" if cp == "C" else "put")
                cols["strike"].append(float(k))
                cols["bid"].append(float(b))
                cols["ask"].append(float(a))
                cols["bidSize"].append(10)
                cols["askSize"].append(10)
                cols["mid"].append(float((a + b) / 2))
                cols["last"].append(None)
                cols["volume"].append(0)
                cols["openInterest"].append(100)
                cols["underlyingPrice"].append(F)
                cols["iv"].append(0.15)
                cols["updated"].append(up - (i % 7) * 60)     # older quotes on some strikes
    return {"s": "ok", **cols}


def test_parse_matches_cboe_layout_and_asof_is_newest_update():
    df, meta = md.parse_chain(_md_payload())
    assert {"root", "expiry", "cp", "strike", "bid", "ask", "last_trade_time"} <= set(df.columns)
    assert set(df["root"]) == {"SPXW"} and meta["source"] == "marketdata" and meta["underlying_price"] == 6700.0
    asof = asof_time(df, pd.Timestamp("2026-10-08 22:00", tz="UTC"))
    assert asof == pd.Timestamp("2026-10-08 16:14:59", tz=ET)        # ET wall time from unix seconds
    ch = chain_from_table(df, "2026-10-09", asof)
    assert len(ch.strikes) == 60 and abs(ch.T * 365 * 24 - (23.75 + 1 / 3600)) < 1e-6


def test_merge_concatenates_and_drops_no_data():
    a, b = _md_payload(expiries=(("261009", 23.75),)), _md_payload(expiries=(("261016", 191.75),))
    m = md.merge([a, {"s": "no_data"}, b])
    assert len(m["optionSymbol"]) == len(a["optionSymbol"]) + len(b["optionSymbol"]) == len(m["bid"])


class _Resp:
    def __init__(self, code, body=None):
        self.status_code, self._body, self.text = code, body, json.dumps(body or {})

    def json(self):
        return self._body


class _Session:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, dict(params), dict(headers)))
        return self.responses.pop(0)


def test_fetch_sends_bearer_token_waits_once_on_ip_lock_and_raises_on_plan_errors():
    slept = []
    s = _Session(_Resp(403), _Resp(200, {"s": "ok", "optionSymbol": []}))
    md.fetch("/options/chain/SPX/", {"expiration": "2026-10-09"}, token="T", session=s, sleep=slept.append)
    assert slept == [305] and s.calls[0][2]["Authorization"] == "Bearer T"
    assert s.calls[0][1]["dateformat"] == "unix"
    with pytest.raises(md.MarketDataError, match="HTTP 401"):
        md.fetch("/x/", {}, token="T", session=_Session(_Resp(401, {"s": "error"})), sleep=slept.append)
    with pytest.raises(md.MarketDataError, match="not set"):
        md.fetch("/x/", {}, token="", session=_Session())


def test_cached_mode_falls_back_to_delayed_on_cache_miss():
    s = _Session(_Resp(204), _Resp(203, {"s": "ok", "optionSymbol": ["SPXW261009C06700000"]}))
    body = md.chain("SPX", "2026-10-09", strike_limit=200, mode="cached", token="T", session=s)
    assert body["optionSymbol"] and [c[1]["mode"] for c in s.calls] == ["cached", "delayed"]
    assert s.calls[1][1]["strikeLimit"] == 200 and s.calls[1][1]["expiration"] == "2026-10-09"


def test_live_fit_runs_on_a_marketdata_payload(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("live_fit_md", root / "scripts" / "live_fit.py")
    live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    monkeypatch.setattr(live, "OUT", tmp_path / "live")
    p = _md_payload()
    p["fetched_utc"] = "2026-10-08T21:30:00+00:00"
    f = tmp_path / "md.json"
    f.write_text(json.dumps(p))
    monkeypatch.setattr(sys, "argv", ["live_fit.py", "--file", str(f), "--boot", "3"])
    live.main()
    h = pd.read_csv(tmp_path / "live" / "history.csv")
    assert set(h["label"]) == {"front", "week"} and (h["asof_et"] == "2026-10-08 16:14:59").all()
    picked = live.candidate_expiries([pd.Timestamp(d).date() for d in ("2026-10-08", "2026-10-09", "2026-10-16")],
                                     pd.Timestamp("2026-10-08 16:14:59", tz=ET))
    assert [str(d) for d in picked] == ["2026-10-09", "2026-10-16"]
