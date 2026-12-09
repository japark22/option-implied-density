"""Offline tests for the one-call interface (rnd.implied) and the command line.

A stand-in for yfinance serves chains quoted from a lognormal whose probabilities
are known, so the answers can be checked rather than merely produced.
"""
import json
from collections import namedtuple

import numpy as np
import pandas as pd
import pytest

import rnd
from rnd.__main__ import main
from rnd.chain import InsufficientData
from rnd.io import yahoo
from rnd.io.cboe import settlement_time
from rnd.market import choose_expiry, resolve
from rnd.synthetic import Lognormal, quote_chain

ET = "America/New_York"
Chain = namedtuple("Chain", "calls puts underlying")
LAST = pd.Timestamp("2026-10-08 15:44:59", tz=ET)            # newest trade in every fake chain
FRESH = "2026-10-08T20:00:00+00:00"                          # fetched 16:00 ET, 15 minutes later
EXPIRIES = ("2026-10-09", "2026-10-16", "2026-11-06")


class FakeTicker:
    def __init__(self, F, sigma, strikes, roots, expiries=EXPIRIES):
        self.F, self.sigma, self.strikes, self.roots = F, sigma, strikes, roots
        self.options, self.requested = tuple(expiries), []

    def T(self, date):
        return (pd.Timestamp(f"{date} 16:00", tz=ET) - LAST).total_seconds() / (365 * 24 * 3600)

    def option_chain(self, date):
        self.requested.append(date)
        ch = quote_chain(Lognormal(self.F, self.sigma, self.T(date)), self.strikes, self.T(date),
                         rel_spread=0.02, seed=1)
        ymd = pd.Timestamp(date).strftime("%y%m%d")
        out = {}
        for cp, bid, ask in (("C", ch.call_bid, ch.call_ask), ("P", ch.put_bid, ch.put_ask)):
            frames = []
            for root, step in self.roots:                     # step > 1 thins a secondary root
                k = ch.strikes[::step]
                frames.append(pd.DataFrame({
                    "contractSymbol": [f"{root}{ymd}{cp}{int(x * 1000):08d}" for x in k],
                    "lastTradeDate": [LAST.tz_convert("UTC") - pd.Timedelta(minutes=i % 5) for i in range(len(k))],
                    "strike": k, "lastPrice": ask[::step], "bid": bid[::step], "ask": ask[::step],
                    "volume": np.nan, "openInterest": 10, "impliedVolatility": self.sigma}))
            out[cp] = pd.concat(frames, ignore_index=True)
        return Chain(out["C"], out["P"], {"regularMarketPrice": self.F})


class FakeYF:
    def __init__(self, **tickers):
        self.tickers = tickers

    def Ticker(self, sym):
        return self.tickers[sym]


def spx_feed(roots=(("SPXW", 1),)):
    return FakeTicker(6700.0, 0.15, np.arange(5800, 7600, 10.0), roots)


def payload_for(feed, ticker="^SPX", expiry="2026-11-06", fetched=FRESH):
    p = yahoo.fetch_chain([expiry], ticker=ticker, yf=FakeYF(**{ticker: feed}))
    p["fetched_utc"] = fetched
    return p


def test_probabilities_match_the_known_answer():
    feed = spx_feed()
    d = rnd.implied("SPX", payload=payload_for(feed), n_boot=20)
    truth = Lognormal(6700.0, 0.15, feed.T("2026-11-06"))
    assert d.european and d.root == "SPXW" and d.warnings == [] and d.notes == []
    assert d.expiry == pd.Timestamp("2026-11-06 16:00", tz=ET)
    assert abs(d.forward - 6700.0) < 1.0 and d.spot == 6700.0
    for x in (6300.0, 6500.0, 6700.0):
        e = d.prob_below(x)
        assert e.lo <= e.p <= e.hi
        assert abs(e.p - float(truth.cdf(x))) < 0.01
    e = d.prob_between(6600.0, 6900.0)
    assert abs(e.p - float(truth.cdf(6900.0) - truth.cdf(6600.0))) < 0.01
    assert abs(d.prob_above(6900.0).p + d.prob_below(6900.0).p - 1.0) < 1e-3
    lo, hi = d.interval(0.90)
    assert lo < d.quantile(0.5) < hi
    assert abs(float(truth.cdf(lo)) - 0.05) < 0.01 and abs(float(truth.cdf(hi)) - 0.95) < 0.01


def test_table_and_report_are_built_from_the_same_estimates():
    d = rnd.implied("SPX", payload=payload_for(spx_feed()), n_boot=10)
    t = d.table()
    assert list(t["move_pct"]) == [-10, -5, -2, 2, 5, 10]
    assert list(t["event"]) == ["below"] * 3 + ["above"] * 3
    assert t["prob"].iloc[0] < t["prob"].iloc[1] < t["prob"].iloc[2]      # bigger falls are rarer
    assert np.allclose(t["level"], 6700.0 * (1 + t["move_pct"] / 100))
    text = d.report(extra=[("below 6,500.00", d.prob_below(6500.0))])
    assert "S&P 500 (SPXW)" in text and "below 6,500.00" in text
    assert "not a forecast" in text and "warning" not in text and "note:" not in text
    s = d.summary()
    json.dumps(s)
    assert s["model"] in ("svi", "spline") and s["n_quotes"] > 50 and s["hard_arbitrage"] == 0


def test_download_asks_only_for_the_expiry_it_needs():
    feed = spx_feed()
    now = pd.Timestamp("2026-10-08 19:50", tz="UTC")
    d = rnd.implied("SPX", days=7, n_boot=3, yf=FakeYF(**{"^SPX": feed}), now=now)
    assert feed.requested == ["2026-10-16"]
    assert d.expiry.date() == pd.Timestamp("2026-10-16").date()
    assert rnd.expiries("spx", yf=FakeYF(**{"^SPX": feed}))[0] == pd.Timestamp("2026-10-09").date()


def test_expiry_choice():
    now = pd.Timestamp("2026-10-09 19:45", tz="UTC")          # 15:45 ET on an expiry day
    listed = [pd.Timestamp(e).date() for e in EXPIRIES]
    assert choose_expiry(listed, now, days=0) == listed[1]    # today's settles in 15 minutes: skipped
    assert choose_expiry(listed, now, days=30) == listed[2]
    assert choose_expiry(listed, now, expiry="2026-10-16") == listed[1]
    with pytest.raises(ValueError, match="nearest listed: 2026-10-16"):
        choose_expiry(listed, now, expiry="2026-10-17")
    with pytest.raises(InsufficientData):
        choose_expiry(listed[:1], now)


def test_pm_settled_root_is_preferred_and_am_roots_settle_at_the_open():
    feed = spx_feed(roots=(("SPX", 1), ("SPXW", 2)))          # the AM root even has more strikes
    d = rnd.implied("SPX", payload=payload_for(feed), n_boot=3)
    assert d.root == "SPXW"
    for root in ("SPX", "NDX", "RUT"):
        assert settlement_time("2026-12-18", root).strftime("%H:%M") == "09:30"
    for root in ("SPXW", "NDXP", "XSP", "NVDA"):
        assert settlement_time("2026-12-18", root).strftime("%H:%M") == "16:00"
    assert resolve("spx") == ("^SPX", "S&P 500", "SPXW", True)
    assert resolve("^NDX")[0] == "^NDX" and resolve("nvda") == ("NVDA", "NVDA", None, False)


def test_warnings_say_what_is_wrong():
    stock = FakeTicker(150.0, 0.45, np.arange(90, 230, 2.5), (("NVDA", 1),))
    d = rnd.implied("nvda", payload=payload_for(stock, ticker="NVDA"), n_boot=3)
    assert not d.european and d.name == "NVDA"
    assert len(d.warnings) == 1 and "American-style" in d.warnings[0]
    assert "warning: American-style" in d.report()

    # hours after the close is not a fault of the fit: it is a note, with the time it refers to
    stale = rnd.implied("SPX", payload=payload_for(spx_feed(), fetched="2026-10-09T08:00:00+00:00"), n_boot=3)
    assert stale.warnings == [] and len(stale.notes) == 1
    assert "hours old" in stale.notes[0] and "2026-10-08 15:44 ET" in stale.notes[0]
    assert "note: the newest trade" in stale.report() and "warning" not in stale.report()

    # quotes that contradict each other are a fault, and the fit says so
    crossed = payload_for(spx_feed())
    for c in crossed["contracts"]:
        if c["contractSymbol"][10] == "C" and 6500 <= c["strike"] <= 6900 and int(c["strike"]) % 20 == 0:
            c["bid"], c["ask"] = c["bid"] + 40.0, c["ask"] + 40.0      # stale calls from a higher market
    d = rnd.implied("SPX", payload=crossed, n_boot=3)
    assert any("executable arbitrage violations" in w for w in d.warnings)

    thin = FakeTicker(6700.0, 0.15, np.arange(6600, 6800, 25.0), (("SPXW", 1),))
    d = rnd.implied("SPX", payload=payload_for(thin), n_boot=3)
    assert any("usable quotes" in w for w in d.warnings)


def test_command_line(capsys, tmp_path):
    yf = FakeYF(**{"^SPX": spx_feed()})
    png = tmp_path / "spx.png"
    code = main(["SPX", "--expiry", "2026-11-06", "--below", "6500", "--between", "6600", "6900",
                 "--boot", "3", "--plot", str(png)], yf=yf)
    cap = capsys.readouterr()
    out = cap.out
    assert code == 0 and png.stat().st_size > 10_000
    assert cap.err.splitlines()[-1].startswith("rnd: download")
    assert "below 6,500.00" in out and "between 6,600.00 and 6,900.00" in out
    assert "implied range at expiry" in out

    assert main(["SPX", "--list"], yf=yf) == 0
    assert capsys.readouterr().out.split() == list(EXPIRIES)

    assert main(["SPX", "--expiry", "2026-11-06", "--boot", "3", "--json", "--above", "7000"], yf=yf) == 0
    j = json.loads(capsys.readouterr().out)
    assert j["root"] == "SPXW" and len(j["table"]) == 6 and j["asked"][0]["event"] == "above 7,000.00"

    assert main(["SPX", "--expiry", "2026-12-25", "--boot", "3"], yf=yf) == 1
    assert "no options expire on 2026-12-25" in capsys.readouterr().err


def test_readme_example_block_is_replaced_in_place():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "update_readme_example.py"
    spec = importlib.util.spec_from_file_location("update_readme_example", path)
    u = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(u)
    readme = f"intro\n{u.START}\nold\n{u.END}\nrest\n"
    once = u.render(readme, "first line\nsecond line\n")
    assert once == f"intro\n{u.START}\n```text\n$ rnd SPX\nfirst line\nsecond line\n```\n{u.END}\nrest\n"
    assert u.render(once, "first line\nsecond line\n") == once            # idempotent
    assert "first line" not in u.render(once, "later run\n")
    assert u.render(readme, "   \n") == readme and u.render("no markers", "x") == "no markers"
    real = (path.parents[1] / "README.md").read_text(encoding="utf-8")
    assert real.count(u.START) == 1 and real.index(u.START) < real.index(u.END)


def test_worker_processes_do_not_change_the_bootstrap():
    from rnd.bootstrap import bootstrap_rnd
    from rnd.io.cboe import asof_time, chain_from_table

    p = payload_for(spx_feed())
    df, _ = yahoo.parse_chain(p)
    chain = chain_from_table(df, "2026-11-06", asof_time(df, pd.Timestamp(p["fetched_utc"])))
    x = np.array([6300.0, 6700.0, 7000.0])
    one = bootstrap_rnd(chain, n_boot=4, method="spline", seed=3)
    two = bootstrap_rnd(chain, n_boot=4, method="spline", seed=3, n_jobs=2)
    assert len(one.reps) == len(two.reps) == 4 and one.n_failed == two.n_failed == 0
    for a, b in zip(one.reps, two.reps):
        assert np.array_equal(a.rnd.cdf(x), b.rnd.cdf(x))
