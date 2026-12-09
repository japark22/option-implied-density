"""Command line:  rnd SPX   |   python -m rnd NVDA --expiry 2026-12-18 --above 150

    rnd SPX                      S&P 500, the expiry closest to 30 days out
    rnd SPX --days 7             about a week out
    rnd QQQ --expiry 2026-12-18  a specific expiry
    rnd SPX --below 6500 --above 7500 --between 7000 7400
    rnd SPX --plot spx.png       save the chart
    rnd SPX --list               list the expiries Yahoo shows
    rnd SPX --json               machine-readable output
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from .chain import InsufficientData
from .market import DEFAULT_MOVES, expiries, implied


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="rnd", description="The probability distribution a ticker's option prices imply, with error bars.")
    ap.add_argument("ticker", nargs="?", default="SPX",
                    help="SPX, NDX, RUT, XSP (European index options) or any optionable stock/ETF")
    ap.add_argument("--expiry", help="expiration date, YYYY-MM-DD")
    ap.add_argument("--days", type=float, default=30.0,
                    help="without --expiry: use the expiry closest to this many days ahead (default 30)")
    ap.add_argument("--below", type=float, action="append", default=[], metavar="X",
                    help="probability of finishing below X (repeatable)")
    ap.add_argument("--above", type=float, action="append", default=[], metavar="X",
                    help="probability of finishing above X (repeatable)")
    ap.add_argument("--between", type=float, nargs=2, action="append", default=[], metavar=("A", "B"),
                    help="probability of finishing between A and B (repeatable)")
    ap.add_argument("--moves", type=float, nargs="+", default=list(DEFAULT_MOVES), metavar="PCT",
                    help="percentage moves for the table (default: -10 -5 -2 2 5 10)")
    ap.add_argument("--plot", metavar="FILE", help="save the chart to FILE (png)")
    ap.add_argument("--boot", type=int, default=60, help="bootstrap draws behind the band (default 60)")
    ap.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 8),
                    help="worker processes for the bootstrap (default: CPU cores, at most 8)")
    ap.add_argument("--list", action="store_true", help="list expiries and exit")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    return ap


def main(argv=None, yf=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        if a.list:
            print("\n".join(str(e) for e in expiries(a.ticker, yf=yf)))
            return 0
        print(f"rnd: reading {a.ticker.upper()} options from Yahoo Finance, then fitting "
              f"({a.boot} bootstrap draws on {a.jobs} core{'s' if a.jobs != 1 else ''}; "
              "--boot 20 is quicker)...", file=sys.stderr)
        t0 = time.perf_counter()
        d = implied(a.ticker, expiry=a.expiry, days=a.days, n_boot=a.boot, yf=yf, n_jobs=a.jobs)
    except (InsufficientData, ValueError, RuntimeError) as e:
        print(f"rnd: {e}", file=sys.stderr)
        return 1
    t1 = time.perf_counter()
    extra = ([(f"below {x:,.2f}", d.prob_below(x)) for x in a.below]
             + [(f"above {x:,.2f}", d.prob_above(x)) for x in a.above]
             + [(f"between {lo:,.2f} and {hi:,.2f}", d.prob_between(lo, hi)) for lo, hi in a.between])
    if a.json:
        out = d.summary()
        out["table"] = d.table(a.moves).to_dict(orient="records")
        out["asked"] = [dict(event=label, prob=e.p, lo=e.lo, hi=e.hi) for label, e in extra]
        print(json.dumps(out, indent=1))
    else:
        print(d.report(a.moves, extra))
    t2 = time.perf_counter()
    if a.plot:
        d.plot(a.plot)
        print(f"chart saved to {a.plot}", file=sys.stderr)
    print(f"rnd: download {d.seconds['download']:.1f}s, fit {d.seconds['fit']:.1f}s, "
          f"report {t2 - t1:.1f}s, chart {time.perf_counter() - t2:.1f}s, "
          f"total {time.perf_counter() - t0:.1f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
