"""One call from a ticker to the distribution its options imply.

    import rnd
    d = rnd.implied("SPX", days=30)      # S&P 500, the expiry closest to 30 days out
    d.prob_below(6500)                   # Estimate(p=..., lo=..., hi=...)
    d.prob_between(7000, 7400)
    d.quantile(0.05)
    print(d.report())
    d.plot("spx.png")

Quotes come from Yahoo Finance through ``yfinance`` (about 15 minutes delayed, no
account). Everything after the download is the pipeline the rest of this package
tests against known answers: parity forward, two smile models fitted in half-spread
units, analytic density, and a band that combines bid-ask noise with model choice.

What the numbers are, and are not
---------------------------------
They are *risk-neutral* probabilities: the weights at which the option market trades
each outcome. They include a premium for bearing risk, so they overstate the chance
of a fall compared with what investors expect, and they are not a forecast.

The method assumes European exercise, which is true of index options (SPX, NDX, RUT,
XSP). Options on stocks and ETFs are American. Out-of-the-money American options are
rarely worth exercising early, so the result is usually close, but it is an
approximation and the object says so in ``warnings``. A large dividend before expiry
makes it worse.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import NamedTuple, Optional

import numpy as np
import pandas as pd

from .arbitrage import quote_arbitrage, summarize
from .bootstrap import TotalUncertainty, total_uncertainty
from .chain import InsufficientData, OptionChain
from .density import FitResult
from .io import yahoo
from .io.cboe import ET, asof_time, chain_from_table

# Index options are European. Value: (Yahoo ticker, display name, PM-settled root preferred when two exist).
INDEXES = {
    "SPX": ("^SPX", "S&P 500", "SPXW"),
    "NDX": ("^NDX", "Nasdaq-100", "NDXP"),
    "RUT": ("^RUT", "Russell 2000", "RUTW"),
    "XSP": ("^XSP", "Mini-SPX", "XSP"),
}
DEFAULT_MOVES = (-10, -5, -2, 2, 5, 10)
STALE_MINUTES = 45          # delayed feed is ~15 minutes; older than this means the market was closed
MAX_HARD_ARBITRAGE = 5      # closing chains show 0 or 1; dozens mean the quotes are not one snapshot
MIN_QUOTES = 12
MAX_RMSE_HALFSPREADS = 2.0


class Estimate(NamedTuple):
    """A probability with the band from bid-ask noise and model choice (5th to 95th percentile)."""
    p: float
    lo: float
    hi: float


def resolve(ticker: str) -> tuple[str, str, Optional[str], bool]:
    """(Yahoo ticker, display name, preferred root, European exercise?) for a user-facing ticker."""
    t = ticker.strip().upper()
    key = t.lstrip("^")
    if key in INDEXES:
        yt, name, root = INDEXES[key]
        return yt, name, root, True
    return t, key, None, t.startswith("^")


def choose_expiry(listed, now: pd.Timestamp, expiry=None, days: float = 30.0):
    """The requested expiry, or the listed one closest to ``days`` ahead that has not settled."""
    listed = sorted(pd.Timestamp(e).date() for e in listed)
    if expiry is not None:
        want = pd.Timestamp(expiry).date()
        if want not in listed:
            near = ", ".join(str(e) for e in sorted(listed, key=lambda e: abs((e - want).days))[:4])
            raise ValueError(f"no options expire on {want}; nearest listed: {near}")
        return want
    cutoff = now.tz_convert(ET) + pd.Timedelta(minutes=30)
    live = [e for e in listed if pd.Timestamp(f"{e} 16:00").tz_localize(ET) > cutoff]
    if not live:
        raise InsufficientData("no unexpired options are listed")
    target = (now.tz_convert(ET) + pd.Timedelta(days=days)).date()
    return min(live, key=lambda e: (abs((e - target).days), e))


def expiries(ticker: str = "SPX", yf=None) -> list:
    """Expiration dates listed for ``ticker``."""
    return yahoo.listed_expiries(resolve(ticker)[0], yf=yf)


@dataclass
class Implied:
    """The fitted distribution for one ticker and expiry, with its uncertainty band."""
    ticker: str
    name: str
    root: str
    european: bool
    asof: pd.Timestamp
    fetched: pd.Timestamp
    spot: Optional[float]
    chain: OptionChain
    tu: TotalUncertainty
    base: FitResult
    warnings: list = field(default_factory=list)     # reasons to distrust this fit
    notes: list = field(default_factory=list)        # things to know that are not faults
    seconds: dict = field(default_factory=dict)      # wall time of the download and of the fit

    # ---- the distribution -------------------------------------------------
    @property
    def rnd(self):
        return self.base.rnd

    @property
    def forward(self) -> float:
        return float(self.base.fwd.F)

    @property
    def reference(self) -> float:
        """Spot if the feed gave one, otherwise the parity forward."""
        return float(self.spot) if self.spot else self.forward

    @property
    def expiry(self) -> pd.Timestamp:
        return self.chain.expiry

    @property
    def days(self) -> float:
        return float(self.chain.T * 365.0)

    def _estimate(self, fn) -> Estimate:
        p, lo, hi = self.tu.interval(fn)
        return Estimate(float(p), float(min(lo, p)), float(max(hi, p)))

    def prob_below(self, x: float) -> Estimate:
        return self._estimate(lambda r: r.prob_below(x))

    def prob_above(self, x: float) -> Estimate:
        return self._estimate(lambda r: r.prob_above(x))

    def prob_between(self, a: float, b: float) -> Estimate:
        a, b = sorted((a, b))
        return self._estimate(lambda r: r.prob_between(a, b))

    def quantile(self, p):
        q = self.rnd.quantile(np.atleast_1d(p))
        return float(q[0]) if np.ndim(p) == 0 else q

    def interval(self, level: float = 0.90) -> tuple[float, float]:
        """Central interval holding ``level`` of the probability."""
        a = (1.0 - level) / 2.0
        lo, hi = self.rnd.quantile([a, 1.0 - a])
        return float(lo), float(hi)

    def table(self, moves=DEFAULT_MOVES) -> pd.DataFrame:
        """Probability of finishing beyond each percentage move from the reference price."""
        rows = []
        for m in moves:
            x = self.reference * (1.0 + m / 100.0)
            e = self.prob_below(x) if m < 0 else self.prob_above(x)
            rows.append(dict(move_pct=float(m), event="below" if m < 0 else "above", level=x,
                             prob=e.p, lo=e.lo, hi=e.hi))
        return pd.DataFrame(rows)

    # ---- diagnostics ------------------------------------------------------
    def summary(self) -> dict:
        s = self.base.summary()
        arb = summarize(quote_arbitrage(self.chain, self.base.fwd))
        lo68, hi68 = self.interval(0.68)
        lo90, hi90 = self.interval(0.90)
        return dict(
            ticker=self.ticker, name=self.name, root=self.root, european=self.european,
            expiry=self.expiry.strftime("%Y-%m-%d %H:%M"), days_to_expiry=round(self.days, 3),
            asof_et=self.asof.strftime("%Y-%m-%d %H:%M:%S"), spot=self.spot, forward=self.forward,
            atm_iv=float(s["atm_iv"]), median=self.quantile(0.5),
            lo68=lo68, hi68=hi68, lo90=lo90, hi90=hi90,
            model=self.tu.best, models_in_band="+".join(self.tu.ensembles),
            rmse_halfspreads=float(s["rmse_halfspreads"]),
            frac_inside_spread=float(s["frac_inside_spread"]), n_quotes=int(s["n_quotes"]),
            hard_arbitrage=int(arb["n_hard"]), warnings=list(self.warnings), notes=list(self.notes))

    def report(self, moves=DEFAULT_MOVES, extra: Optional[list] = None) -> str:
        """Plain-text summary. ``extra`` is a list of (label, Estimate) rows to append."""
        s = self.summary()
        ref = self.reference

        def pct(x):
            return f"{(x / ref - 1.0) * 100:+.1f}%"

        L = [f"{self.name} ({self.root})  expiry {s['expiry']} ET  {self.days:.1f} days",
             f"quotes as of {s['asof_et']} ET",
             f"forward {self.forward:,.2f}   " + (f"spot {self.spot:,.2f}   " if self.spot else "")
             + f"at-the-money implied vol {s['atm_iv'] * 100:.1f}%",
             "",
             "implied range at expiry",
             f"  median            {s['median']:>12,.2f}",
             f"  68% of the weight {s['lo68']:>12,.2f} to {s['hi68']:,.2f}   ({pct(s['lo68'])} to {pct(s['hi68'])})",
             f"  90% of the weight {s['lo90']:>12,.2f} to {s['hi90']:,.2f}   ({pct(s['lo90'])} to {pct(s['hi90'])})",
             "",
             f"{'probability at expiry':<34}{'estimate':>9}   band"]
        rows = [(f"{r.event} {r.level:,.2f} ({r.move_pct:+.0f}%)", Estimate(r.prob, r.lo, r.hi))
                for r in self.table(moves).itertuples()]
        def num(v):                  # small probabilities need the second decimal
            return f"{v * 100:.2f}" if v < 0.01 else f"{v * 100:.1f}"

        for label, e in rows + list(extra or []):
            L.append(f"  {label:<32}{num(e.p):>8}%   {num(e.lo)} to {num(e.hi)}%")
        L += ["",
              f"fit: {s['model']}, pricing error {s['rmse_halfspreads']:.2f} half-spreads, "
              f"{s['frac_inside_spread'] * 100:.0f}% of {s['n_quotes']} quotes priced inside the bid-ask, "
              f"{s['hard_arbitrage']} executable arbitrage in the raw quotes"]
        L += [f"warning: {w}" for w in self.warnings]
        L += [f"note: {n}" for n in self.notes]
        L.append("Risk-neutral probabilities: what option prices imply, not a forecast. "
                 "The band covers bid-ask noise and the choice of smile model.")
        return "\n".join(L)

    def plot(self, path=None):
        """Density with its band, the 68% range shaded. Returns the matplotlib figure."""
        from .plotting import plot_implied
        return plot_implied(self, path)


def _pick_root(df: pd.DataFrame, expiry, preferred: Optional[str]) -> str:
    d = df[df["expiry"] == expiry]
    counts = d.groupby("root").size().sort_values(ascending=False)
    if counts.empty:
        raise InsufficientData(f"no contracts for expiry {expiry}")
    return preferred if preferred in counts.index else str(counts.index[0])


def implied(ticker: str = "SPX", expiry=None, days: float = 30.0, n_boot: int = 60, seed: int = 0,
            payload: Optional[dict] = None, yf=None, now: Optional[pd.Timestamp] = None,
            n_jobs: int = 1) -> Implied:
    """Download one expiry of ``ticker`` and fit the distribution its options imply.

    ``expiry`` is a date; without it the listed expiry closest to ``days`` calendar days
    ahead is used. ``payload`` replays a saved ``rnd.io.yahoo.fetch_chain`` result
    instead of downloading. ``n_boot`` sets the bootstrap size behind the band, and
    ``n_jobs`` spreads those refits over worker processes without changing the result.
    (On macOS and Windows a script that passes ``n_jobs`` > 1 needs the usual
    ``if __name__ == "__main__":`` guard; the ``rnd`` command already has it.)
    """
    yt, name, preferred, european = resolve(ticker)
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    t0 = time.perf_counter()
    if payload is None:
        payload = yahoo.fetch_chain(lambda listed: [choose_expiry(listed, now, expiry, days)],
                                    ticker=yt, yf=yf)
    df, meta = yahoo.parse_chain(payload)
    if df.empty:
        raise InsufficientData(f"Yahoo returned no option contracts for {yt}")
    fetched = pd.Timestamp(payload["fetched_utc"]) if payload.get("fetched_utc") else now
    asof = asof_time(df, fetched)
    exp = choose_expiry(df["expiry"].unique(), asof, expiry, days)
    root = _pick_root(df, exp, preferred)
    chain = chain_from_table(df, exp, asof, root=root)
    t1 = time.perf_counter()
    tu = total_uncertainty(chain, n_boot=n_boot, seed=seed, n_jobs=n_jobs)
    t2 = time.perf_counter()
    base = tu.ensembles[tu.best].base

    warnings, notes = [], []
    if not european:
        warnings.append("American-style options: early exercise is ignored, so this is an approximation")
    age_min = (fetched.tz_convert(ET) - asof).total_seconds() / 60.0
    if age_min > STALE_MINUTES:
        notes.append(f"the newest trade is {age_min / 60.0:.1f} hours old, so this is the market "
                     f"as it stood at {asof:%Y-%m-%d %H:%M} ET, not now")
    n_hard = int(summarize(quote_arbitrage(chain, base.fwd))["n_hard"])
    if n_hard >= MAX_HARD_ARBITRAGE:
        # A delayed feed that is read while prices move returns quotes from different
        # moments, and they contradict each other. The fit then describes no single market.
        warnings.append(f"the raw quotes hold {n_hard} executable arbitrage violations, so they were "
                        "not all current at the same moment; treat the shape with caution")
    if base.fit.n_quotes < MIN_QUOTES:
        warnings.append(f"only {base.fit.n_quotes} usable quotes; the tails are extrapolated")
    if base.fit.rmse_halfspreads > MAX_RMSE_HALFSPREADS:
        warnings.append(f"the best model misses the quotes by {base.fit.rmse_halfspreads:.1f} half-spreads; "
                        "treat the result with caution")
    spot = meta.get("underlying_price")
    return Implied(ticker=yt, name=name, root=root, european=european, asof=asof, fetched=fetched,
                   spot=float(spot) if spot else None, chain=chain, tu=tu, base=base, warnings=warnings,
                   notes=notes,
                   seconds={"download": t1 - t0, "fit": t2 - t1})
