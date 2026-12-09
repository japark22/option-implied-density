"""Score the live densities against what the index then did.

Every row of results/live/history.csv is a forecast: a distribution for the S&P 500 at
a PM settlement, made at the chain's as-of time. Once the expiry has passed, the official
close is the outcome. This script joins the two and asks whether the option-implied
distribution was right, and in which direction it was wrong.

    python scripts/score_live.py                    # closes from Yahoo Finance (^GSPC)
    python scripts/score_live.py --closes file.csv  # columns: date, close

Fixed before any outcome was scored:

* One score per forecast. For each fit, z = (close - F) / std, whether the close fell
  inside the 5%-95% and 1%-99% quantiles, and, when the CDF grid was saved with the fit,
  the exact PIT F(close).
* Variance ratio = mean of z^2. A value below one means the options priced more variance
  than was realised (a variance risk premium); it is tested against one.
* Coverage of the 90% interval is tested against 0.90 with an exact binomial test.
* "front" fits (about one trading day ahead) do not overlap and use plain standard errors.
  "week" fits overlap by construction and use Newey-West errors with five lags.
* Nothing is reported as a test result below MIN_N scored forecasts.

These are risk-neutral densities. A rejection is expected in the long run and is not a
defect of the fit: its direction is the information (see the README).

Outputs: results/live/scorecard.csv (one row per scored fit) and results/live/SCORECARD.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rnd.validation import berkowitz_test, newey_west_var  # noqa: E402

OUT = ROOT / "results" / "live"
MIN_N = 30
WEEK_LAGS = 5
TICKER = "^GSPC"


def fetch_closes(start, end, yf=None) -> pd.Series:
    """Official daily closes indexed by date (datetime.date)."""
    if yf is None:
        import yfinance as yf
    h = yf.Ticker(TICKER).history(start=str(start), end=str(pd.Timestamp(end) + pd.Timedelta(days=1))[:10],
                                  auto_adjust=False)
    s = h["Close"].dropna()
    s.index = [pd.Timestamp(i).date() for i in s.index]
    return s


def grid_path(asof_et: str, expiry: str, out: Path = None) -> Path:
    stamp = pd.Timestamp(asof_et).strftime("%Y%m%dT%H%M%S")
    return (out or OUT) / "cdf" / f"{stamp}_{expiry}.csv"


def exact_pit(asof_et: str, expiry: str, close: float, out: Path = None) -> float:
    p = grid_path(asof_et, expiry, out)
    if not p.exists():
        return np.nan
    g = pd.read_csv(p)
    return float(np.interp(close, g["x"].to_numpy(), g["cdf"].to_numpy(), left=0.0, right=1.0))


def score(history: pd.DataFrame, closes: pd.Series, today=None, out: Path = None) -> pd.DataFrame:
    """One row per fit whose expiry has a close strictly before ``today`` (so the close is final)."""
    today = today or pd.Timestamp.now(tz="America/New_York").date()
    rows = []
    for r in history.itertuples(index=False):
        exp = pd.Timestamp(r.expiry).date()
        if exp >= today or exp not in closes.index:
            continue
        c = float(closes.loc[exp])
        rows.append(dict(
            asof_et=r.asof_et, expiry=r.expiry, label=r.label, hours_to_expiry=r.hours_to_expiry,
            F=r.F, std=r.std, close=c, z=(c - r.F) / r.std,
            inside_90=bool(r.q05 <= c <= r.q95), inside_98=bool(r.q01 <= c <= r.q99),
            below_median=bool(c < r.q50), pit=exact_pit(r.asof_et, r.expiry, c, out)))
    return pd.DataFrame(rows)


def _mean_test(x: np.ndarray, null: float, lags: int | None) -> tuple[float, float, float]:
    """(mean, t-statistic against ``null``, two-sided p). ``lags`` None = i.i.d. standard error."""
    n = len(x)
    v = np.var(x, ddof=1) if lags is None else newey_west_var(x, lags)
    se = np.sqrt(v / n)
    t = (x.mean() - null) / se if se > 0 else np.nan
    return float(x.mean()), float(t), float(2 * stats.norm.sf(abs(t)))


def summarise(sc: pd.DataFrame, min_n: int = MIN_N) -> list[dict]:
    out = []
    for label in ("front", "week"):
        g = sc[sc["label"] == label] if len(sc) else sc
        n = len(g)
        row = dict(label=label, n=n)
        if n == 0:
            out.append(row)
            continue
        lags = WEEK_LAGS if label == "week" else None
        z = g["z"].to_numpy()
        k90, k98 = int(g["inside_90"].sum()), int(g["inside_98"].sum())
        row.update(first=str(g["expiry"].min()), last=str(g["expiry"].max()),
                   coverage_90=k90 / n, coverage_98=k98 / n, mean_z=float(z.mean()),
                   variance_ratio=float((z ** 2).mean()), share_below_median=float(g["below_median"].mean()),
                   largest_day_share=float((z ** 2).max() / (z ** 2).sum()),
                   n_exact_pit=int(g["pit"].notna().sum()), tested=n >= min_n)
        if n >= min_n:
            _, t_z, p_z = _mean_test(z, 0.0, lags)
            _, t_v, p_v = _mean_test(z ** 2, 1.0, lags)
            row.update(coverage_90_p=float(stats.binomtest(k90, n, 0.90).pvalue),
                       mean_z_t=t_z, mean_z_p=p_z, variance_ratio_t=t_v, variance_ratio_p=p_v)
            u = g["pit"].dropna().to_numpy()
            if len(u) >= min_n and label == "front":
                b = berkowitz_test(u)
                row.update(berkowitz_p=float(b["p3"]), berkowitz_mu=float(b["mu"]),
                           berkowitz_sigma=float(b["sigma"]))
        out.append(row)
    return out


def markdown(summary: list[dict], generated: str, min_n: int = MIN_N) -> str:
    L = ["# Live scorecard: option-implied densities against realised closes", "",
         f"_Generated {generated} UTC by `python scripts/score_live.py` from "
         "[`history.csv`](history.csv) and official S&P 500 closes. One row per scored forecast is in "
         "[`scorecard.csv`](scorecard.csv). The tests were fixed before any outcome was scored "
         "(see the script's docstring)._", "",
         "| Horizon | Scored fits | Expiries | Inside 5–95% (target 90%) | Inside 1–99% (target 98%) | "
         "Mean z | Realised ÷ implied variance | Largest day's share of it | Below the median |",
         "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for s in summary:
        if s["n"] == 0:
            L.append(f"| {s['label']} | 0 | | | | | | | |")
            continue

        def tp(key_t, key_p):
            return f" (t {s[key_t]:+.2f}, p {s[key_p]:.3f})" if s.get("tested") else ""
        cov = f"{s['coverage_90']:.1%}" + (f" (p {s['coverage_90_p']:.3f})" if s.get("tested") else "")
        L.append(f"| {s['label']} | {s['n']} | {s['first']} to {s['last']} | {cov} | {s['coverage_98']:.1%} | "
                 f"{s['mean_z']:+.2f}{tp('mean_z_t', 'mean_z_p')} | "
                 f"{s['variance_ratio']:.2f}{tp('variance_ratio_t', 'variance_ratio_p')} | "
                 f"{s['largest_day_share']:.0%} | {s['share_below_median']:.1%} |")
    L.append("")
    for s in summary:
        if s["n"] == 0:
            L.append(f"- **{s['label']}**: no scored forecasts yet.")
        elif not s["tested"]:
            L.append(f"- **{s['label']}**: insufficient data for a test (n = {s['n']}, need {min_n}). "
                     "The figures in the table are descriptive.")
        else:
            vr, p = s["variance_ratio"], s["variance_ratio_p"]
            if p < 0.05:
                verdict = ("the options priced **more** variance than was realised (a positive variance risk "
                           "premium)" if vr < 1 else
                           "the index moved **more** than the options priced")
            else:
                verdict = "realised and implied variance are not distinguishable at this sample size"
            L.append(f"- **{s['label']}** (n = {s['n']}): realised variance is {vr:.2f} times implied; {verdict}. "
                     + (f"Berkowitz test on {s['n_exact_pit']} exact PITs: p = {s['berkowitz_p']:.3f}."
                        if "berkowitz_p" in s else
                        f"Exact PITs exist for {s['n_exact_pit']} fits (the CDF grid is saved from "
                        f"2026-12-09); Berkowitz needs {min_n}."))
    L += ["", "The variance ratio is a mean of squared standardised moves, so one extreme day can carry it; "
          "the table shows how much of the total the largest day accounts for.",
          "", "Week-horizon fits overlap, so their t-statistics use Newey-West errors with "
          f"{WEEK_LAGS} lags. Densities are risk-neutral: a variance ratio below one is the expected sign "
          "of a variance risk premium, not a calibration fault.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--closes", help="CSV with columns date, close (default: Yahoo Finance)")
    a = ap.parse_args()
    hist_p = OUT / "history.csv"
    if not hist_p.exists():
        print("no history yet")
        return
    hist = pd.read_csv(hist_p)
    try:
        if a.closes:
            c = pd.read_csv(a.closes)
            closes = pd.Series(c["close"].to_numpy(), index=[pd.Timestamp(d).date() for d in c["date"]])
        else:
            closes = fetch_closes(pd.Timestamp(hist["expiry"].min()).date(), pd.Timestamp.now().date())
    except Exception as e:  # noqa: BLE001 - the fits are still committed; scoring retries next run
        print(f"closes unavailable, scorecard not updated: {type(e).__name__}: {e}")
        return
    sc = score(hist, closes)
    if sc.empty:
        print("no forecast has a final close yet")
        return
    sc.to_csv(OUT / "scorecard.csv", index=False, float_format="%.6g")
    summary = summarise(sc)
    (OUT / "SCORECARD.md").write_text(markdown(summary, pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M")))
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
