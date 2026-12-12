"""Fit real SPXW option chains from 15-minute delayed quotes and log the results.

Run once per trading day (GitHub Actions, .github/workflows/live.yml) or by hand:

    python scripts/live_fit.py                    # download the current delayed chain
    python scripts/live_fit.py --file chain.json  # reuse a saved payload

Source: Yahoo Finance (``rnd.io.yahoo``, about 15 minutes delayed, no account),
or Market Data's licensed OPRA feed (``rnd.io.marketdata``) when
``MARKETDATA_TOKEN`` is set. Until 2026-11-19 the chain came from Cboe's public
delayed-quote JSON, which began refusing automated requests on 2026-11-20;
saved payloads from any of the three can be replayed with ``--file``.

For the front (nearest PM-settled) expiry and the expiry closest to one week out:

* the chain is fitted at its *as-of* time (newest trade in the payload), not the
  download time, so time to expiry is measured from when the quotes were valid;
* the density gets a total-uncertainty band (bid-ask bootstrap x two smile models);
* raw quotes are audited for executable (hard) and mid-only (soft) static arbitrage.

Outputs (derived statistics only - raw quotes are never written):
    results/live/history.csv          one row per (trading day, expiry), de-duplicated
    results/live/latest_<label>.png   smile fit vs market bid/ask IVs, and density with band
    results/live/latest.json          the rows of the latest run
    results/live/cdf/<asof>_<expiry>.csv  the fitted CDF on a 5-point grid (for exact PITs in score_live.py)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rnd.arbitrage import quote_arbitrage, summarize  # noqa: E402
from rnd.bootstrap import total_uncertainty  # noqa: E402
from rnd.io import marketdata as md  # noqa: E402
from rnd.io import yahoo  # noqa: E402
from rnd.io.cboe import asof_time, chain_from_table, parse_cboe_delayed, settlement_time  # noqa: E402

ET = "America/New_York"
OUT = ROOT / "results" / "live"
EARLIEST_FIT = (16, 20)      # ET. The workflow is started every hour; the daily fit waits for this.
SESSION = ("09:30", "16:00")


def too_early(now_et: pd.Timestamp) -> bool:
    """True on a weekday between the open and EARLIEST_FIT.

    The series is one fit per trading day from the closing chain (as-of about 16:15 ET),
    which is what all but two of its rows have always been: GitHub started the "late
    session" slots after the close. It is also the better chain. On 2026-12-09 a run
    did start during the session, at 14:36 ET, and the raw quotes held 64 and 67
    executable arbitrage violations against 0 or 1 on every closing chain: a delayed
    feed read while prices move is not one snapshot. So the workflow asks for a run
    every hour and this rule decides which one fits. Any run after the close will do,
    however late, because the closing quotes stay up until the next open.
    """
    m = now_et.hour * 60 + now_et.minute
    return now_et.weekday() < 5 and 9 * 60 + 30 <= m < EARLIEST_FIT[0] * 60 + EARLIEST_FIT[1]


def drop_intraday(hist: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(closing-chain rows, rows fitted during the session).

    Rows with an as-of time inside the session do not belong to the series: their
    horizon is not the usual one and, with a delayed feed, their quotes are not one
    snapshot. They are removed from history.csv; the commit that added them stays in
    the repository's history.
    """
    if not len(hist):
        return hist, hist
    t = hist["asof_et"].astype(str).str[11:16]
    intraday = (t >= SESSION[0]) & (t < SESSION[1])
    return hist[~intraday].reset_index(drop=True), hist[intraday]


def step_output(key: str, value) -> None:
    """Hand a value to later workflow steps (a no-op outside GitHub Actions)."""
    import os
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{key}={value}\n")


def candidate_expiries(listed, now: pd.Timestamp) -> list:
    """Front and ~one-week PM-settled expiries still open 30 minutes after ``now`` (same rule as pick_expiries)."""
    live = [e for e in sorted(listed) if settlement_time(e, "SPXW") > now + pd.Timedelta(minutes=30)]
    if not live:
        return []
    target = (now + pd.Timedelta(days=7)).date()
    week = min(live, key=lambda e: abs((pd.Timestamp(e) - pd.Timestamp(target)).days))
    return sorted({live[0], week})


def download_marketdata(strike_limit: int = 200) -> dict:
    now = pd.Timestamp.now(tz=ET)
    exps = candidate_expiries(md.expirations("SPX"), now)
    if not exps:
        raise SystemExit("no open SPX expiries listed")
    payload = md.fetch_spx_chain(exps, strike_limit=strike_limit)
    payload["fetched_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    return payload


def parse_payload(payload: dict):
    """Dispatch on layout: Market Data (``optionSymbol`` arrays), Yahoo (``contracts``), Cboe (``data.options``)."""
    if "optionSymbol" in payload:
        return md.parse_chain(payload)
    if payload.get("source") == "yahoo":
        return yahoo.parse_chain(payload)
    return parse_cboe_delayed(payload)


def download() -> dict:
    import os
    if os.environ.get("MARKETDATA_TOKEN"):
        return download_marketdata()
    now = pd.Timestamp.now(tz=ET)
    payload = yahoo.fetch_chain(lambda listed: candidate_expiries(listed, now))
    if not payload["contracts"]:
        raise SystemExit("Yahoo returned no option contracts")
    return payload


def pick_expiries(df: pd.DataFrame, asof: pd.Timestamp) -> dict:
    spxw = sorted(df.loc[df["root"] == "SPXW", "expiry"].unique())
    live = [e for e in spxw if settlement_time(e, "SPXW") > asof + pd.Timedelta(minutes=30)]
    if not live:
        return {}
    out = {"front": live[0]}
    target = (asof + pd.Timedelta(days=7)).date()
    week = min(live, key=lambda e: abs((pd.Timestamp(e) - pd.Timestamp(target)).days))
    if week != live[0]:
        out["week"] = week
    return out


def fit_one(df, expiry, asof, n_boot, seed):
    chain = chain_from_table(df, expiry, asof, root="SPXW")
    tu = total_uncertainty(chain, n_boot=n_boot, seed=seed)
    base = tu.ensembles[tu.best].base
    s = base.summary()
    arb = summarize(quote_arbitrage(chain, base.fwd))
    F = base.fwd.F
    q = base.rnd.quantile([0.01, 0.05, 0.5, 0.95, 0.99])
    p_dn, p_dn_lo, p_dn_hi = tu.interval(lambda r: r.prob_below(0.98 * F))
    p_up, p_up_lo, p_up_hi = tu.interval(lambda r: r.prob_above(1.02 * F))
    row = dict(
        asof_et=asof.strftime("%Y-%m-%d %H:%M:%S"), expiry=str(expiry),
        hours_to_expiry=round(chain.T * 365 * 24, 3),
        n_strikes_quoted=int(len(chain.strikes)), n_otm_used=s["n_quotes"],
        F=s["F"], DF=s["DF"], atm_iv=s["atm_iv"],
        best_model=tu.best, models_in_band="+".join(tu.ensembles),
        rmse_halfspreads_svi=tu.ensembles["svi"].base.fit.rmse_halfspreads if "svi" in tu.ensembles else np.nan,
        rmse_halfspreads_spline=(tu.ensembles["spline"].base.fit.rmse_halfspreads
                                 if "spline" in tu.ensembles else np.nan),
        frac_inside_spread=s["frac_inside_spread"],
        q01=q[0], q05=q[1], q50=q[2], q95=q[3], q99=q[4],
        std=s["m_std"], skew=s["m_skew"], kurt=s["m_kurt"],
        p_down_2pct=p_dn, p_down_2pct_lo=p_dn_lo, p_down_2pct_hi=p_dn_hi,
        p_up_2pct=p_up, p_up_2pct_lo=p_up_lo, p_up_2pct_hi=p_up_hi,
        hard_arbitrage=arb["n_hard"], soft_arbitrage=arb["n_soft"], max_hard_arbitrage=arb["max_hard"],
        negative_mass=s["negative_mass"], martingale_error=s["martingale_error"],
        bootstrap_failures=int(sum(e.n_failed for e in tu.ensembles.values())),
    )
    return row, chain, tu, base


def figure(label, row, chain, tu, base, path):
    import matplotlib.pyplot as plt

    from rnd.plotting import INK, INK_2, S1, S2, style

    style()
    otm = base.otm
    T = chain.T
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    k = otm["k"].to_numpy()
    iv_b = np.sqrt(np.clip(otm["w_bid"].to_numpy(), 0, None) / T)
    iv_a = np.sqrt(np.clip(otm["w_ask"].to_numpy(), 0, None) / T)
    a1.vlines(k, iv_b, iv_a, color=INK_2, lw=1.2, label="Market bid-ask (implied vol)")
    kk = np.linspace(k.min(), k.max(), 400)
    colors = {"svi": S2, "spline": S1}
    for m, e in tu.ensembles.items():
        sm = e.base.fit.smile
        a1.plot(kk, sm.iv(kk, T), color=colors.get(m, INK), lw=1.6,
                label=f"{m.upper() if m == 'svi' else 'Spline'} ({e.base.fit.rmse_halfspreads:.2f} half-spreads RMSE)")
    a1.set_xlabel("log-moneyness  ln(K / F)")
    a1.set_ylabel("Implied volatility")
    a1.set_title("Smile: fitted models vs quoted bid-ask", loc="left")
    a1.legend(fontsize=7.5)

    lo_x, hi_x = base.rnd.quantile([0.003, 0.997])
    x = np.linspace(lo_x, hi_x, 500)
    pt, lo, hi = tu.interval(lambda r: np.maximum(r.pdf(x), 0))
    a2.fill_between(x, lo, hi, color=S1, alpha=0.2, lw=0, label="Band (bid-ask bootstrap x models)")
    a2.plot(x, pt, color=S1, label=f"Risk-neutral density ({tu.best})")
    a2.axvline(row["F"], color=INK_2, lw=1, ls=":", label=f"Parity forward {row['F']:,.1f}")
    a2.set_yticks([])
    a2.set_xlabel("S&P 500 at settlement")
    a2.set_title("Option-implied distribution", loc="left")
    a2.legend(fontsize=7.5)
    fig.suptitle(f"SPXW {row['expiry']} ({label}), quotes as of {row['asof_et']} ET, "
                 f"{row['hours_to_expiry']:.1f} h to settlement - hard arbitrage in raw quotes: {row['hard_arbitrage']}",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_cdf(rnd, row):
    """Keep the fitted CDF on a 5-point grid so scripts/score_live.py can compute the exact PIT later."""
    lo, hi = rnd.quantile([0.0005, 0.9995])
    x = np.arange(np.floor(lo / 5) * 5, np.ceil(hi / 5) * 5 + 5, 5.0)
    stamp = pd.Timestamp(row["asof_et"]).strftime("%Y%m%dT%H%M%S")
    p = OUT / "cdf" / f"{stamp}_{row['expiry']}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"x": x, "cdf": rnd.cdf(x)}).to_csv(p, index=False, float_format="%.6g")


NO_QUOTES = "two-sided call and put quotes"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--boot", type=int, default=100)
    a = ap.parse_args()
    now_et = pd.Timestamp.now(tz=ET)
    if not a.file and too_early(now_et):
        print(f"{now_et:%a %H:%M} ET: the daily fit waits until "
              f"{EARLIEST_FIT[0]}:{EARLIEST_FIT[1]:02d} ET; nothing downloaded")
        step_output("fitted", 0)
        return
    payload = json.load(open(a.file)) if a.file else download()
    fetched = pd.Timestamp.now(tz="UTC")
    if payload.get("fetched_utc"):
        fetched = pd.Timestamp(payload["fetched_utc"])
    elif a.file and payload.get("timestamp"):
        fetched = pd.Timestamp(payload["timestamp"]).tz_localize("UTC")
    df, meta = parse_payload(payload)
    if df.empty:
        raise SystemExit("empty payload")
    asof = asof_time(df, fetched)
    OUT.mkdir(parents=True, exist_ok=True)
    hist_p = OUT / "history.csv"
    hist = pd.read_csv(hist_p) if hist_p.exists() else pd.DataFrame()
    hist, dropped = drop_intraday(hist)
    for r in dropped.itertuples(index=False):
        print(f"removing the in-session row {r.asof_et} / {r.expiry} from the series")
        stamp = pd.Timestamp(r.asof_et).strftime("%Y%m%dT%H%M%S")
        (OUT / "cdf" / f"{stamp}_{r.expiry}.csv").unlink(missing_ok=True)
    rows, errors = [], []
    for label, exp in pick_expiries(df, asof).items():
        # one fit per expiry per trading day: the first run that sees the day's chain wins
        if len(hist) and ((hist["asof_et"].astype(str).str[:10] == asof.strftime("%Y-%m-%d")) &
                          (hist["expiry"] == str(exp))).any():
            print(f"{label} {exp}: already logged for {asof:%Y-%m-%d}, skipping")
            continue
        try:
            row, chain, tu, base = fit_one(df, exp, asof, a.boot, seed=int(asof.timestamp()) % 10_000)
            row["label"] = label
            figure(label, row, chain, tu, base, OUT / f"latest_{label}.png")
            save_cdf(base.rnd, row)
            rows.append(row)
        except Exception as e:  # noqa: BLE001 - record and continue with the other expiry
            errors.append(f"{label} {exp}: {type(e).__name__}: {e}")
    if rows:
        new = pd.DataFrame(rows)
        hist = pd.concat([hist, new], ignore_index=True) if len(hist) else new
        (OUT / "latest.json").write_text(json.dumps(rows, indent=2, default=float))
    if rows or len(dropped):
        hist.to_csv(hist_p, index=False, float_format="%.6g")
    print(json.dumps({"asof_et": str(asof), "fitted": [r["expiry"] for r in rows], "errors": errors},
                     indent=2))
    step_output("fitted", len(rows))
    if errors and not rows:
        if all(NO_QUOTES in e for e in errors):
            # Between sessions (Friday evening to Sunday night, and some evenings) Yahoo shows
            # SPX options with no bid or ask. There is nothing to fit, which is not a fault;
            # a later hourly run fits the chain once quotes are back.
            print(f"::notice title=live::no two-sided SPXW quotes as of {fetched:%Y-%m-%d %H:%M} UTC; "
                  "nothing to fit until quotes return")
            return
        raise SystemExit(1)


if __name__ == "__main__":
    main()
