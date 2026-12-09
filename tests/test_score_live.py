"""Offline tests for the live scorecard (synthetic forecasts and closes)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("score_live", ROOT / "scripts" / "score_live.py")
sl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sl)


def _history(n, width=1.0, seed=0, label="front"):
    """Forecasts N(F, (width * 50)^2) for consecutive business days; the truth is N(F, 50^2)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-01-05", periods=n + 1)
    F = 7000 + rng.normal(0, 30, n).cumsum()
    sd = 50.0 * width
    q = {f"q{int(a * 100):02d}": F + sd * stats.norm.ppf(a) for a in (0.01, 0.05, 0.50, 0.95, 0.99)}
    hist = pd.DataFrame({"asof_et": [f"{d.date()} 16:14:59" for d in days[:-1]],
                         "expiry": [str(d.date()) for d in days[1:]], "hours_to_expiry": 23.75,
                         "F": F, "std": sd, "label": label, **q})
    closes = pd.Series(F + rng.normal(0, 50, n), index=[d.date() for d in days[1:]])
    return hist, closes


def test_only_expiries_with_a_final_close_are_scored():
    hist, closes = _history(10)
    today = pd.Timestamp(hist["expiry"].iloc[6]).date()
    sc = sl.score(hist, closes, today=today)
    assert len(sc) == 6 and (pd.to_datetime(sc["expiry"]).dt.date < today).all()
    sc = sl.score(hist, closes.iloc[:3], today=pd.Timestamp("2027-01-01").date())
    assert len(sc) == 3                                   # no close, no score
    r = sc.iloc[0]
    assert abs(r["z"] - (r["close"] - r["F"]) / r["std"]) < 1e-12


def test_a_correct_density_passes_and_a_too_wide_one_shows_a_variance_premium():
    far = pd.Timestamp("2030-01-01").date()
    hist, closes = _history(400, width=1.0, seed=1)
    s = sl.summarise(sl.score(hist, closes, today=far))[0]
    assert s["tested"] and abs(s["coverage_90"] - 0.90) < 0.05 and s["coverage_90_p"] > 0.01
    assert abs(s["variance_ratio"] - 1) < 0.2 and s["variance_ratio_p"] > 0.01
    hist, closes = _history(400, width=2.0, seed=1)        # forecasts twice as wide as the truth
    s = sl.summarise(sl.score(hist, closes, today=far))[0]
    assert s["variance_ratio"] < 0.4 and s["variance_ratio_t"] < -5 and s["coverage_90"] > 0.97
    assert "more** variance than was realised" in sl.markdown([s], "t")


def test_below_the_minimum_sample_nothing_is_tested():
    hist, closes = _history(sl.MIN_N - 5)
    summary = sl.summarise(sl.score(hist, closes, today=pd.Timestamp("2030-01-01").date()))
    front = summary[0]
    assert not front["tested"] and "variance_ratio_p" not in front and summary[1]["n"] == 0
    assert "insufficient data" in sl.markdown(summary, "t")


def test_exact_pit_is_read_from_the_saved_grid(tmp_path):
    hist, closes = _history(3)
    r = hist.iloc[0]
    x = np.arange(r["F"] - 400, r["F"] + 405, 5.0)
    p = sl.grid_path(r["asof_et"], r["expiry"], tmp_path)
    p.parent.mkdir(parents=True)
    pd.DataFrame({"x": x, "cdf": stats.norm.cdf(x, r["F"], r["std"])}).to_csv(p, index=False)
    sc = sl.score(hist, closes, today=pd.Timestamp("2030-01-01").date(), out=tmp_path)
    want = stats.norm.cdf(closes.iloc[0], r["F"], r["std"])
    assert abs(sc["pit"].iloc[0] - want) < 2e-3 and sc["pit"].iloc[1:].isna().all()
