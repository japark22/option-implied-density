"""The hourly workflow relies on live_fit.py to pick the run that fits."""
import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ET = "America/New_York"


def _live():
    spec = importlib.util.spec_from_file_location("live_fit_gate", ROOT / "scripts" / "live_fit.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_session_is_too_early_and_any_time_after_the_close_is_not():
    live = _live()
    at = lambda s: pd.Timestamp(s, tz=ET)                      # noqa: E731
    assert not live.too_early(at("2026-12-09 08:00"))          # before the open: yesterday's close may be missing
    assert live.too_early(at("2026-12-09 09:30"))
    assert live.too_early(at("2026-12-09 14:36"))
    assert live.too_early(at("2026-12-09 16:19"))              # closing quotes still settling
    assert not live.too_early(at("2026-12-09 16:20"))
    assert not live.too_early(at("2026-12-09 23:10"))          # however late, the closing chain is still there
    assert not live.too_early(at("2026-12-12 11:00"))          # Saturday: Friday's close


def test_rows_fitted_during_the_session_leave_the_series():
    live = _live()
    hist = pd.DataFrame({"asof_et": ["2026-12-08 16:14:58", "2026-12-09 14:36:17", "2026-12-09 14:36:17",
                                     "2026-12-09 16:14:59"],
                         "expiry": ["2026-12-09", "2026-12-09", "2026-12-16", "2026-12-10"]})
    kept, dropped = live.drop_intraday(hist)
    assert list(kept["expiry"]) == ["2026-12-09", "2026-12-10"]
    assert list(dropped["expiry"]) == ["2026-12-09", "2026-12-16"]
    empty, none = live.drop_intraday(pd.DataFrame())
    assert len(empty) == 0 and len(none) == 0


def test_a_too_early_run_downloads_nothing_and_reports_zero_fits(tmp_path, monkeypatch, capsys):
    live = _live()
    out = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setattr(live, "too_early", lambda now: True)
    monkeypatch.setattr(live, "download", lambda: (_ for _ in ()).throw(AssertionError("must not download")))
    monkeypatch.setattr(sys, "argv", ["live_fit.py"])
    live.main()
    assert out.read_text() == "fitted=0\n"
    assert "nothing downloaded" in capsys.readouterr().out
