# Live scorecard: option-implied densities against realised closes

_Generated 2026-12-10 09:48 UTC by `python scripts/score_live.py` from [`history.csv`](history.csv) and official S&P 500 closes. One row per scored forecast is in [`scorecard.csv`](scorecard.csv). The tests were fixed before any outcome was scored (see the script's docstring)._

| Horizon | Scored fits | Expiries | Inside 5–95% (target 90%) | Inside 1–99% (target 98%) | Mean z | Realised ÷ implied variance | Largest day's share of it | Below the median |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| front | 34 | 2026-10-09 to 2026-12-09 | 85.3% (p 0.382) | 97.1% | -0.30 (t -1.25, p 0.210) | 2.00 (t +0.87, p 0.386) | 58% | 55.9% |
| week | 30 | 2026-10-15 to 2026-11-25 | 86.7% (p 0.536) | 96.7% | -0.72 (t -3.24, p 0.001) | 1.30 (t +0.54, p 0.589) | 30% | 86.7% |

- **front** (n = 34): realised variance is 2.00 times implied; realised and implied variance are not distinguishable at this sample size. Exact PITs exist for 1 fits (the CDF grid is saved from 2026-12-09); Berkowitz needs 30.
- **week** (n = 30): realised variance is 1.30 times implied; realised and implied variance are not distinguishable at this sample size. Exact PITs exist for 0 fits (the CDF grid is saved from 2026-12-09); Berkowitz needs 30.

The variance ratio is a mean of squared standardised moves, so one extreme day can carry it; the table shows how much of the total the largest day accounts for.

Week-horizon fits overlap, so their t-statistics use Newey-West errors with 5 lags. Densities are risk-neutral: a variance ratio below one is the expected sign of a variance risk premium, not a calibration fault.
