# Live scorecard: option-implied densities against realised closes

_Generated 2026-12-30 06:55 UTC by `python scripts/score_live.py` from [`history.csv`](history.csv) and official S&P 500 closes. One row per scored forecast is in [`scorecard.csv`](scorecard.csv). The tests were fixed before any outcome was scored (see the script's docstring)._

| Horizon | Scored fits | Expiries | Inside 5–95% (target 90%) | Inside 1–99% (target 98%) | Mean z | Realised ÷ implied variance | Largest day's share of it | Below the median |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| front | 44 | 2026-10-09 to 2026-12-29 | 86.4% (p 0.445) | 95.5% | -0.21 (t -1.01, p 0.312) | 1.94 (t +1.05, p 0.294) | 46% | 52.3% |
| week | 43 | 2026-10-15 to 2026-12-29 | 83.7% (p 0.196) | 93.0% | -0.42 (t -1.42, p 0.155) | 1.34 (t +0.85, p 0.396) | 21% | 72.1% |

- **front** (n = 44): realised variance is 1.94 times implied; realised and implied variance are not distinguishable at this sample size. Exact PITs exist for 11 fits (the CDF grid is saved from 2026-12-09); Berkowitz needs 30.
- **week** (n = 43): realised variance is 1.34 times implied; realised and implied variance are not distinguishable at this sample size. Exact PITs exist for 9 fits (the CDF grid is saved from 2026-12-09); Berkowitz needs 30.

The variance ratio is a mean of squared standardised moves, so one extreme day can carry it; the table shows how much of the total the largest day accounts for.

Week-horizon fits overlap, so their t-statistics use Newey-West errors with 5 lags. Densities are risk-neutral: a variance ratio below one is the expected sign of a variance risk premium, not a calibration fault.
