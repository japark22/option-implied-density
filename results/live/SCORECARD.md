# Live scorecard: option-implied densities against realised closes

_Generated 2026-12-16 06:01 UTC by `python scripts/score_live.py` from [`history.csv`](history.csv) and official S&P 500 closes. One row per scored forecast is in [`scorecard.csv`](scorecard.csv). The tests were fixed before any outcome was scored (see the script's docstring)._

| Horizon | Scored fits | Expiries | Inside 5–95% (target 90%) | Inside 1–99% (target 98%) | Mean z | Realised ÷ implied variance | Largest day's share of it | Below the median |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| front | 35 | 2026-10-09 to 2026-12-11 | 88.6% (p 0.775) | 97.1% | -0.39 (t -1.64, p 0.100) | 2.03 (t +0.92, p 0.358) | 56% | 57.1% |
| week | 31 | 2026-10-15 to 2026-12-14 | 87.1% (p 0.546) | 96.8% | -0.73 (t -3.37, p 0.001) | 1.31 (t +0.56, p 0.576) | 29% | 87.1% |

- **front** (n = 35): realised variance is 2.03 times implied; realised and implied variance are not distinguishable at this sample size. Exact PITs exist for 2 fits (the CDF grid is saved from 2026-12-09); Berkowitz needs 30.
- **week** (n = 31): realised variance is 1.31 times implied; realised and implied variance are not distinguishable at this sample size. Exact PITs exist for 0 fits (the CDF grid is saved from 2026-12-09); Berkowitz needs 30.

The variance ratio is a mean of squared standardised moves, so one extreme day can carry it; the table shows how much of the total the largest day accounts for.

Week-horizon fits overlap, so their t-statistics use Newey-West errors with 5 lags. Densities are risk-neutral: a variance ratio below one is the expected sign of a variance risk premium, not a calibration fault.
