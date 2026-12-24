# Live scorecard: option-implied densities against realised closes

_Generated 2026-12-24 10:43 UTC by `python scripts/score_live.py` from [`history.csv`](history.csv) and official S&P 500 closes. One row per scored forecast is in [`scorecard.csv`](scorecard.csv). The tests were fixed before any outcome was scored (see the script's docstring)._

| Horizon | Scored fits | Expiries | Inside 5–95% (target 90%) | Inside 1–99% (target 98%) | Mean z | Realised ÷ implied variance | Largest day's share of it | Below the median |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| front | 42 | 2026-10-09 to 2026-12-23 | 85.7% (p 0.307) | 95.2% | -0.24 (t -1.12, p 0.264) | 2.00 (t +1.06, p 0.289) | 47% | 52.4% |
| week | 38 | 2026-10-15 to 2026-12-23 | 86.8% (p 0.425) | 94.7% | -0.60 (t -2.55, p 0.011) | 1.35 (t +0.79, p 0.430) | 23% | 81.6% |

- **front** (n = 42): realised variance is 2.00 times implied; realised and implied variance are not distinguishable at this sample size. Exact PITs exist for 9 fits (the CDF grid is saved from 2026-12-09); Berkowitz needs 30.
- **week** (n = 38): realised variance is 1.35 times implied; realised and implied variance are not distinguishable at this sample size. Exact PITs exist for 4 fits (the CDF grid is saved from 2026-12-09); Berkowitz needs 30.

The variance ratio is a mean of squared standardised moves, so one extreme day can carry it; the table shows how much of the total the largest day accounts for.

Week-horizon fits overlap, so their t-statistics use Newey-West errors with 5 lags. Densities are risk-neutral: a variance ratio below one is the expected sign of a variance risk premium, not a calibration fault.
