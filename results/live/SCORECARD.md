# Live scorecard: option-implied densities against realised closes

_Generated 2026-12-21 05:56 UTC by `python scripts/score_live.py` from [`history.csv`](history.csv) and official S&P 500 closes. One row per scored forecast is in [`scorecard.csv`](scorecard.csv). The tests were fixed before any outcome was scored (see the script's docstring)._

| Horizon | Scored fits | Expiries | Inside 5–95% (target 90%) | Inside 1–99% (target 98%) | Mean z | Realised ÷ implied variance | Largest day's share of it | Below the median |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| front | 39 | 2026-10-09 to 2026-12-18 | 84.6% (p 0.278) | 94.9% | -0.29 (t -1.24, p 0.215) | 2.10 (t +1.09, p 0.278) | 48% | 53.8% |
| week | 36 | 2026-10-15 to 2026-12-18 | 88.9% (p 0.779) | 97.2% | -0.72 (t -3.63, p 0.000) | 1.30 (t +0.63, p 0.528) | 26% | 86.1% |

- **front** (n = 39): realised variance is 2.10 times implied; realised and implied variance are not distinguishable at this sample size. Exact PITs exist for 6 fits (the CDF grid is saved from 2026-12-09); Berkowitz needs 30.
- **week** (n = 36): realised variance is 1.30 times implied; realised and implied variance are not distinguishable at this sample size. Exact PITs exist for 2 fits (the CDF grid is saved from 2026-12-09); Berkowitz needs 30.

The variance ratio is a mean of squared standardised moves, so one extreme day can carry it; the table shows how much of the total the largest day accounts for.

Week-horizon fits overlap, so their t-statistics use Newey-West errors with 5 lags. Densities are risk-neutral: a variance ratio below one is the expected sign of a variance risk premium, not a calibration fault.
