# Live scorecard: option-implied densities against realised closes

_Generated 2026-12-25 10:53 UTC by `python scripts/score_live.py` from [`history.csv`](history.csv) and official S&P 500 closes. One row per scored forecast is in [`scorecard.csv`](scorecard.csv). The tests were fixed before any outcome was scored (see the script's docstring)._

| Horizon | Scored fits | Expiries | Inside 5–95% (target 90%) | Inside 1–99% (target 98%) | Mean z | Realised ÷ implied variance | Largest day's share of it | Below the median |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| front | 43 | 2026-10-09 to 2026-12-24 | 86.0% (p 0.439) | 95.3% | -0.21 (t -0.97, p 0.331) | 1.98 (t +1.07, p 0.284) | 46% | 51.2% |
| week | 40 | 2026-10-15 to 2026-12-24 | 82.5% (p 0.114) | 92.5% | -0.49 (t -1.72, p 0.086) | 1.42 (t +0.97, p 0.334) | 21% | 77.5% |

- **front** (n = 43): realised variance is 1.98 times implied; realised and implied variance are not distinguishable at this sample size. Exact PITs exist for 10 fits (the CDF grid is saved from 2026-12-09); Berkowitz needs 30.
- **week** (n = 40): realised variance is 1.42 times implied; realised and implied variance are not distinguishable at this sample size. Exact PITs exist for 6 fits (the CDF grid is saved from 2026-12-09); Berkowitz needs 30.

The variance ratio is a mean of squared standardised moves, so one extreme day can carry it; the table shows how much of the total the largest day accounts for.

Week-horizon fits overlap, so their t-statistics use Newey-West errors with 5 lags. Densities are risk-neutral: a variance ratio below one is the expected sign of a variance risk premium, not a calibration fault.
