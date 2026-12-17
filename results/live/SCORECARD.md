# Live scorecard: option-implied densities against realised closes

_Generated 2026-12-17 06:22 UTC by `python scripts/score_live.py` from [`history.csv`](history.csv) and official S&P 500 closes. One row per scored forecast is in [`scorecard.csv`](scorecard.csv). The tests were fixed before any outcome was scored (see the script's docstring)._

| Horizon | Scored fits | Expiries | Inside 5–95% (target 90%) | Inside 1–99% (target 98%) | Mean z | Realised ÷ implied variance | Largest day's share of it | Below the median |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| front | 37 | 2026-10-09 to 2026-12-16 | 89.2% (p 0.784) | 97.3% | -0.40 (t -1.78, p 0.076) | 2.01 (t +0.95, p 0.341) | 53% | 56.8% |
| week | 34 | 2026-10-15 to 2026-12-16 | 88.2% (p 0.772) | 97.1% | -0.78 (t -3.80, p 0.000) | 1.35 (t +0.69, p 0.488) | 26% | 88.2% |

- **front** (n = 37): realised variance is 2.01 times implied; realised and implied variance are not distinguishable at this sample size. Exact PITs exist for 4 fits (the CDF grid is saved from 2026-12-09); Berkowitz needs 30.
- **week** (n = 34): realised variance is 1.35 times implied; realised and implied variance are not distinguishable at this sample size. Exact PITs exist for 0 fits (the CDF grid is saved from 2026-12-09); Berkowitz needs 30.

The variance ratio is a mean of squared standardised moves, so one extreme day can carry it; the table shows how much of the total the largest day accounts for.

Week-horizon fits overlap, so their t-statistics use Newey-West errors with 5 lags. Densities are risk-neutral: a variance ratio below one is the expected sign of a variance risk premium, not a calibration fault.
