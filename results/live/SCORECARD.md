# Live scorecard: option-implied densities against realised closes

_Generated 2026-12-31 11:19 UTC by `python scripts/score_live.py` from [`history.csv`](history.csv) and official S&P 500 closes. One row per scored forecast is in [`scorecard.csv`](scorecard.csv). The tests were fixed before any outcome was scored (see the script's docstring)._

| Horizon | Scored fits | Expiries | Inside 5–95% (target 90%) | Inside 1–99% (target 98%) | Mean z | Realised ÷ implied variance | Largest day's share of it | Below the median |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| front | 45 | 2026-10-09 to 2026-12-30 | 84.4% (p 0.211) | 95.6% | -0.25 (t -1.19, p 0.234) | 1.97 (t +1.11, p 0.269) | 45% | 53.3% |
| week | 45 | 2026-10-15 to 2026-12-30 | 84.4% (p 0.211) | 93.3% | -0.41 (t -1.44, p 0.150) | 1.29 (t +0.73, p 0.464) | 21% | 73.3% |

- **front** (n = 45): realised variance is 1.97 times implied; realised and implied variance are not distinguishable at this sample size. Exact PITs exist for 12 fits (the CDF grid is saved from 2026-12-09); Berkowitz needs 30.
- **week** (n = 45): realised variance is 1.29 times implied; realised and implied variance are not distinguishable at this sample size. Exact PITs exist for 11 fits (the CDF grid is saved from 2026-12-09); Berkowitz needs 30.

The variance ratio is a mean of squared standardised moves, so one extreme day can carry it; the table shows how much of the total the largest day accounts for.

Week-horizon fits overlap, so their t-statistics use Newey-West errors with 5 lags. Densities are risk-neutral: a variance ratio below one is the expected sign of a variance risk premium, not a calibration fault.
