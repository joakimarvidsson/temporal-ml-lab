# Delayed outcomes under regime changes

When the relationship between a factor and its target flips sign, a new fit can still use stale evidence. This controlled simulation varies forecast horizon and retraining frequency while enforcing a fixed embargo after each label matures.

![Mean rank correlation by horizon and refit interval](regimes.svg)

## Forecast quality

Each cell averages period-by-period cross-sectional Spearman correlations within a path, then weights the 48 independent paths equally. The periods are abstract simulation ticks. Higher is better.

| Horizon | Refit interval | Full model | Stable feature | 50/50 blend | Residual score | Absolute factor exposure | Score rank correlation |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.1932 | 0.1751 | 0.2107 | 0.1742 | 0.7392 | 0.5857 |
| 1 | 4 | 0.1710 | 0.1751 | 0.1930 | 0.1742 | 0.7410 | 0.5848 |
| 1 | 12 | 0.1153 | 0.1751 | 0.1474 | 0.1742 | 0.7411 | 0.5851 |
| 4 | 1 | 0.2028 | 0.2407 | 0.2399 | 0.2395 | 0.7397 | 0.5864 |
| 4 | 4 | 0.1732 | 0.2407 | 0.2163 | 0.2395 | 0.7400 | 0.5867 |
| 4 | 12 | 0.0990 | 0.2407 | 0.1557 | 0.2395 | 0.7257 | 0.5922 |
| 12 | 1 | 0.0491 | 0.2159 | 0.1109 | 0.2148 | 0.7286 | 0.5980 |
| 12 | 4 | 0.0254 | 0.2159 | 0.0929 | 0.2148 | 0.7254 | 0.5998 |
| 12 | 12 | -0.0309 | 0.2159 | 0.0525 | 0.2148 | 0.7215 | 0.6038 |

Exposure is the absolute Pearson correlation of the full model score with the contemporaneous unstable feature. Score rank correlation compares full and stable predictions. The residual score removes the cross-sectional intercept and the estimated exposure to the known factor using only current features. Its measured linear exposure is zero to eight decimal places.

## Paired differences

All differences are in rank correlation units. Each bracket gives the 2.5th and 97.5th percentiles of 4,000 paired whole-path bootstrap draws. Outcomes overlap across adjacent dates. Resampling a complete path preserves that dependence, including regime transitions and overlapping training windows.

| Comparison | 1 period | 4 periods | 12 periods |
|---|---:|---:|---:|
| Refit every period − every 12 | +0.0779 [+0.0758, +0.0800] | +0.1038 [+0.1011, +0.1067] | +0.0800 [+0.0768, +0.0832] |
| Age 11 − age 0, refit every 12 | -0.1821 [-0.1923, -0.1721] | -0.2377 [-0.2444, -0.2308] | -0.1556 [-0.1640, -0.1469] |
| Later dates − first eight after a switch | +0.5002 [+0.4940, +0.5059] | +0.6299 [+0.6202, +0.6391] | +0.3937 [+0.3819, +0.4050] |
| Blend − full | +0.0176 [+0.0168, +0.0183] | +0.0371 [+0.0358, +0.0385] | +0.0619 [+0.0599, +0.0638] |
| Residual − full | -0.0189 [-0.0213, -0.0167] | +0.0368 [+0.0330, +0.0404] | +0.1658 [+0.1612, +0.1704] |

The last three comparisons use refits at every origin. Age compares the last and first forecasts made by each twelve-period vintage. These are different dates, so the age effect also reflects the position of the switch within the schedule. The first comparison instead matches both forecasts on the same dates.

## Interpretation and reproduction

See the [experiment design and findings](../REGIMES.md), [source](../regimes.py) and [path-level measurements](regimes.json).
