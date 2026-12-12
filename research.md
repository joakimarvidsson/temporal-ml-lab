# When Better Models Make Worse Decisions

**A model can get the ranking right and the total wrong.** Across five SBA test years, a boosted tree improved both probability scores against a historical average every year. Yet in 2018 its mean forecast was 4.68% against 1.74% observed. If a planning exercise used those rates for 10,000 comparable loans, the projected count would be about 468 instead of 174. This is an illustration of aggregate forecast error. No operational decisions or business costs were measured.

![Observed and forecast annual rates](rates.svg)

## Six experiments

| Study | What changed | What happened |
|---|---|---|
| [01 · Temporal baseline](reports/01.md) | Historical rate → tree | Mean Brier loss fell from 0.02040 to 0.01970. The tree still overpredicted in all five years. |
| [02 · Validation leakage](reports/02.md) | Strict time split → mixed-period training | On the same held-out rows, an invalid split made Brier loss look 0.00075 better. |
| [03 · Distribution drift](reports/03.md) | Expanding → four mature cohorts | Recent history helped in four of five years but hurt in 2014. |
| [04 · Calibration](reports/04.md) | Frozen tree → calibrated probabilities | Mean Brier loss fell from 0.02118 to 0.01811 with essentially the same ranking. |
| [05 · Ensemble diversity](reports/05.md) | Tree → equal blend with logistic regression | Brier improved slightly. Log loss worsened. |
| [06 · Feature neutralization](reports/06.md) | Simulated scores → residuals | Mean rank correlation increased by 0.0613. Its paired block interval includes zero. |

## What could we have known?

The [September 2026 SBA 7(a) snapshot](https://data.sba.gov/dataset/7a-504-foia) covers approval fiscal years 2000–19 in two source files. [The loader](experiment.py) verifies both SHA-256 hashes and selects disbursement years 2001–18. The final five calendar cohorts contain 270,385 eligible rows. Source fields are a retrospective reconstruction. We cannot recover historical revisions or reporting lags from a single snapshot.

Predict at first disbursement using only approval amount, guaranteed fraction and days from approval to disbursement. The event is a recorded charge-off before the third anniversary. The [original protocol](README.md#what-was-available-when) describes exclusions. Those filters use final data quality information, so missing outcomes or later revisions can bias comparisons.

For each January origin T from 2014 to 2018, discard the preceding three calendar cohorts. Only disbursement years through T−4 have fully elapsed outcome windows. A previous test cohort can enter a later fit once its outcomes mature. All feature scaling is fit within training data. The negative control deliberately violates outcome availability on disjoint rows and is excluded from forecasting claims.

| Example for 2018 | Base fit | Calibration | Test |
|---|---|---|---|
| Expanding | 2001–14 | None | 2018 |
| Rolling | 2011–14 | None | 2018 |
| Frozen + logistic calibration | 2001–10 | 2014 | 2018 |

The calibration experiment holds the base model fixed within each comparison. Learn a logistic transformation of its log-odds using one later, fully mature cohort. No final test predictions enter the fit. The adjusted tree underestimated the mean event rate by about 0.26 percentage points across years. It improved aggregate agreement while leaving subgroup reliability open.

![Calibration by risk group in 2018](reports/reliability.svg)

We chose the follow-up questions after inspecting the original results. Treat all five years as exploratory evidence. A deployment claim would need fresh, versioned data and a prespecified evaluation. There are too few independent annual cohorts for a meaningful time-block uncertainty estimate here.

## How to read the scores

Brier loss averages squared probability errors. Log loss more heavily penalizes confident mistakes. ROC AUC measures ranking. Annual averages give each test year equal weight. The standard deviations in the reports describe dispersion across those years. Dig into the [annual aggregates and reliability bins](results.json) to see why a lower average can hide a bad year.

## Controlled simulation

Study 06 uses a [seeded panel](panel.py) with 120 periods and 300 entities per period. Independent standard normal draws give a shared exposure, a signal and noise. Scores equal signal plus exposure. Outcomes equal signal plus twice the noise plus the exposure multiplied by a sign that flips with probability 0.12 each period. Scores never observe the sign.

Subtract the least-squares projection onto a constant and the exposure within each period. This assumes the complete current cross-section is available. Compare raw and residual ranking by within-period Spearman correlation. The [panel artifact](panel.json) contains a source-array SHA-256, individual period metrics and a paired circular block bootstrap interval. This synthetic check illustrates dependence on a changing regime. It does not estimate live investment performance.

## Reproduce

Use [the locked environment and commands](README.md#reproduce) to regenerate all six studies. Compare the same study and year on identical inputs. Reported scores round to five decimal places. Numerical differences below that precision may occur across platforms.
