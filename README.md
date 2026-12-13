# Temporal ML Lab

[![Checks](https://github.com/joakimarvidsson/temporal-ml-lab/actions/workflows/checks.yml/badge.svg)](https://github.com/joakimarvidsson/temporal-ml-lab/actions/workflows/checks.yml)

[**New · Regime changes and model decay**](REGIMES.md) · [Six original studies](research.md) · [Results JSON](results.json) · [Calibration plot](reports/reliability.svg) · [Synthetic panel](panel.json)

**Can a model beat a historical average and still systematically overpredict?** In five annual backtests on public SBA 7(a) loans, boosted trees improved both Brier score and log loss every year. In 2018 they still predicted 4.68% against an observed 1.74%. The Brier improvement that year was only 0.00012.

![Annual observed rate versus historical average and boosted trees](rates.svg)

[Full results and permutation importance](report.md) · [Experiment](experiment.py) · [SBA source](https://data.sba.gov/dataset/7a-504-foia)

## Synthetic research

[How often should we refit?](REGIMES.md) In 48 simulated panels, frequent retraining improved rankings at three forecast horizons. Removing a shared exposure helped at long horizons but hurt at short ones. [Inspect the paired intervals](reports/regimes.md) or run `uv run --locked python regimes.py` followed by `uv run --locked python regime_report.py`. No external datasets are required.

## Reproduce

From a clean checkout with uv installed, run the following commands from the repository root.

```sh
uv sync --locked
uv run --locked python -m unittest
uv run --locked python experiment.py
uv run --locked python studies.py
uv run --locked python panel.py
uv run --locked python publish.py
```

The first two commands check committed artifacts and synthetic edge cases without downloading SBA data. To explore the synthetic study only, run the last two commands using the committed annual aggregates. The standalone baseline command `uv run experiment.py` remains available.

 The baseline downloads two SHA-256 checked September 2026 files (~574 MB), caches them locally and regenerates the report and SVG. Python 3.12, DuckDB, NumPy and scikit-learn versions are specified in the project and lockfile. The published run used Python 3.12.13 on macOS with seed 42. Source removal or a changed digest stops reproduction. Do not commit the raw downloads.

## What was available when?

1. Start at first disbursement. Use gross approval, the guaranteed fraction and elapsed days since approval. Drop missing or inconsistent dates and invalid amounts, including charge-offs with no event date. No borrower identifiers, final status or outcome dates enter the model.
2. Count a recorded charge-off from disbursement up to, but excluding, its third anniversary. Restrict to calendar years 2001–2018 using FY2000–19 approval files to avoid the partial final calendar year.
3. At each January origin from 2014 through 2018, train on all complete years whose three-year windows have closed. For example, the 2014 fit ends with 2010 disbursements. Compare the pooled training rate with a fixed 60-iteration histogram gradient booster. Disable random early-stopping splits.
4. Score the next calendar year. Compare mean predictions with observed rates to assess aggregate calibration. Permute each feature on that same held-out cohort to measure reliance.

## Where the model fails

The training history contains cohorts with higher event rates. Both forecasts overshoot in every test period. The tree narrows that gap but its 2018 error is almost three percentage points. A useful follow-up would test a shorter history with the same maturity gap and a separate calibration window.

This is a retrospective reconstruction from one revised snapshot. Approval values may have been amended later, historical reporting delays are unknown and filtering incomplete outcomes can change the sample. A genuine point-in-time replay requires archived vintages. Scores describe the funded population in these files. They do not support individual lending decisions or causal conclusions.

## Outputs

The [original baseline](report.md) retains its original input hashes and scores. The [research index](research.md) explains all six protocols, including a deliberate leakage control, temporal calibration, an ensemble and simulated factor removal. Plots and tables use committed aggregate results. No borrower-level records are published.

For a separate exercise in monitoring a changing population, [Numerai Unity EDA](https://github.com/joakimarvidsson/numerai-unity-eda) simulates stable feature bins alongside changing coverage and missingness. [Compare the two periods](https://joakimarvidsson.github.io/research/#unity).
