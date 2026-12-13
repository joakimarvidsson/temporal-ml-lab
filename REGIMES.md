# When frequent retraining still leaves a stale model

**Synthetic research only.** A factor reverses its relationship with an outcome. How much can a rolling model recover by retraining more often, and when is it better to remove that exposure?

[Full results with uncertainty](reports/regimes.md) · [Path-level JSON](reports/regimes.json) · [Simulation](regimes.py)

![Nine walk-forward simulations comparing refit intervals at three horizons](reports/regimes.svg)

## Three findings

1. **Faster refitting helped at every horizon.** Four periods ahead, refitting every period lifted mean rank correlation from 0.0990 to 0.2028. But the fast model averaged −0.297 in the first eight periods after a switch, compared with +0.333 on later dates. Every fit still used mature labels from the old regime.
2. **Neutralization changed sign with the horizon.** At one period, removing exposure cost 0.0189 in mean rank correlation. At twelve periods, it added 0.1658. The longer target both delays usable feedback and averages across potential switches. This design cannot separate those two effects.
3. **A blend helped the full model but often lost to its simpler component.** At twelve periods, scores from the two models had mean rank correlation 0.598. An equal-weight blend raised forecast quality from 0.0491 to 0.1109. The stable feature alone achieved 0.2159. Diversity did not justify including both models.

## Design

Each of 48 seeded panels has 128 entities. Two features follow independent stationary Gaussian AR(1) processes with persistence 0.85. The one-period outcome is

```text
y[t] = 0.4 × stable[t] + 0.8 × sign[t] × factor[t] + 2 × noise[t]
```

Noise is independent standard Gaussian. The initial sign is chosen uniformly and flips near every 40th period, with independent integer jitter from −6 to +6. The simulator records the sign for retrospective diagnostics only. No sign or switch timestamp reaches the learner.

At each origin the target averages the next 1, 4 or 12 one-period outcomes. The first outcome starts at the forecast origin and is revealed one period later. Each model forecasts at the same 192 origins, numbered 60 through 251. The 24 training origins move forward every 1, 4 or 12 periods. Features at the forecast origin are available for the full contemporaneous cross-section.

For a fit at period `f`, a training origin `s` is usable only if `s + horizon + 2 ≤ f`. This purges overlapping forecast windows and leaves two full embargo periods after maturity. For example, at fit 60 with horizon 12, eligible training origins run from 23 through 46. The last outcome interval ends at 58. Origins 47 and 48 have matured by 60 but are embargoed. Later windows are incomplete.

The full model uses pooled least squares with both features, centered within each date. A second model uses only the stable feature. The blend averages the two raw predictions before ranking. The residual score projects the full prediction off the unstable feature within each current cross-section. These comparators have a design advantage because the analyst knows which feature switches. There is no hyperparameter search and no use of future realized outcomes to set model weights.

## How to read the evidence

Each forecast date contributes one cross-sectional Spearman rank correlation. Each seed contributes one average to each experiment. To compare models, subtract mean scores within seed, then bootstrap the 48 complete paths with replacement. The 95% intervals describe simulation uncertainty conditional on this particular generator. They do not quantify the uncertainty in a new data-generating process, and they are unadjusted for multiple comparisons.

The known switches, persistent features, fixed panel and noise level explain why these results look the way they do. Different persistence or switching intervals could reverse the conclusions. No trades, transaction costs, investment performance or production retraining costs are modeled. The study uses no third-party dataset or private tournament research.

## Reproduce locally

Use the repository lockfile and Python 3.12. Run these commands from the checkout root.

```sh
uv sync --locked
uv run --locked python regimes.py
uv run --locked python regime_report.py
uv run --locked python -m unittest test_regimes
git diff --exit-code -- reports/regimes.json reports/regimes.svg reports/regimes.md
```

The generator uses NumPy seeds 1000 through 1047. The paired bootstrap uses 4,000 draws with seed 1701. The JSON retains 432 path summaries rounded to eight decimals and fifteen paired comparisons rounded to six decimals. The original [six studies](research.md) and their published measurements are separate.
