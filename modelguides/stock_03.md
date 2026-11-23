# Stock 03 model brief

**Targeted quartic regression**

Forecast mean **£292.01**. Empirical P05–P95 **£287.19–£296.89**.

[Executed notebook](../notebooks/stock_03.ipynb) · [Model code](../stock_models.py) · [Validation code](../train_models.py) · [Full metrics](../models/forecasts.json)

## Data and modeling decision

There are 40,000 training rows and ten numeric clues. The test x8 is 3.7026, with training values between roughly 0 and 1. Residual analysis of linear models showed structure in x1, x2 and x3, with little evidence for a useful x8 effect in the observed support. A high-degree polynomial over all ten features can still attach unstable coefficients to x8 and magnify them at 3.70.

## Architecture and training

Use every x1/x2 monomial of total degree 1 through 4, giving 14 terms, including x1*x2 and higher cross terms. Add x3, x4 and x5 plus the centered square `(x3 - 0.5)^2`. Fit an intercept-bearing OLS model on the 18 columns. The basis has no fitted parameters. The cubic variant keeps only x1/x2 terms of degree at most 3. The plain linear comparator uses x1–x10 with no polynomial terms.

The same per-stock loader, model factory and validation routines are called from the notebook and the training CLI. After validation, each candidate is refit on all eligible labeled rows for its competition-row forecast. Recipe decisions were informed by exploratory data analysis, so the errors are exploratory comparison estimates.

## Validation and candidate comparison

Train below the 90th percentile of observed x8 and hold out its upper tail. This supplies 4,004 proxy cases and tests whether ignoring x8 remains competitive on the closest available side. The cubic and quartic predict almost the same test price and substantially outperform the all-feature linear comparator on that split. The test x8 is still far beyond anything in the holdout.

Primary validation slice **Upper observed x8 tail** with **4,004** held-out rows. Signed bias is actual minus predicted.

| Recipe | Architecture | Test forecast | MAE | RMSE | Signed bias |
| --- | --- | ---: | ---: | ---: | ---: |
| `targeted_quartic` **(default)** | OLS with total degree 4 on x1/x2, x3 curvature and linear x3/x4/x5. | £292.01 | £2.38 | £2.99 | £0.04 |
| `targeted_cubic` | Same design with x1/x2 terms capped at degree 3. | £291.93 | £2.43 | £3.06 | £0.04 |
| `all_feature_linear` | OLS with a linear term per numbered clue. | £287.86 | £4.43 | £5.69 | £0.05 |

## Confidence and failure modes

**Moderately high conditional on x8 remaining irrelevant.** The important nonlinear terms act on clues that remain in their observed marginal ranges. The quartic advantage over cubic is modest. A price effect that starts when x8 exceeds one would be outside the observed support and the assumptions behind the empirical range.

| P05 | P10 | P50 | P90 | P95 |
| ---: | ---: | ---: | ---: | ---: |
| £287.19 | £288.25 | £292.02 | £295.89 | £296.89 |

### What to test next

Check residuals versus x8 and x8 interactions, especially near the upper boundary. Compare a lower-degree or spline challenger on x1/x2 using the same holdout. If proposing a threshold at x8 > 1, state the assumed effect size separately from measured fit performance.

## Rival behaviours to simulate

These are hypotheses for the mock contest. The centers refer to our measured model comparisons where available. Vary the behavior and size parameters around them.

| Archetype | Price model or belief | Quote and trade behavior to test |
| --- | --- | --- |
| Linear generalist | Use the all-feature linear estimate near £288. | Use its roughly £5.69 proxy RMSE as a width input. Some traders may buy only if the winning ask passes below that price. |
| Tree/boosting team | Learn some nonlinearities but flatten predictions outside observed x8 splits. | Vary center and width together. Allow narrow quotes from teams relying on random split calibration. |
| Targeted interaction modeler | Use a cubic, quartic or comparable smooth structure, around £292. | Simulate a tightly clustered set of similar quotes and concentrated buys when a linear maker posts a sufficiently low ask. |
| Shift skeptic | Treat x8=3.70 as a possible regime flag and apply a hypothetical price bump or drop. | Use wider quotes or minimum size unless directed by an explicit external signal. |

Use the shared [simulation inputs](../models/README.md#rival-simulation-inputs) for quote priority, correlated estimates and position size.
