# Stock 01 model brief

**Four-clue linear regression**

Forecast mean **£134.71**. Empirical P05–P95 **£129.74–£139.64**.

[Executed notebook](../notebooks/stock_01.ipynb) · [Model code](../stock_models.py) · [Validation code](../train_models.py) · [Full metrics](../models/forecasts.json)

## Data and modeling decision

The provided data contains 20,000 labeled examples, six numeric clues and a single test row. All six test values fall within their marginal training ranges. The starter fits all six. In exploratory fits, x1–x4 carried the price relationship and the fitted contributions from x5 and x6 were negligible. Extra polynomial terms showed no useful holdout gain.

## Architecture and training

The default pipeline selects x1, x2, x3 and x4, then fits ordinary least squares with an intercept. Its equation is `price = b0 + b1*x1 + b2*x2 + b3*x3 + b4*x4`. Price is trained directly in pounds. There is no scaling, regularization or imputation. The starter comparator uses the same loss and intercept with x5 and x6 added. Both pipelines discard the IDs.

The same per-stock loader, model factory and validation routines are called from the notebook and the training CLI. After validation, each candidate is refit on all eligible labeled rows for its competition-row forecast. Recipe decisions were informed by exploratory data analysis, so the errors are exploratory comparison estimates.

## Validation and candidate comparison

Both models use the same seeded 80/20 random split. The four-clue and six-clue predictions differ by about a penny and their RMSEs are virtually identical. The original notebook used a different split, so its RMSE need not exactly match the six-clue row in the comparison table.

Primary validation slice **Random holdout** with **4,000** held-out rows. Signed bias is actual minus predicted.

| Recipe | Architecture | Test forecast | MAE | RMSE | Signed bias |
| --- | --- | ---: | ---: | ---: | ---: |
| `linear_4_clues` **(default)** | OLS on x1–x4. | £134.71 | £2.38 | £3.00 | £0.02 |
| `starter_linear_6_clues` | OLS on x1–x6. This reproduces the starter modeling recipe on our comparison split. | £134.70 | £2.38 | £3.00 | £0.02 |

## Confidence and failure modes

**High relative to the other rounds.** The test values lie within the observed marginal ranges, errors on 4,000 held-out rows are centered near zero, and the architectural choice scarcely moves the forecast. A realized draw can still be a few pounds away. A random split describes the supplied population and is weaker evidence for a hidden shift, nonconstant variance or unusual joint covariates at the test row.

| P05 | P10 | P50 | P90 | P95 |
| ---: | ---: | ---: | ---: | ---: |
| £129.74 | £130.80 | £134.78 | £138.57 | £139.64 |

### What to test next

Check residual spread around the test fitted value, coefficient stability over independent splits, and whether x5 or x6 improve test-local residuals. There is little reason to upgrade model complexity for a small random split gain that leaves the test prediction unchanged.

## Rival behaviours to simulate

These are hypotheses for the mock contest. The centers refer to our measured model comparisons where available. Vary the behavior and size parameters around them.

| Archetype | Price model or belief | Quote and trade behavior to test |
| --- | --- | --- |
| Starter notebook copier | Use the six-clue forecast and a half-width of one starter RMSE. | Try several early submissions with identical rounded quote widths. Use a minimum trade when a rival quote is close. |
| Baseline undercutter | Use almost the same midpoint as the starter. | Quote a penny or a fixed fraction tighter. Stress several such teams because one of them is likely to become maker. |
| Extrapolation hunter | Converge near the linear forecast, with a small correlated estimation error. | Submit a wide quote to stay a trader. Scale up only when the winning ask is clearly below the cluster or the bid is clearly above it. |

Use the shared [simulation inputs](../models/README.md#rival-simulation-inputs) for quote priority, correlated estimates and position size.
