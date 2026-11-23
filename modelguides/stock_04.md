# Stock 04 model brief

**Variance-weighted regression with a missing proxy**

Forecast mean **£69.02**. Empirical P05–P95 **£67.98–£69.97**.

[Executed notebook](../notebooks/stock_04.ipynb) · [Model code](../stock_models.py) · [Validation code](../train_models.py) · [Full metrics](../models/forecasts.json)

## Data and modeling decision

All 30,000 training rows have x7, which closely tracks price. The competition row's x7 is blank. A reduced mean model on observable x1, x2² and x3 leaves residuals whose spread rises strongly with |x5|. The test |x5| is 0.0354, at the low-noise end. This is a reason to use both a reweighted fit and a local uncertainty estimate.

## Architecture and training

Fit an initial OLS price model using `x1, x2^2, x3`. Bin training |x5| into 16 quantile bins, aggregating mean |x5| and mean squared residual in each bin. Interpolate local variance from those centers, floor it at 0.1 pounds squared, and refit the same mean equation with weight `1 / local_variance`. The weight estimation repeats inside each fold. Prediction uses the weighted regression directly on x1, x2² and x3. x5 informs weights and the validation slice. The estimator needs no x7 imputation. x4 and x6 are omitted from the mean equation.

The same per-stock loader, model factory and validation routines are called from the notebook and the training CLI. After validation, each candidate is refit on all eligible labeled rows for its competition-row forecast. Recipe decisions were informed by exploratory data analysis, so the errors are exploratory comparison estimates.

## Validation and candidate comparison

Use a seeded 80/20 holdout. Score the complete missing-x7 pipeline because it never reads x7, even on observations where it is known. The primary slice restricts holdout to |x5| at most 0.125, with 713 rows. The whole holdout is also recorded. Weighted and ordinary quadratic predictions differ little, while the uncurved x2 baseline performs noticeably worse on the local slice.

Primary validation slice **Small absolute x5** with **713** held-out rows. Signed bias is actual minus predicted.

| Recipe | Architecture | Test forecast | MAE | RMSE | Signed bias |
| --- | --- | ---: | ---: | ---: | ---: |
| `variance_weighted_missing_proxy` **(default)** | Two-stage inverse-variance weighted regression on x1, x2² and x3. | £69.02 | £0.48 | £0.60 | £-0.05 |
| `unweighted_missing_proxy` | OLS with the same mean features and equal row weights. | £69.06 | £0.49 | £0.62 | £-0.13 |
| `linear_available_clues` | OLS on x1, x2 and x3, replacing x2² with raw x2. | £68.36 | £2.72 | £3.12 | £-0.01 |

### Additional validation slices

| Slice | Rows | MAE | RMSE | Signed bias |
| --- | ---: | ---: | ---: | ---: |
| Random holdout | 6,000 | £4.49 | £7.11 | £0.04 |

## Confidence and failure modes

**High conditional on the small-|x5| error pattern carrying over to the hidden row.** The local RMSE is about £0.60 and the holdout population is sizable. That precision is specific to this variance regime. If missing x7 marks a different data-generating process at test time, or if the conditional error distribution in the very narrow neighborhood behaves differently, the reported interval can be too tight.

| P05 | P10 | P50 | P90 | P95 |
| ---: | ---: | ---: | ---: | ---: |
| £67.98 | £68.23 | £68.96 | £69.77 | £69.97 |

### What to test next

Audit how the local error distribution changes at alternative |x5| thresholds. Refit the mean on progressively smaller low-noise training slices, and test a variance model using x5 sign or additional clues. Compare a two-stage x7 imputation pipeline only with x7 masked throughout validation.

## Rival behaviours to simulate

These are hypotheses for the mock contest. The centers refer to our measured model comparisons where available. Vary the behavior and size parameters around them.

| Archetype | Price model or belief | Quote and trade behavior to test |
| --- | --- | --- |
| Proxy-led baseline | Learn almost directly from x7 and then fill the missing test value with a median or mean. | Expect a shifted center and potentially a dangerously narrow spread based on complete x7 validation. |
| Careful missing-data team | Drop or properly impute x7, putting the center near £69. | Base width on whole-population errors unless it also discovers the small-|x5| precision. |
| Conditional-variance specialist | Use a similar center with a meaningfully smaller uncertainty estimate. | Try a narrow maker quote or trade decisively against a misplaced proxy-based maker. Simulate several such teams on the same side. |

Use the shared [simulation inputs](../models/README.md#rival-simulation-inputs) for quote priority, correlated estimates and position size.
