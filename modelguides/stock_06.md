# Stock 06 model brief

**Quadratic interpolation across an unobserved gap**

Forecast mean **£905.70**. Empirical P05–P95 **£896.25–£915.76**.

[Executed notebook](../notebooks/stock_06.ipynb) · [Model code](../stock_models.py) · [Validation code](../train_models.py) · [Full metrics](../models/forecasts.json)

## Data and modeling decision

The 25,000 rows have x3 around [4, 10] or [34, 40]. The test x3 is 21.395, almost in the middle of the interval with no training observations. Mean price rises towards the inner boundary of the left band and falls towards the right edge of the right band. The shape suggests a concave quadratic, with the caveat that the peak region is completely unobserved.

## Architecture and training

Center x3 at 22 and fit OLS with intercept to `x1, x2, x4, x3-22, (x3-22)^2`. Fit the cubic analogue with one extra power. The centered basis aids numerical conditioning and preserves the polynomial function class. x5 is omitted in the polynomial recipes after exploratory checks. The histogram gradient boosting challenger uses all five raw clues and squared error, with at most 180 iterations, learning rate 0.1, at most 31 leaves per tree and at least 20 training samples per leaf. It tends to stay flat between observed x3 bands.

The same per-stock loader, model factory and validation routines are called from the notebook and the training CLI. After validation, each candidate is refit on all eligible labeled rows for its competition-row forecast. Recipe decisions were informed by exploratory data analysis, so the errors are exploratory comparison estimates.

## Validation and candidate comparison

Hold out the inner quarter of each x3 band. Candidate models fit the farther-from-gap observations and predict 6,251 observations nearer the gap. Quadratic and cubic both have about £5.94 proxy RMSE. Boosting has about £49.37 RMSE and a much lower test estimate. The check measures extension toward boundaries. It never observes the test neighborhood.

Primary validation slice **Inner edges of x3 gap** with **6,251** held-out rows. Signed bias is actual minus predicted.

| Recipe | Architecture | Test forecast | MAE | RMSE | Signed bias |
| --- | --- | ---: | ---: | ---: | ---: |
| `quadratic_x3` **(default)** | OLS with three linear controls and a centered degree-two polynomial in x3. | £905.70 | £4.72 | £5.94 | £0.11 |
| `cubic_x3` | Same controls and a centered degree-three polynomial in x3. | £905.73 | £4.72 | £5.93 | £0.11 |
| `boosted_trees` | Histogram gradient boosting on x1–x5, max_iter 180 and seed 1701. | £686.54 | £41.77 | £49.37 | £40.21 |

## Confidence and failure modes

**Moderate for the smooth-curve hypothesis and low for the unconditional price range.** Agreement across both arms and across polynomial degrees is strong evidence for the continuation their model classes enforce. A plateau, discontinuity, or separate process in the unobserved gap could fit both arms. The £896–£916 residual interval assumes the curve and understates uncertainty about the curve itself. The tree comparison is a stress scenario with no assigned probability.

| P05 | P10 | P50 | P90 | P95 |
| ---: | ---: | ---: | ---: | ---: |
| £896.25 | £898.30 | £905.76 | £913.49 | £915.76 |

Structural stress scenario span **£677.09–£915.79**. The endpoints apply proxy residual quantiles to selected alternative point forecasts. The span represents sensitivity to model assumptions.

### What to test next

Fit constrained concave, piecewise-linear bridge and plateau continuations with similar boundary fit. Report how much of the forecast is identified by the observed arm slopes and what changes when you impose only smoothness or concavity. A cap at the observed maximum training price would need an assumption about how the labels were generated.

## Rival behaviours to simulate

These are hypotheses for the mock contest. The centers refer to our measured model comparisons where available. Vary the behavior and size parameters around them.

| Archetype | Price model or belief | Quote and trade behavior to test |
| --- | --- | --- |
| Histogram boosting or forest team | Use a boundary-like price around £687 or similarly below the curve. | Try a small width from random CV and a wider width from edge validation. A low-centered maker can attract heavy buying. |
| Polynomial solver | Fit a smooth quadratic or cubic and center near £906. | Several teams may submit the same narrow width. If one becomes maker, simulate concentrated shorts from the tree or plateau camp. |
| Gap skeptic | Use a flat or shallow bridge between the observed band boundaries. | Stay trader with a wide quote. Sweep the continuation assumption when testing how large it would trade against a £900 quote. |

Use the shared [simulation inputs](../models/README.md#rival-simulation-inputs) for quote priority, correlated estimates and position size.
