# Stock 02 model brief

**Block factors and sparse feature deviations**

Forecast mean **£94.82**. Empirical P05–P95 **£86.61–£104.32**.

[Executed notebook](../notebooks/stock_02.ipynb) · [Model code](../stock_models.py) · [Validation code](../train_models.py) · [Full metrics](../models/forecasts.json)

## Data and modeling decision

The training set has 140 rows and 100 numeric clues. Consecutive groups of ten share substantial correlation. Every raw test clue lies beyond its own observed marginal range. The test row's within-block deviation norm is 32.45, versus a training maximum of 7.19. That distinction matters because a near-ordinary block average can hide extreme, cancelling deviations.

## Architecture and training

Partition x1–x100 into ten consecutive groups of ten. Compute the ten block means `g_j` and within-block deviations `d_i = x_i - g_block(i)`. Keep only deviations from x3, x17, x24 and x58 and fit intercept-bearing OLS on the resulting 14 columns. The four deviations are fixed exploratory choices. They represent the clearest individual clues above their block context in the initial analysis. The default uses unscaled transformed inputs. The competing Lasso and ridge operate on fold-standardized individual clues. The PCA variant centers the raw clues, retains ten components and fits ridge on those scores.

The same per-stock loader, model factory and validation routines are called from the notebook and the training CLI. After validation, each candidate is refit on all eligible labeled rows for its competition-row forecast. Recipe decisions were informed by exploratory data analysis, so the errors are exploratory comparison estimates.

## Validation and candidate comparison

Report seeded five-fold CV for broad comparison and a separate 112/28 split, with the largest 20% of within-block deviation norms in the test-like holdout. Lasso beats the default on that proxy (RMSE £5.55 versus £6.02). The default was chosen for its explicit factor and sparse-deviation assumptions. The proxy gives no empirical basis to assume those assumptions extrapolate accurately to a deviation norm of 32.45.

Primary validation slice **High within-block deviation** with **28** held-out rows. Signed bias is actual minus predicted.

| Recipe | Architecture | Test forecast | MAE | RMSE | Signed bias |
| --- | --- | ---: | ---: | ---: | ---: |
| `block_factors_with_4_deviations` **(default)** | OLS on ten block means and deviations for x3, x17, x24 and x58. | £94.82 | £4.56 | £6.02 | £-0.22 |
| `sparse_lasso` | StandardScaler followed by Lasso with alpha 0.3 and a 10,000-iteration budget. | £89.14 | £4.12 | £5.55 | £0.43 |
| `ridge` | StandardScaler followed by ridge with alpha 10. | £82.97 | £7.12 | £8.50 | £1.23 |
| `pca_10` | Ten unscaled-input principal components followed by ridge with alpha 1. | £74.85 | £7.59 | £9.86 | £0.45 |

### Additional validation slices

| Slice | Rows | MAE | RMSE | Signed bias |
| --- | ---: | ---: | ---: | ---: |
| Five-fold out-of-fold predictions | 140 | £4.10 | £5.36 | £-0.08 |

## Confidence and failure modes

**Low.** The labels support the block structure and a few relatively strong within-block signals. The fitted candidates still price the actual row from about £75 to £95 and every candidate extrapolates its learned relationship. The stress range combines their predictions with proxy errors. A different treatment of extreme deviations, such as saturation, could put the settlement beyond that range.

| P05 | P10 | P50 | P90 | P95 |
| ---: | ---: | ---: | ---: | ---: |
| £86.61 | £89.24 | £94.10 | £103.67 | £104.32 |

Structural stress scenario span **£66.63–£104.32**. The endpoints apply proxy residual quantiles to selected alternative point forecasts. The span represents sensitivity to model assumptions.

### What to test next

Repeat anchor selection inside each fold or bootstrap before making a strong model-selection claim. Compare discovery-stable deviations with full Lasso under simultaneous block perturbations. Quantify which transformed coordinates contribute most to the test prediction, and try clipping those contributions to the edge of training support as a named stress scenario.

## Rival behaviours to simulate

These are hypotheses for the mock contest. The centers refer to our measured model comparisons where available. Vary the behavior and size parameters around them.

| Archetype | Price model or belief | Quote and trade behavior to test |
| --- | --- | --- |
| Factor-only team | Use the PCA comparator near £75 and ignore the low-variance deviations. | Model wider quotes if it notices the input shift. If it wins at that center, competing higher-valued teams may buy together. |
| AutoML regularizer | Use ridge or Lasso, with partly shared forecasts near £83–£89. | Let quote width come from ordinary CV or extreme-row CV. Correlate their sides rather than treating their prices as independent. |
| Structural researcher | Use block averages and selected anchor deviations, near £95 under the current recipe. | Some will quote tightly confidence-first. Others will trade minimum or demand a larger gap because they see that the row is far off the training manifold. |
| Extrapolation skeptic | Clip or shrink the individual deviations toward their training range. | Use a broad quote and small size when the winning midpoint is inside the rival forecast spread. |

Use the shared [simulation inputs](../models/README.md#rival-simulation-inputs) for quote priority, correlated estimates and position size.
