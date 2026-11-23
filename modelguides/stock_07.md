# Stock 07 model brief

**A central price regression and a rare upper tail**

Forecast mean **£173.05**. Empirical P05–P95 **£51.59–£64.57**.

[Executed notebook](../notebooks/stock_07.ipynb) · [Model code](../stock_models.py) · [Validation code](../train_models.py) · [Full metrics](../models/forecasts.json)

## Data and modeling decision

The 30,000 labels show two separated price regimes. The largest ordinary label is £148.39 and the smallest upper-tail label is £2,814.28. A threshold of £1,000 falls in the empty gap and assigns 613 rows to the high regime. A separate five-fold logistic probe using the raw clues achieves about 0.51 ROC AUC for tail detection, supporting a constant-frequency starting assumption for that probe.

## Architecture and training

Fit ordinary least squares with intercept to the labels below £1,000 using `x1, x2^2, sin(x3), x4, x5*x6`. The challenger substitutes raw x3 for its sine. Estimate `p` as the fraction of training labels above or equal to the threshold in each fold. Keep the observed tail prices as an empirical distribution. The conditional mean prediction is `(1-p)*central_prediction + p*mean(tail_prices)`. For mixture quantiles, shift held-out central residuals by the test central prediction, floor at £1 and combine with the empirical tail outcomes. Give the central samples total weight `1-p` and the tail samples total weight `p`. The reported point estimate follows the fitted mean formula, so it need not equal the average of the finite quantile-construction samples exactly.

The same per-stock loader, model factory and validation routines are called from the notebook and the training CLI. After validation, each candidate is refit on all eligible labeled rows for its competition-row forecast. Recipe decisions were informed by exploratory data analysis, so the errors are exploratory comparison estimates.

## Validation and candidate comparison

Use a seeded 80/20 random holdout. Evaluate the central-regime conditional model only on held-out rows below £1,000. The overall holdout additionally scores the mixture mean on all prices and has a much larger RMSE because large jumps are rare and mostly unpredictable. Separately use five stratified folds for the logistic tail probe. A ROC AUC near 0.5 only establishes that this simple probe finds little ranking signal.

Primary validation slice **Ordinary-price regime** with **5,878** held-out rows. Signed bias is actual minus predicted.

| Recipe | Architecture | Test forecast | MAE | RMSE | Signed bias |
| --- | --- | ---: | ---: | ---: | ---: |
| `central_sine_plus_empirical_tail` **(default)** | OLS with sine-shaped x3 effect for the ordinary regime and constant empirical tail probability. | £173.05 | £2.70 | £4.10 | £0.03 |
| `central_linear_plus_empirical_tail` | Same mixture construction, replacing sin(x3) with x3 in the ordinary regression. | £172.56 | £2.87 | £4.24 | £0.01 |

### Additional validation slices

| Slice | Rows | MAE | RMSE | Signed bias |
| --- | ---: | ---: | ---: | ---: |
| Random holdout | 6,000 | £226.86 | £812.51 | £-0.08 |

## Confidence and failure modes

**Moderately high on the ordinary-price forecast and low on the tail probability at this specific row.** The mixture mean is dominated by how frequently the high regime occurs. A 1 percentage point change in its probability moves the mean by roughly £57. The usual P05–P95 interval mostly describes ordinary prices because the modeled tail probability is below 5%. Both regimes must remain separate in comparisons and simulations. Tail cases may be genuine rare settlements, contamination or a deliberate stress feature. All three explanations are compatible with the observed labels.

| P05 | P10 | P50 | P90 | P95 |
| ---: | ---: | ---: | ---: | ---: |
| £51.59 | £53.24 | £57.30 | £61.70 | £64.57 |

Ordinary-price forecast **£57.22**. Tail probability **2.04%**. Tail mean **£5,726.15** and conditional P95 **£7,071.15**.

### What to test next

Test whether better-calibrated classifiers, feature interactions or neighborhoods can detect tail membership out of fold. Compare scenarios with no test-tail exposure, the empirical frequency and an elevated tail frequency. A robust central estimator remains valuable even if one of these probability scenarios changes expected value.

## Rival behaviours to simulate

These are hypotheses for the mock contest. The centers refer to our measured model comparisons where available. Vary the behavior and size parameters around them.

| Archetype | Price model or belief | Quote and trade behavior to test |
| --- | --- | --- |
| Robust modeler or tail trimmer | Center near £57 after winsorizing or using a robust loss. | May quote tightly using central RMSE. Simulate short positions that look attractive in ordinary scenarios and lose sharply in tail scenarios. |
| Squared-loss generalist | Predict an average near £170 or a volatile variant influenced by the large labels. | Allow large width if calibrated on global RMSE or tight width if it uses a fixed percentage. At unusually high bids, shorting may be common. |
| Mixture-aware team | Use a central estimate plus separate tail probability and severity scenarios. | Quote wide or choose minimum size when a tail realization can dominate bankroll exposure. Vary tail-frequency belief and short size independently in the simulation. |
| Tail-trigger believer | Assign a materially higher or lower tail probability to this test row. | Sample rare-tail occurrences once per round for all teams. Sweep the rival's belief separately to test position crowding and settlement risk. |

Use the shared [simulation inputs](../models/README.md#rival-simulation-inputs) for quote priority, correlated estimates and position size.
