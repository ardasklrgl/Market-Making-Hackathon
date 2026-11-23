# Stock 05 model brief

**Ridge regression with sector-specific slopes**

Forecast mean **£137.65**. Empirical P05–P95 **£132.22–£142.82**.

[Executed notebook](../notebooks/stock_05.ipynb) · [Model code](../stock_models.py) · [Validation code](../train_models.py) · [Full metrics](../models/forecasts.json)

## Data and modeling decision

There are 50,000 labels. The test row combines sector S10, exchange NYSE and missing x3. S10 has 38 rows, five missing x3 and two with the exact sector/exchange/missingness combination. Exploratory fits show the x1 effect varies strongly across sectors, while effects for the other numeric variables look more shareable.

## Architecture and training

Select x1–x4, sector and exchange. Add a binary missing-x3 flag, then fill x3 with numeric zero so the flag can learn the level shift. One-hot encode sector and exchange separately with unknown levels mapped to all-zero indicators. Build a design with shared numeric slopes, sector and exchange intercept indicators, and products of x1 with each sector indicator. Fit ridge with an intercept and alpha 0.1. The design contains a global x1 coefficient plus sector deviations so the slope gets partial pooling through the shared penalty. The default has no sector-by-exchange interaction and excludes x5 and x6.

The same per-stock loader, model factory and validation routines are called from the notebook and the training CLI. After validation, each candidate is refit on all eligible labeled rows for its competition-row forecast. Recipe decisions were informed by exploratory data analysis, so the errors are exploratory comparison estimates.

## Validation and candidate comparison

Use five stratified folds on sector and keep preprocessing inside the pipeline. Summarize all out-of-fold observations in S10 and report separate missingness-matched slices. The default has S10 RMSE £3.08, versus £18.05 for the shared-slope baseline. The five S10 rows missing x3 and two exact-context rows are useful diagnostics, with insufficient volume for a stand-alone uncertainty estimate. The interval uses all 38 S10 residuals.

Primary validation slice **Test sector S10** with **38** held-out rows. Signed bias is actual minus predicted.

| Recipe | Architecture | Test forecast | MAE | RMSE | Signed bias |
| --- | --- | ---: | ---: | ---: | ---: |
| `sector_specific_x1_slope` **(default)** | Ridge with sector/exchange offsets and x1-by-sector slopes. | £137.65 | £2.50 | £3.08 | £0.08 |
| `categorical_additive` | Same encodings, imputation and ridge penalty, with shared slopes across sectors. | £168.13 | £14.08 | £18.05 | £-0.02 |
| `sector_specific_all_slopes` | Same encodings and penalty with sector interactions for all five numeric/indicator terms. | £137.92 | £2.94 | £3.37 | £-0.01 |

### Additional validation slices

| Slice | Rows | MAE | RMSE | Signed bias |
| --- | ---: | ---: | ---: | ---: |
| Five-fold out-of-fold predictions | 50,000 | £2.96 | £3.76 | £0.00 |
| Missing x3 | 8,506 | £3.74 | £4.81 | £0.00 |
| S10 and missing x3 | 5 | £1.55 | £1.95 | £0.61 |
| S10, NYSE and missing x3 | 2 | £1.94 | £2.52 | £1.59 |

## Confidence and failure modes

**Moderate.** The S10 out-of-fold improvement over additive ridge is large, and adding more sector-specific slopes changes the forecast only slightly. The S10 coefficients depend on a small sample. There is limited evidence for S10's missing-x3 effect conditional on NYSE, so errors can exceed the S10-wide empirical range if sector, exchange and missingness interact.

| P05 | P10 | P50 | P90 | P95 |
| ---: | ---: | ---: | ---: | ---: |
| £132.22 | £133.11 | £137.57 | £141.42 | £142.82 |

### What to test next

Inspect influence of individual S10 rows and the x1 leverage of the test row. Vary the amount of pooling, compare test predictions across leave-one-S10-out fits, and check whether the exchange and missing-x3 effects stay stable across sectors.

## Rival behaviours to simulate

These are hypotheses for the mock contest. The centers refer to our measured model comparisons where available. Vary the behavior and size parameters around them.

| Archetype | Price model or belief | Quote and trade behavior to test |
| --- | --- | --- |
| Additive one-hot baseline | Use a shared x1 slope and price near £168. | May become maker using respectable global RMSE. A low estimate cluster could then short in size against its bid. |
| Category boosting team | Learn frequent-sector patterns and shrink the rare S10 slope toward the population. | Sweep pricing between the additive and interaction-aware forecasts. Give it an optimistic or rare-sector-aware width. |
| Partial-pooling modeler | Share most effects but learn a sector-specific x1 slope, giving a price near £138. | Use S10 errors to set widths. Vary position size as the modeled uncertainty for the rare missing-x3 context grows. |

Use the shared [simulation inputs](../models/README.md#rival-simulation-inputs) for quote priority, correlated estimates and position size.
