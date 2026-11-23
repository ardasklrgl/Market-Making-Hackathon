# Stock 09 model brief

**Time trend, seasonal effects and a learned level shift**

Forecast mean **£162.86**. Empirical P05–P95 **£158.84–£170.34**.

[Executed notebook](../notebooks/stock_09.ipynb) · [Model code](../stock_models.py) · [Validation code](../train_models.py) · [Full metrics](../models/forecasts.json)

## Data and modeling decision

There are 60,000 labeled rows across days 0–729. The test row is day 820, 91 days ahead. Initial exploratory regressions showed a steady trend, a growing effect of x2 and seven-day structure. Adjusted price levels shift around day 600. Models that split randomly over all dates can see labels from the future relative to their holdout rows.

## Architecture and training

Fit OLS with intercept using day/100, x1, x2, x3, day*x2/100, and six indicators for day mod 7 with remainder 0 as reference. For shift detection, take the mean initial residual per day. Compare the means in 28 observed days before and 28 from each candidate date. If the largest absolute contrast reaches £1.50, use that date to add a post-break indicator and refit. The full fit detects day 600. Every rolling fold redoes detection on its training data. The model keeps a single time slope, a linearly changing x2 coefficient and a permanent intercept level change. It ignores x4–x7.

The same per-stock loader, model factory and validation routines are called from the notebook and the training CLI. After validation, each candidate is refit on all eligible labeled rows for its competition-row forecast. Recipe decisions were informed by exploratory data analysis, so the errors are exploratory comparison estimates.

## Validation and candidate comparison

The last training days are 270, 440, 550, 579 and 640. Each validation window starts 75 days after its cutoff and ends 89 days after it. Pool the resulting 6,179 held-out residuals and inspect per-cutoff signed bias. Training before an unseen regime change naturally underpredicts the level in some windows. The empirical interval is asymmetric around the point prediction because it includes those residuals. The actual forecast is two days beyond the longest validation horizon.

Primary validation slice **Rolling 75–89-day horizons** with **6,179** held-out rows. Signed bias is actual minus predicted.

| Recipe | Architecture | Test forecast | MAE | RMSE | Signed bias |
| --- | --- | ---: | ---: | ---: | ---: |
| `weekday_drift_and_level_shift` **(default)** | OLS with a time trend, day*x2 term, day-of-week indicators and an optionally detected level shift. | £162.86 | £3.10 | £3.90 | £1.62 |
| `weekday_drift` | Same trend, weekday effects and drifting x2, without shift detection. | £162.05 | £3.31 | £4.09 | £2.21 |
| `fixed_coefficient_time_trend` | OLS on day, x1, x2 and x3 with a constant x2 coefficient and no weekday or shift term. | £154.74 | £4.45 | £5.59 | £2.72 |

## Confidence and failure modes

**Moderate.** The long-horizon checks and full fit support the drifting coefficient and current level adjustment. The forecast assumes the day-600 shift persists, the x2 slope continues its trend, and no further break happens before day 820. Some validation windows span a break. The handful of distinct cutoff periods leaves the rate and direction of future breaks uncertain.

| P05 | P10 | P50 | P90 | P95 |
| ---: | ---: | ---: | ---: | ---: |
| £158.84 | £159.95 | £164.41 | £169.11 | £170.34 |

Structural stress scenario span **£150.72–£170.34**. The endpoints apply proxy residual quantiles to selected alternative point forecasts. The span represents sensitivity to model assumptions.

### What to test next

Check per-window errors and determine whether positive pooled residual bias is concentrated in windows that cross day 600. Compare a no-new-break scenario with post-training positive and negative shifts. Test varying lookback windows and explicit calendar encodings while preserving forward-only validation.

## Rival behaviours to simulate

These are hypotheses for the mock contest. The centers refer to our measured model comparisons where available. Vary the behavior and size parameters around them.

| Archetype | Price model or belief | Quote and trade behavior to test |
| --- | --- | --- |
| Random-split tree team | Fit interpolation well and flatten the day effect outside training support. | Use an optimistic width calibrated on random splits. Simulate higher-price traders buying if it becomes maker. |
| Simple time-trend trader | Use a fixed-coefficient estimate near £155. | Model a moderately wide quote. Directed traders may sell against adaptive time-model quotes if the bid is above their estimate. |
| Adaptive time-series team | Learn weekday effects and drifting coefficients, near £162–£163. | Quote widths based on forward holdout errors. Allow tight consensus when several teams fit related trends. |
| Break-risk skeptic | Assign additional post-729 regimes or shrink the x2 drift. | Quote broadly or keep sizes small while the winning midpoint stays inside its scenario envelope. |

Use the shared [simulation inputs](../models/README.md#rival-simulation-inputs) for quote priority, correlated estimates and position size.
