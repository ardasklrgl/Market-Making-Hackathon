# First-pass stock models

Each of the ten fitted models estimates the hidden settlement price for its supplied test row. The forecast column gives the model mean. P05–P95 comes from held-out residuals on the validation slice shown, with a mixture calculation for stock 7. For extrapolating stocks, the slice gives the closest available check on the modeled relationship and the interval inherits that relationship. Model recipes were informed by exploratory analysis of the supplied data. Treat the error metrics as first-pass estimates.

Open the notebook for an annotated walkthrough and plots. Each brief gives the exact model and challenger architectures, the validation design, what might break the forecast, and possible rival behaviour.

| Stock | Notebook | Model brief | Forecast | Empirical P05–P95 | Validation slice | Rows | RMSE |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| 1 | [Notebook](../notebooks/stock_01.ipynb) | [Four-clue linear regression](../modelguides/stock_01.md) | £134.71 | £129.74–£139.64 | Random holdout | 4,000 | £3.00 |
| 2 | [Notebook](../notebooks/stock_02.ipynb) | [Block factors and deviations](../modelguides/stock_02.md) | £94.82 | £86.61–£104.32 | High within-block deviation | 28 | £6.02 |
| 3 | [Notebook](../notebooks/stock_03.ipynb) | [Targeted quartic regression](../modelguides/stock_03.md) | £292.01 | £287.19–£296.89 | Upper x8 tail | 4,004 | £2.99 |
| 4 | [Notebook](../notebooks/stock_04.ipynb) | [Missing proxy and variance weighting](../modelguides/stock_04.md) | £69.02 | £67.98–£69.97 | Small absolute x5 | 713 | £0.60 |
| 5 | [Notebook](../notebooks/stock_05.ipynb) | [Ridge with sector-specific slopes](../modelguides/stock_05.md) | £137.65 | £132.22–£142.82 | Test sector S10 | 38 | £3.08 |
| 6 | [Notebook](../notebooks/stock_06.ipynb) | [Quadratic across an unobserved gap](../modelguides/stock_06.md) | £905.70 | £896.25–£915.76 | Inner edges of x3 gap | 6,251 | £5.94 |
| 7 | [Notebook](../notebooks/stock_07.ipynb) | [Central regression and an upper tail](../modelguides/stock_07.md) | £173.05 | £51.59–£64.57 | Ordinary-price regime | 5,878 | £4.10 |
| 8 | [Notebook](../notebooks/stock_08.ipynb) | [Joined regression with an interaction](../modelguides/stock_08.md) | £146.70 | £138.54–£155.32 | Upper x2 × x3 tail | 1,440 | £5.15 |
| 9 | [Notebook](../notebooks/stock_09.ipynb) | [Time trend and a detected level shift](../modelguides/stock_09.md) | £162.86 | £158.84–£170.34 | Rolling 75–89-day horizons | 6,179 | £3.90 |
| 10 | [Notebook](../notebooks/stock_10.ipynb) | [Neural network with ticker prefixes](../modelguides/stock_10.md) | £562.32 | £545.54–£579.95 | Test prefix WXM and mode B | 919 | £10.88 |

Stock 7's ordinary-price forecast is **£57.22**. The mixture assigns a **2.04%** probability to a high-price regime with an average of £5,726.15 and a conditional P95 of £7,071.15. A five-fold logistic model for identifying that regime achieved an AUC of 0.51, near chance. The table's RMSE measures the ordinary-price model.

## Rival simulation inputs

Use the archetype tables in the briefs to define possible opponents. Start with the listed candidate prices as anchors, then vary assumptions about the teams and the hidden settlement independently. Use the [competition strategy](../strategy.md) for live constraints and settlement formulas.

| Input | What to vary |
| --- | --- |
| Rival forecast | Start at the archetype's candidate forecast where available. Add a shared error among teams using the same starter or model family, plus a smaller team-specific error. Vary the mix of archetypes and their width assumptions across trials. |
| Quote intent | Try a maker seeker with a thin spread, a notebook copier using its own validation RMSE on either side, and a trader-first team with a wide valid spread. Vary arrival order and round to pennies before selecting the narrowest quote. Exact ties go to the first submission. |
| Trade direction and size | Once the winning quote is known, compare each rival's forecast with the ask and bid. Model minimum-size, risk-limited and cash-capped variants. Let expected loss and tail risk affect position size. Record concentrations of buyers and sellers for the maker. |
| Settlement | Draw one settlement shared by all teams. For stocks 2, 6, 8 and 9, vary the structural scenario alongside within-scenario noise. For stock 7, draw the ordinary or upper-tail regime once per round and vary what each team believes its probability is. |
| Comparison | Reuse the same rival roster, submissions and settlements when comparing policies. Track total settled cash, first-place frequency, large maker losses and elimination where applicable. Treat scenario weights as inputs to sweep until there are observed rival quotes or fills. |

## Extrapolation scenarios

The ranges below combine selected alternative forecasts with empirical residual quantiles. They express model sensitivity, with no probability assigned.

| Stock | Scenario range |
| --- | ---: |
| 2 | £66.63–£104.32 |
| 6 | £677.09–£915.79 |
| 8 | £103.14–£155.32 |
| 9 | £150.72–£170.34 |

- **Stock 2.** The test row has a within-block deviation norm of 32.45. The largest observed training norm is 7.19.
- **Stock 3.** The forecast excludes x8 because it showed little evidence of a price effect in training. Its test value is 3.70 and its training maximum is 1.00.
- **Stock 5.** The test sector has 38 rows, of which five lack x3 and two match both the exchange and missing-x3 condition. The forecast uses the sector's estimated x1 slope and shared effects for the remaining clues.
- **Stock 6.** The test x3 is 21.395, in a gap from 10.00 to 34.00. Quadratic and cubic fits agree near £905.70. A boosted tree yields £686.54 and error of £49.37 at the inner edges.
- **Stock 8.** The joined export adds m1 and m2 for 14,400 training rows and the test row. The fitted interaction extrapolates from an observed maximum x2 × x3 of 6.87 to 23.57.
- **Stock 9.** The model found a level shift at day 600. Some validation windows include a shift that was still in the future when the model was fitted.

## Reproduce or replace a model

Run these commands from the project folder. The supplied competition CSVs go in `datasets/`.

```bash
python -m pip install -r requirements.txt
jupyter lab notebooks/stock_01.ipynb
python train_models.py
python train_models.py --stock 6 --candidate cubic_x3
```

`stock_models.py` defines the candidate architectures, with the default listed first for each stock. The single-stock command updates that stock's saved estimator and forecast. Use `--output-dir` to keep an experiment in a separate directory.

`forecasts.json` contains the model comparisons, MAE, RMSE, signed bias, validation counts, and empirical price quantiles. The `stock_01.joblib` through `stock_10.joblib` files store the fitted preprocessing and estimator. Training and reload checks used Python 3.12 and scikit-learn 1.9.1. Use the same scikit-learn version to load the supplied files, or retrain in your environment.

```python
import joblib
from stock_models import load_stock

_, _, test = load_stock(8)
saved = joblib.load("models/stock_08.joblib")
print(saved["estimator"].predict(test)[0])
```
