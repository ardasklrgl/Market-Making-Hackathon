# Stock 10 model brief

**Neural network with ticker-prefix features**

Forecast mean **£562.32**. Empirical P05–P95 **£545.54–£579.95**.

[Executed notebook](../notebooks/stock_10.ipynb) · [Model code](../stock_models.py) · [Validation code](../train_models.py) · [Full metrics](../models/forecasts.json)

## Data and modeling decision

There are 120,000 labeled rows. The test ticker WXM-7382B is unseen, but 4,558 training rows share WXM and mode B. Many full ticker strings are rare or unique. The prefix carries repeated group information. x23 is close to a duplicate of x1. A matched comparison adds x25 to the quadratic recipe and shows almost no change on the evaluated slice.

## Architecture and training

Keep x1–x22, x24 and numeric tier. Derive ticker prefix as the text before the first hyphen and discard the full ticker string. Standardize the 24 numeric features within the fit and one-hot encode prefix and mode, using zero indicators for unknown categories. The MLP has hidden layers with 64 and 32 ReLU units and a scalar linear output. It minimizes squared error with Adam, an initial learning rate of 0.001 and L2 alpha 0.0001. A target wrapper standardizes price for fitting and returns predictions in pounds. Batch size is 512, the seed is 1701, and the epoch cap is 140. Early stopping uses a 10% internal validation split, a patience parameter of eight epochs and a score tolerance of 0.0001.

The same per-stock loader, model factory and validation routines are called from the notebook and the training CLI. After validation, each candidate is refit on all eligible labeled rows for its competition-row forecast. Recipe decisions were informed by exploratory data analysis, so the errors are exploratory comparison estimates.

## Validation and candidate comparison

Train on 80% and evaluate on 20% using the same outer split for all candidates. Report overall holdout errors and the 919 rows sharing WXM and mode B. The MLP has about £10.88 RMSE there, versus roughly £20 for the quadratic recipes. Its early-stop validation is internal to each model fit. The matched x25 comparison evaluates the quadratic models. A dedicated ablation would measure x25's contribution to the MLP.

Primary validation slice **Test prefix WXM and mode B** with **919** held-out rows. Signed bias is actual minus predicted.

| Recipe | Architecture | Test forecast | MAE | RMSE | Signed bias |
| --- | --- | ---: | ---: | ---: | ---: |
| `mlp_with_prefix` **(default)** | Scaled numeric features and one-hot context, target scaling and a 64→32 ReLU MLP. | £562.32 | £8.99 | £10.88 | £0.70 |
| `quadratic_mode_slopes` | Ridge alpha 20 on degree-two numeric features, prefix/mode indicators and mode-specific linear slopes. | £536.24 | £15.13 | £20.10 | £0.58 |
| `quadratic_mode_slopes_with_x25` | Same ridge recipe with x25/1000 added to the numeric basis and mode slopes. | £536.07 | £15.12 | £20.10 | £0.59 |
| `linear_with_prefix` | Ridge alpha 20 on degree-one numeric features and prefix/mode indicators with shared slopes. | £562.18 | £21.02 | £26.60 | £0.70 |

### Additional validation slices

| Slice | Rows | MAE | RMSE | Signed bias |
| --- | ---: | ---: | ---: | ---: |
| Random holdout | 24,000 | £8.86 | £10.69 | £0.71 |

## Confidence and failure modes

**Moderately high on relative performance and moderate on the exact £562 forecast.** The closest measured group has plenty of examples and the MLP's error advantage is substantial. The exact ticker is still unseen. If suffixes, digits or interactions carry a ticker-specific signal, the prefix-only design leaves it out. Seed sensitivity and unmodeled distribution shifts still need testing.

| P05 | P10 | P50 | P90 | P95 |
| ---: | ---: | ---: | ---: | ---: |
| £545.54 | £548.59 | £563.03 | £576.60 | £579.95 |

### What to test next

Repeat across neural seeds and compare a prefix-aware boosted tree challenger and an MLP x25 ablation on identical folds. Verify whether the ticker suffix or digits improve out-of-fold errors for WXM and mode B without leaking full ticker identity. Inspect same-prefix residual spread conditional on tier and covariate proximity.

## Rival behaviours to simulate

These are hypotheses for the mock contest. The centers refer to our measured model comparisons where available. Vary the behavior and size parameters around them.

| Archetype | Price model or belief | Quote and trade behavior to test |
| --- | --- | --- |
| Full-ticker encoder | Treat the exact ticker as unknown and revert to global categorical effects. | Sweep prices toward the broader population estimate. Simulate narrow quotes based on aggregate holdout scores that miss the relevant subgroup. |
| Feature-engineering ridge team | Decode prefix and mode with polynomial features, possibly near £536. | Use its larger group error for width, or quote tightly if it expects overlap from rival baselines. |
| Flexible learner team | Use a prefix-aware MLP, boosted ensemble or a different nonlinear model. | Model partly shared forecast errors and separate model-family offsets. If centers converge, expect tight quotes and minimum trades. |
| Ticker format specialist | Test prefix, suffix, digit blocks, tier and x25 for conditional effects. | Sweep a distinct center only where its evidence supports one. Compare how a stronger or weaker group signal changes intended size. |

Use the shared [simulation inputs](../models/README.md#rival-simulation-inputs) for quote priority, correlated estimates and position size.
