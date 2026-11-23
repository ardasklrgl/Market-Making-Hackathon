# Stock 08 model brief

**Joined regression with a targeted interaction**

Forecast mean **£146.70**. Empirical P05–P95 **£138.54–£155.32**.

[Executed notebook](../notebooks/stock_08.ipynb) · [Model code](../stock_models.py) · [Validation code](../train_models.py) · [Full metrics](../models/forecasts.json)

## Data and modeling decision

Input consists of 15,000 labeled rows, one test row and a supplemental export keyed by uid. A one-to-one validated left join finds both m1 and m2 in 14,400 training rows and in the test row. We use that matched training population for every candidate so the export ablation compares like with like. All 12 original test clues exceed their own training ranges. The maximum observed training x2*x3 is about 6.87 and the test product is 23.57.

## Architecture and training

After the join, remove uid and test id. Fit OLS with intercept on x1, x4, m1, m2 and x2*x3. x1, x4 and both added clues enter linearly. The product is the sole contribution from x2 and x3 in the default. This compact response was chosen after exploratory residual analysis identified the interaction. Compare a joined model without it and a model without the export columns that's trained on the same 14,400 rows.

The same per-stock loader, model factory and validation routines are called from the notebook and the training CLI. After validation, each candidate is refit on all eligible labeled rows for its competition-row forecast. Recipe decisions were informed by exploratory data analysis, so the errors are exploratory comparison estimates.

## Validation and candidate comparison

Compute the product's direction at the test row. Hold out the upper decile of training products in that direction and train each candidate on the remainder. In the supplied data that is the positive product tail with 1,440 cases. The joined interaction model scores better than both ablations. The proxy tests the response nearer its training boundary. Extending the fitted relationship to a product of 23.57 remains an assumption.

Primary validation slice **Upper x2 × x3 tail** with **1,440** held-out rows. Signed bias is actual minus predicted.

| Recipe | Architecture | Test forecast | MAE | RMSE | Signed bias |
| --- | --- | ---: | ---: | ---: | ---: |
| `joined_targeted_interaction` **(default)** | OLS on x1, x4, m1, m2 and x2*x3. | £146.70 | £4.10 | £5.15 | £0.26 |
| `joined_linear` | OLS on x1, x4, m1 and m2, dropping only the interaction. | £111.30 | £4.98 | £6.18 | £3.25 |
| `unjoined_targeted_interaction` | OLS on x1, x4 and x2*x3, using the same joined-population rows. | £129.07 | £8.81 | £10.98 | £0.29 |

## Confidence and failure modes

**Moderate for the fitted signal and low to moderate for the actual extrapolation.** The export join contributes demonstrable validation value and restricting the basis avoids amplifying irrelevant clues with extreme values. The joined linear ablation alone lowers the test price from about £147 to £111. Unmodeled curvature, interaction saturation, a hidden regime for simultaneously extreme clues, or selection differences from the 600 dropped records could matter.

| P05 | P10 | P50 | P90 | P95 |
| ---: | ---: | ---: | ---: | ---: |
| £138.54 | £140.62 | £146.92 | £153.25 | £155.32 |

Structural stress scenario span **£103.14–£155.32**. The endpoints apply proxy residual quantiles to selected alternative point forecasts. The span represents sensitivity to model assumptions.

### What to test next

Check join coverage and whether price or x-feature distributions differ on unmatched records. Re-estimate the interaction slope across product bands, compare with a shrunk or saturated product, and trace the test price to each fitted term. Keep validation on the same matched rows when isolating the export effect.

## Rival behaviours to simulate

These are hypotheses for the mock contest. The centers refer to our measured model comparisons where available. Vary the behavior and size parameters around them.

| Archetype | Price model or belief | Quote and trade behavior to test |
| --- | --- | --- |
| Export-blind team | Ignore the supplemental file. The matched-row interaction ablation gives about £129 as a reference. | Assume less accurate and potentially wider quotes. Teams trained on all unmatched rows can differ from this controlled comparator. |
| Join-aware additive team | Use m1 and m2 but omit x2*x3, centering near £111. | May quote too tightly when extrapolation is assessed by a random split. Model aggressive buying from interaction-aware teams against a low ask. |
| Join-and-interaction team | Use the compact product and quote around £147. | Allow narrow and wide variants. When one becomes maker, a large cluster may sell into its bid if it sides with simpler models. |
| Tree or saturation modeler | Flatten the effect beyond training support. | Use a center between the additive and linear-extrapolation estimates, and vary risk tolerance as a separate parameter. |

Use the shared [simulation inputs](../models/README.md#rival-simulation-inputs) for quote priority, correlated estimates and position size.
