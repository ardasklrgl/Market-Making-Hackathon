# Market-making hackathon strategy

Ten rounds, ten synthetic stocks, and one hidden settlement price per round. Optimise for finishing first by settled cash, starting from £100,000. Track downside consistency separately if the announced Sortino prize is in play. Prepare the forecasts before the event, then update decisions with the live quote, bankroll, and leaderboard.

Assume other teams have AI, can fit competent tabular models, and may start from the same notebook. Similar estimates often share the same mistake. Our advantages are identifying how each dataset was generated, measuring uncertainty on cases that resemble the actual test row, and choosing when to expose capital. **Default to a trader-first quote. Compete to make the market when a defensible spread can win and the risk of taking the whole room’s trades fits our goal.**

## Part 1 — Research and price each stock

### Build a forecast before looking at the market

1. **Profile the full data in code.** Read the train and test files for the round. Check feature types, missingness, duplicates, category frequency, target distribution, feature dependence, and the test row’s position in the training distribution. Use `uid` as an identifier or join key. Fit transforms on the training portion of each split. Use the test row to decide which validation cases matter.
2. **Compare structurally different models.** Start with a simple reference such as the training median and a linear or regularised model. Then test candidates driven by the profile. Examples include sparse or latent-factor regressions, targeted nonlinear terms, category effects, and boosted trees. Fit trees as an interpolation benchmark where useful. Check explicitly what each candidate predicts outside the training range. For suspected synthetic formulas, add only terms with support from held-out residuals or feature structure.
3. **Validate for the kind of prediction we actually need.** Use common splits for comparisons and hold back a final check when tuning is extensive. Report MAE, RMSE, bias, and empirical interval coverage. Add relevant evaluations such as a rolling-day split, a category or missingness slice, or a proxy extrapolation test that fits the interior and predicts a held-out edge. A proxy test is evidence about extrapolation behaviour. Widen uncertainty when the real test row is farther out than any validation example.
4. **Get an independent frontier-model analysis.** Give GPT or another frontier model tool access to the full supplied CSVs, or the executed notebook and its outputs with the test row and diagnostic slices. Have it propose a data-generating hypothesis, fit and validate a challenger, and give its own estimate and range before seeing the primary forecast where practical. Use code to compute statistics over the full CSV rather than placing thousands of rows into a prompt. When the model only has notebook outputs, label the evidence it can actually verify and provide more slices if needed. An unsupported numerical guess has no weight.
5. **Reconcile and freeze a round card.** Compare models on the same relevant splits, inspect any disagreement at the test row, and choose the forecast with the strongest evidence. Blend when the blend improves relevant validation. Record the estimated mean, P05/P10/P50/P90/P95 or equivalent settlement scenarios, the assumptions behind them, and stress bounds where calibration is weak. Include residual noise, out-of-distribution risk, and model disagreement without treating correlated model errors as independent. Save the pre-market forecast so later quote information can be evaluated explicitly.

The forecast card should include the stock and file references, test-row diagnostics, model and validation method, errors and bias on relevant slices, challenger estimate and evidence, final forecast and uncertainty, and the main failure mode. For live work, make the point estimate and uncertainty visible at a glance. The stock 1 notebook’s £134.70 estimate and £2.99 validation RMSE are comparison values from its saved run.

### Round-by-round starting points

These checks are hypotheses to test. The data observations below come from the supplied files.

| Round | What stands out | First experiments and validation |
| --- | --- | --- |
| 1 | 20,000 rows and six features. The supplied notebook gives a linear baseline. | Reproduce it, check coefficient stability and residuals, and test whether any extra terms improve holdout performance. Include the public baseline in rival scenarios. |
| 2 | 140 rows and 100 features. All 100 test values are outside their respective training ranges. | Compare ridge, sparse regression, and low-rank regression. Inspect covariance and projected test leverage. Validate on extreme latent-score rows and stress plausible extrapolations. |
| 3 | The test `x8` is outside its training range. | Plot its conditional effect and residuals. Compare a model that can extrapolate with one that flattens at the boundary. Hold out the upper or lower tail on the test side. |
| 4 | Test `x7` is blank and training `x7` is complete. | Compare omitting `x7` with learning it from other features and propagating imputation uncertainty. Mask `x7` in validation and score the complete prediction pipeline. |
| 5 | `sector` and `exchange` are categorical, and `x3` is missing in training and in the test row. | Compare a missingness-aware linear model with categorical boosting. Score the missing-`x3` subset and the closest available category slices. |
| 6 | Five numeric inputs. | Check monotone effects, thresholds, and pairwise interactions. Compare a compact equation with boosting and inspect residuals near the test row. |
| 7 | Eight numeric inputs. | Test additive nonlinearities and selected interactions or segmented relationships. Check whether apparent regimes improve held-out errors locally. |
| 8 | All 12 test features exceed their respective training ranges on one side or the other. The extra export matches 14,400 training IDs and the test ID. | Check join uniqueness. Join `Copy of export.csv` on `uid` to add `m1` and `m2`. Compare joined and unjoined models on the same rows, validate on extreme covariates, and account for the 600 unmatched training rows. |
| 9 | Test `day` is 820. Training spans days 0–729. | Use rolling cutoffs and validation horizons approaching the 91-day gap. Compare drift, trend, and stable-feature models. Treat random-split error as an interpolation benchmark. |
| 10 | 120,000 rows with 25 numbered features plus `ticker`, `mode`, and `tier`. | Inspect category support and whether effects vary by group. Compare regularised category effects and boosting. Validate for the test ticker’s support and check the incremental signal from `x25`. |

## Part 2 — README and decision procedure for any AI assistant

### Read this before advising on a live round

- Open the [participant guide](instructions/participant_guide.pdf), [slides](instructions/presentation.pdf), and [README](README.md) for game mechanics. Use Part 1 and the latest executed round notebook or forecast card for the model. Use the current competition announcements and UI for live rules and state.
- **Quoting is mandatory for our event**, per the participant’s clarification. The guide describes it as optional. The smallest valid spread wins, with ties going to the first quote received. Quotes are sealed and final. The guide gives a penny tick, a positive bid, and at least 1p between bid and ask. Confirm any live price or spread bounds shown by the UI.
- Only the winning prices trade. The maker takes the other side of every fill. Each trader buys at the maker’s ask or shorts at the maker’s bid. The written minimum is 10 shares and the maximum notional is the lesser of current cash and £250,000, on either side. The guide describes a random 10-share trade if the deadline is missed. All positions settle at the revealed price at the end of the round. Use the live interface for entries and have the participant submit the final decision.
- The elimination wording differs between the guide and slides. Track cash and portfolio value, display both when available, and apply the live rule if confirmed. Use settled cash for round-to-round results and allow for the more restrictive outcome in stress tests while the rule is uncertain.
- Before giving exact live numbers, obtain the round and phase, available cash, standings and remaining rounds, a maximum acceptable loss for the round or a stated fallback, the forecast card, and the revealed bid and ask once trading opens. Include the team count and rival observations when available. Mark unknowns explicitly. A probable loss bound and a worst-case guarantee are different things.

### Quote phase — choose how hard to compete for maker

For a trader-first round, pick a valid spread wide enough to lose under plausible rival behaviour. Keep the bid and ask defensible if the quote wins anyway. There is no benefit to finishing second on spread, and a late submission only changes the outcome of an exact tie. Give a primary quote and, when the maker case is genuinely competitive, a second quote with the downside stated.

For a maker attempt, compare candidate spreads with actual prior winning spreads scaled by stock price or forecast uncertainty. Early on, include the starter notebook’s policy of one RMSE on either side and copycat teams quoting even tighter. Rounded prices determine the actual spread. Use an asymmetric quote when the forecast tails or likely order flow justify it. For example, use a higher ask when upside surprises and heavy buying dominate the stress scenarios. Recheck the rounded quote against live constraints.

For every candidate, model scenarios where it wins and where it loses. In a maker scenario, if total buyer volume is $Q_b$, total seller volume is $Q_s$, and settlement is $P$, calculate:

```text
maker P&L = buyer_volume × (ask − settlement)
          + seller_volume × (settlement − bid)
```

Stress one-sided flow with realistic rival sizes, including several opponents making their maximum trade. The trader cap is per team. Use both tails of the price forecast, especially high settlement after heavy buying and low settlement after heavy selling. Compare expected P&L, a bad-case loss, and the effect on first-place chances with the trader-first quote. If the result depends on balanced flow or on rivals being badly wrong, use the trader-first quote unless the standings and agreed risk budget support the gamble.

### Trade phase — infer the edge, then size it

The maker’s midpoint can add evidence when their analysis plausibly brings something our forecast missed. Its width tells us how aggressively they wanted the role. It does not calibrate their forecast. Update from the quote only with a reason, such as a pattern of accurate earlier quotes or a competing model that explains the same discrepancy. Record the estimate before and after the quote. Shared AI workflows and datasets can make a room full of prices agree for the same wrong reason.

1. With updated mean settlement `mu`, compute `long_edge = mu − ask` and `short_edge = bid − mu`. Compare expected P&L for feasible sizes, and if both edges are weak or negative, choose the lower-cost feasible 10-share trade. At equal size this is the side with the higher edge.
2. For a candidate entry price, compute `max_shares = floor(min(cash, 250000) / entry_price)`. Check both sides independently. If the 10-share minimum is unaffordable on one side, use the feasible side. If neither side is feasible, report the conflict and follow the live interface’s handling.
3. Size up only when the forecast supports it and the cost of being wrong fits the bankroll and standings. For a quick downside check, use `max(0, ask − P10)` per share for a long, or `max(0, P90 − bid)` for a short. Multiply by shares for a modeled bad-case loss. Compare with a wider stress scenario, especially when extrapolating. With a specified loss budget, cap shares by the budget divided by the stress loss per share when that loss is positive, and also by `max_shares`. If the stress case shows no loss, check whether it covers a plausible reversal before sizing up. Compare 10 shares with roughly 25%, 50%, and 100% of the risk-limited capacity, rounding to feasible integers. When the risk budget is unknown, use 10 shares as the live fallback and show larger sizes only as scenarios. If the mandatory minimum exceeds the risk budget, flag it and give the least harmful feasible minimum.
4. Recommend one side, entry, integer size, total notional, expected P&L, and bad-case and stress P&L. Use the leaderboard late in the contest. Protect a lead against plausible rival positions. If trailing, calculate what settlement and position size would actually close the gap. Check relative P&L when a leader might hold the same trade. Taking more of the same side can still leave the standings unchanged. Widen risk only when it materially improves the chance of finishing first within the agreed budget.

### Compete against likely AI-assisted opponents

Use a small set of rival behaviours in a dry run and reconsider their weights after each settlement.

| Rival behaviour | What to test |
| --- | --- |
| Starter notebook or standard model, quote centred on its estimate | Compare our forecast with their likely bias. Look for a justified discrepancy, especially in missing data, extrapolation, or the extra stock 8 file. |
| Several teams fit similar models and quote very tight | Simulate shared forecast errors and trades clustering on one side. When prices are also close to our forecast, the default is a minimum-size trade. |
| Most teams quote wide to avoid being maker | A defensible wide quote can still win. Compare the larger per-share cushion with the chance of heavy one-sided flow. |
| A strong team quotes tightly and has shown credible independent signal | Test how much a small forecast update changes the preferred side and size. Model agreement alone is weak evidence of independence. |

For offline policy comparison, run mock contests on held-out rows and test-like stress cases using the same simulated settlements and rivals for each policy. Compare trader-first, selective maker, and always-contest policies on first-place rate, final cash, and elimination rate. Include cash-dependent sizing, a shared component of forecast error, one-sided trading, and the possibility that everyone quotes wide. Stress the assumptions because observed behaviour from a few rounds will be noisy.

### Output to the participant and update after settlement

```text
Round / phase / deadline
Fair price / range / main uncertainty
Cash / rank and gap / risk budget
Quote phase: bid / ask / spread / intended role / downside if maker
Trade phase: buy or short / entry / shares / notional / expected and stress P&L
Reason: strongest evidence for this choice and what would change it
```

After settlement, record the true price, our pre-market and updated estimates, all visible quotes and their widths, the maker, observed sizes if visible, our P&L, and the new cash and standings. Compare the result with the uncertainty range and rival scenarios. Use the log to update future quote and sizing choices. Keep one surprising result in proportion to the small sample of ten rounds.
