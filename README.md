# Market Making Hackathon

This repo contains the data, modeling code and competition strategy for a ten-round market-making game. Each round has one synthetic stock with a hidden settlement price. Teams estimate that price from the supplied data, submit a bid and ask, then either make the market or trade against the winning quote. Teams start with **£100,000**. Settled results carry forward, and the highest portfolio value after the final settlement wins. AI assistants are allowed.

[Competition site](https://marketmaking-hackathon.onrender.com) · [Participant guide](instructions/participant_guide.pdf) · [Setup](#set-up-the-repo-from-scratch) · [Instructions for agents](#instructions-for-agents)

## Start working on a round

1. Find your stock in the [forecast table](#current-model-forecasts). Open its executed notebook for the data checks and plots, then read its model brief for the candidate comparisons, failure modes and likely rival behaviour. Both are readable before installing Python.
2. Use the [CSV files](datasets/) and [shared model code](stock_models.py) to reproduce or challenge the forecast. Compare models on the same validation cases and record what changes at the actual test row. The [setup steps](#set-up-the-repo-from-scratch) include a one-round smoke test.
3. Use [strategy.md](strategy.md) to turn the forecast into a quote or trade decision once the round state is known. Keep the pre-market forecast and any later revision for comparison after settlement.

For a two-person split, **Person 1 takes stocks 1, 2, 5, 7 and 8** and **Person 2 takes stocks 3, 4, 6, 9 and 10**. Start with the assumption-sensitive rounds 2 and 8 for Person 1, and 6 and 9 for Person 2.

## Repository map

| Path | What it does |
| --- | --- |
| [README.md](README.md) | Entry point for the rules, data, current forecasts and local setup. |
| [strategy.md](strategy.md) | Detailed forecasting workflow and competition playbook. Covers challenger models, uncertainty, quoting, trade sizing, rival simulations and settlement logging. |
| [instructions/participant_guide.pdf](instructions/participant_guide.pdf) | Organiser's written rules, worked examples and scoring. |
| [instructions/presentation.pdf](instructions/presentation.pdf) | Organiser's slides explaining the event and the round workflow. |
| [datasets/](datasets/) | Ten training CSVs with labeled historical examples, ten one-row test CSVs, and an extra export for stock 8. |
| [datasets/Copy of export.csv](datasets/Copy%20of%20export.csv) | Supplemental stock 8 features `m1` and `m2`, keyed by `uid`. |
| [notebooks/01_getting_started_stock_1.ipynb](notebooks/01_getting_started_stock_1.ipynb) | Organiser's beginner walkthrough for fitting and quoting stock 1. |
| [notebooks/](notebooks/) | `stock_01.ipynb` through `stock_10.ipynb` are executed walkthroughs of our models, with training and validation outputs, plots and commentary. [stock1.ipynb](notebooks/stock1.ipynb) is an imports-only scratch notebook. |
| [modelguides/](modelguides/) | `stock_01.md` through `stock_10.md` document the recipes, baselines, evaluation slices, assumptions and rival archetypes for each stock. |
| [models/README.md](models/README.md) | Index of the notebooks and briefs, with details on scenario ranges, rival simulation inputs and loading fitted models. |
| [models/forecasts.json](models/forecasts.json) | Machine-readable forecasts, validation counts, MAE, RMSE, signed bias, empirical quantiles and candidate comparisons. |
| [models/](models/) | `stock_01.joblib` through `stock_10.joblib` store the selected fitted estimators and their preprocessing. |
| [stock_models.py](stock_models.py) | Shared data loader, feature transforms and candidate-model recipes. |
| [train_models.py](train_models.py) | CLI to fit and compare the recipes, validate them and save the estimators and forecasts. |
| [requirements.txt](requirements.txt) | Python dependencies for training and notebooks. |

## How a round works

1. **Quote.** Submit a sealed bid and ask, each to the penny, with a positive bid and at least £0.01 between them. Treat quoting as mandatory for this event under the participant clarification in [strategy.md](strategy.md).
2. **Select the maker.** The smallest valid spread wins. Ties go to the earliest quote received. The winning team takes the other side of every trade at its posted prices.
3. **Trade.** Each other team buys at the winning ask or shorts at the winning bid. The written rules set a 10-share minimum and cap trade notional at the lesser of available cash and £250,000. The guide describes a random 10-share trade after a missed deadline.
4. **Settle.** The organiser reveals the stock's true price and pays out positions. Use the live competition announcements and interface for phase deadlines, rule clarifications and elimination criteria.

## The data and exploratory findings

Each `datasets/stock_<k>_train.csv` contains labeled examples with a target column called `price`, in pounds. The paired `stock_<k>_test.csv` contains one row whose price is revealed at settlement. The anonymised feature columns differ by stock. `uid` identifies records and is useful as a join key. The test-only `id` names the stock. Blank cells represent missing values.

The price statistics below describe the **raw labeled training data**. Feature counts exclude identifiers and the target. The standard deviation measures how dispersed the historical prices are across rows.

| Stock | Training rows | Raw features | Median price | Price SD | Min–max price | Main exploratory finding |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 20,000 | 6 | £125.26 | £14.62 | £71.25–£177.57 | Six numeric clues. `x1`–`x4` explain most of the signal linearly. All test inputs fall within their individual training ranges. |
| 2 | 140 | 100 | £75.76 | £13.95 | £40.77–£125.50 | Groups of ten columns are correlated. All 100 raw test features are outside their individual training ranges. The combined deviation from the group means is 32.45 versus a training maximum of 7.19. |
| 3 | 40,000 | 10 | £278.82 | £10.22 | £246.41–£313.87 | Errors from a linear fit show curvature and interactions among the early features. Test `x8` is 3.70 against a training range of about 0–1, with little evidence of an `x8` effect inside that range. |
| 4 | 30,000 | 7 | £63.49 | £12.02 | £6.18–£120.19 | `x7` closely tracks price in training and is blank at test time. The remaining clues are much more precise near `x5 = 0`. Test `x5` has magnitude 0.0354. |
| 5 | 50,000 | 8 | £113.15 | £20.28 | £39.93–£184.37 | Six numeric features plus `sector` and `exchange`. `x3` is blank in 8,506 training rows and in the test row. Test sector S10 has 38 examples, with two matching its exchange and missingness pattern. |
| 6 | 25,000 | 5 | £562.14 | £83.51 | £355.48–£734.67 | Training `x3` occupies two bands, roughly 4–10 and 34–40. The test value, 21.395, sits inside the unobserved gap. The observed slopes support a curved continuation. |
| 7 | 30,000 | 8 | £57.53 | £810.49 | £1.00–£9,048.62 | The price distribution has two regimes. Ordinary labels end at £148.39. A separate group of 613 labels starts at £2,814.28. The tail dominates the training standard deviation. |
| 8 | 15,000 | 12 | £79.87 | £11.01 | £32.86–£124.20 | The export joins by `uid` to 14,400 labeled rows and the test row. All 12 original test features are outside their individual ranges. Test `x2 × x3` is 23.57 versus a training maximum of 6.87. |
| 9 | 60,000 | 8 | £118.72 | £14.51 | £78.71–£178.63 | Seven numeric clues plus `day`. Training covers days 0–729 and the test row is day 820. The data shows a weekly pattern, a drifting `x2` effect and a level shift around day 600. |
| 10 | 120,000 | 28 | £523.61 | £34.84 | £331.64–£680.27 | 25 numbered clues plus `ticker`, `mode` and `tier`. The exact test ticker is unseen. Its WXM prefix and mode B occur together in 4,558 training rows. |

## Current model forecasts

These are the saved point forecasts from [models/forecasts.json](models/forecasts.json), rounded to the penny. **RMSE** is the root mean squared prediction error on the validation slice shown. The **P05–P95** range is based on the distribution of errors on held-out rows or, for stock 7, the fitted mixture. It depends on the chosen model and validation slice. Use the briefs to judge how well those assumptions transfer to the test row.

| Stock | Selected model | Forecast | P05–P95 | RMSE and validation slice | Files |
| --- | --- | ---: | ---: | --- | --- |
| 1 | Four-feature linear regression | £134.71 | £129.74–£139.64 | £3.00 on random holdout | [Notebook](notebooks/stock_01.ipynb) · [Brief](modelguides/stock_01.md) |
| 2 | Block-factor regression with sparse deviations | £94.82 | £86.61–£104.32 | £6.02 on 28 rows with high within-block deviation | [Notebook](notebooks/stock_02.ipynb) · [Brief](modelguides/stock_02.md) |
| 3 | Targeted quartic regression | £292.01 | £287.19–£296.89 | £2.99 on the observed upper `x8` tail | [Notebook](notebooks/stock_03.ipynb) · [Brief](modelguides/stock_03.md) |
| 4 | Variance-weighted regression without `x7` | £69.02 | £67.98–£69.97 | £0.60 on low-magnitude `x5` rows, £7.11 overall | [Notebook](notebooks/stock_04.ipynb) · [Brief](modelguides/stock_04.md) |
| 5 | Ridge with sector-specific `x1` slopes | £137.65 | £132.22–£142.82 | £3.08 on held-out S10 predictions | [Notebook](notebooks/stock_05.ipynb) · [Brief](modelguides/stock_05.md) |
| 6 | Quadratic in `x3` | £905.70 | £896.25–£915.76 | £5.94 at the observed inner edges of the gap | [Notebook](notebooks/stock_06.ipynb) · [Brief](modelguides/stock_06.md) |
| 7 | Ordinary-price regression plus an upper-tail mixture | £173.05 mean, £57.22 ordinary regime | £51.59–£64.57 | £4.10 in the ordinary regime | [Notebook](notebooks/stock_07.ipynb) · [Brief](modelguides/stock_07.md) |
| 8 | Joined regression with `x2 × x3` | £146.70 | £138.54–£155.32 | £5.15 on the observed upper interaction tail | [Notebook](notebooks/stock_08.ipynb) · [Brief](modelguides/stock_08.md) |
| 9 | Time trend, weekly effects, drifting slope and level shift | £162.86 | £158.84–£170.34 | £3.90 on rolling 75–89-day forecasts | [Notebook](notebooks/stock_09.ipynb) · [Brief](modelguides/stock_09.md) |
| 10 | Two-layer neural network with ticker-prefix features | £562.32 | £545.54–£579.95 | £10.88 on WXM-prefix and mode-B validation rows | [Notebook](notebooks/stock_10.ipynb) · [Brief](modelguides/stock_10.md) |

**Stress cases.** Stock 6's boosted-tree candidate gives **£686.54**, compared with **£905.70** under the quadratic. Stock 8's model with the export and without the interaction gives **£111.30**. These discrepancies show how assumptions about unobserved inputs can dominate the measured validation error. The [structural scenarios](models/README.md#extrapolation-scenarios) cover stocks 2, 6, 8 and 9.

For **stock 7**, the mixture uses the observed **2.04%** tail frequency and **£5,726.15** average tail price. Most mixture outcomes fall in the ordinary regime, so the central interval leaves out these upper-tail losses for a short. Carry a separate high-price scenario when sizing.

## Set up the repo from scratch

You need Git, Python 3.12 (the version used for the saved models), and access to the GitHub repository. On macOS or Linux, run:

```bash
git clone https://github.com/ardasklrgl/Market-Making-Hackathon.git
cd Market-Making-Hackathon
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab notebooks/stock_01.ipynb
```

On Windows PowerShell, run the same clone and `cd` commands, then create and use the environment directly:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\jupyter.exe lab notebooks/stock_01.ipynb
```

From the repository root, try one training run. The output directory keeps experimental results alongside the checkout:

```bash
python train_models.py --stock 1 --output-dir ../marketmaking-runs/stock-01
```

With the Windows environment above, use `.\.venv\Scripts\python.exe` in place of `python`. The smoke test prints the stock 1 candidate forecasts and writes `forecasts.json` and `stock_01.joblib` to the chosen folder. Use `python train_models.py` to retrain all ten into `models/`, or `--stock 6 --candidate cubic_x3` to select a specific contender. For loading the checked-in joblib files, match the recorded scikit-learn version (1.9.1). Retrain from the CSVs if your installed version differs.

## Instructions for agents

**Goal.** Maximise the team's chance of finishing first in this synthetic competition. Forecasting is one input. Quote selection, being assigned the maker role, trade size and current standings can matter just as much. [strategy.md](strategy.md) is the detailed playbook.

1. **Read the evidence for the round.** Check the contest rules, test row, notebook, brief and [saved forecast](models/forecasts.json). For an independent challenger, start with the raw CSVs where practical and record your estimate before opening the saved forecast. Profile all relevant CSV rows when you can run code. If working from notebook outputs, say which checks and data you could verify.
2. **Give the user a forecast they can act on.** Record the pre-market estimate, validation slice and size, errors, plausible settlement range and the assumption most likely to fail. Evaluate challengers on the same relevant splits, with transformations fit inside each training fold. Include structural stress scenarios when the row falls outside observed support, and carry the stock 7 tail separately from its ordinary range.
3. **Quote for the intended role.** Default to a trader-first quote with a defensible spread if it wins unexpectedly. Compete for maker when the estimated benefit justifies taking the other side of everybody else's trades. Evaluate one-sided buying and selling, possible spread ties, the cash-dependent size of rival orders and correlated rival errors. The starter notebook and stock briefs provide examples of plausible rival approaches.
4. **After the winning quote, compare both sides and feasible sizes.** With forecast mean `mu`, per-share edge is `mu - ask` for a buy and `bid - mu` for a short. Under the written notional cap, maximum shares are `floor(min(cash, 250000) / entry_price)`. Test size against an agreed loss budget, adverse settlement scenarios and the standings. When the risk budget is unknown or both edges are weak, use the least harmful feasible 10-share trade as the default. Update the forecast from the quote only when there is a specific reason to credit the information it conveys.
5. **Report a decision for the participant to submit.** Check round, phase, deadline, available cash, standings, loss budget and live bid/ask as applicable. Flag unknowns and rule conflicts. Give the intended role and rounded spread for a quote, or side, entry, shares, notional, expected P&L and stress P&L for a trade. After settlement, log the realised price, visible quotes and orders, P&L and updated standings for the next round.

For a maker stress check, a buyer trades at the ask and a seller trades at the bid. Use the same settlement price for everyone in a scenario.

```text
maker P&L = buyer shares × (ask − settlement)
          + seller shares × (settlement − bid)
```
