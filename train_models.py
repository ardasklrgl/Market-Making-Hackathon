"""Train, validate, and serialize the stock models. Run from the project folder."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, train_test_split
from threadpoolctl import threadpool_limits

from stock_models import DATA_DIR, SEED, block_coordinates, candidate_models, load_stock

MODEL_DIR = Path(__file__).resolve().parent / "models"
QUANTILES = {"p05": 0.05, "p10": 0.10, "p50": 0.50, "p90": 0.90, "p95": 0.95}

PRIMARY_SLICES = {
    2: "large_block_deviations",
    3: "upper_x8_tail",
    4: "small_absolute_x5",
    5: "test_sector",
    6: "inner_gap_edges",
    7: "central_price_regime",
    8: "large_signed_interaction",
    9: "75_to_89_days_ahead",
    10: "test_prefix_and_mode",
}

NOTES = {
    1: "Simple linear signal. The starter notebook's six-clue linear model is the comparison.",
    2: "Only 140 rows. The test row's within-block deviations are much larger than training. "
       "Validation on the most extreme available rows is a proxy. The stress range also reflects "
       "ridge, sparse regression, and PCA forecasts.",
    3: "The quartic models x1/x2 jointly and x3 quadratically. x8 is far beyond the observed range "
       "and is excluded because the training data showed little evidence of a price effect.",
    4: "Test x7 is missing. The model uses clues available at prediction time. The test x5 is near "
       "zero, where the available-clue regression has much smaller residuals.",
    5: "The x1 slope varies by sector. S10 has 38 observations, five with x3 missing and two also "
       "on NYSE. The interval uses the full S10 out-of-fold residuals.",
    6: "Test x3 lies inside the unobserved interval between roughly 10 and 34. "
       "The forecast assumes the fitted quadratic continues across that gap. "
       "Validation at the inner edges tests closer points. The tree forecast in the stress range "
       "illustrates sensitivity to the curvature assumption.",
    7: "The point forecast is the mean of the two-regime mixture. The central forecast describes "
       "the ordinary-price regime. The model uses the training tail frequency at the test row. "
       "Even a 90% interval can miss this rare, high-price regime.",
    8: "Joined 14,400 training rows and the test row to the export. All 12 numbered test clues "
       "exceed their training ranges. Validation on large positive x2*x3 is a proxy for the "
       "model's dominant extrapolation. The stress range includes the joined linear ablation.",
    9: "The test day is 91 days ahead of training. The model uses day-of-week effects, an x2 slope "
       "that varies with time, and a level shift detected using only training days in each fold.",
    10: "The exact ticker is unseen. Its prefix and mode are both supported. The MLP uses the ticker "
        "prefix, mode and tier, and drops near-duplicate x23. A matched quadratic comparison tests x25.",
}


def validation_folds(stock, x, test):
    rows = np.arange(len(x))
    if stock == 2:
        folds = [("five_fold", learn, check) for learn, check in KFold(
            5, shuffle=True, random_state=SEED
        ).split(rows)]
        _, deviations = block_coordinates(x)
        extreme = np.linalg.norm(deviations, axis=1) >= np.quantile(
            np.linalg.norm(deviations, axis=1), 0.8
        )
        return folds + [("large_block_deviations", rows[~extreme], rows[extreme])]
    if stock == 3:
        tail = x.x8 >= x.x8.quantile(0.9)
        return [("upper_x8_tail", rows[~tail], rows[tail])]
    if stock == 5:
        return [("five_fold", learn, check) for learn, check in StratifiedKFold(
            5, shuffle=True, random_state=SEED
        ).split(rows, x.sector)]
    if stock == 6:
        left_edge = x.x3 < test.x3.iloc[0]
        left_cutoff = x.loc[left_edge, "x3"].quantile(0.75)
        right_cutoff = x.loc[~left_edge, "x3"].quantile(0.25)
        inner_edges = x.x3.between(left_cutoff, right_cutoff)
        return [("inner_gap_edges", rows[~inner_edges], rows[inner_edges])]
    if stock == 8:
        interaction = x.x2 * x.x3
        direction = np.sign(test.x2.iloc[0] * test.x3.iloc[0])
        tail = direction * interaction >= (direction * interaction).quantile(0.9)
        return [("large_signed_interaction", rows[~tail], rows[tail])]
    if stock == 9:
        return [
            ("75_to_89_days_ahead", rows[x.day <= cutoff],
             rows[x.day.between(cutoff + 75, cutoff + 89)])
            for cutoff in (270, 440, 550, 579, 640)
        ]
    learn, check = train_test_split(rows, test_size=0.2, random_state=SEED)
    return [("random_holdout", learn, check)]


def validation_slices(stock, x, test, errors):
    if stock == 4:
        return {"small_absolute_x5": errors.loc[x.x5.abs() <= 0.125]}
    if stock == 5:
        sector = x.sector == test.sector.iloc[0]
        missing = x.x3.isna()
        same_exchange = x.exchange == test.exchange.iloc[0]
        return {
            "test_sector": errors.loc[sector],
            "missing_x3": errors.loc[missing],
            "test_sector_and_missing_x3": errors.loc[sector & missing],
            "test_sector_exchange_and_missing_x3": errors.loc[sector & missing & same_exchange],
        }
    if stock == 10:
        prefixes = x.ticker.str.split("-", n=1).str[0]
        prefix = test.ticker.iloc[0].split("-", 1)[0]
        same_group = (prefixes == prefix) & (x["mode"] == test["mode"].iloc[0])
        return {"test_prefix_and_mode": errors.loc[same_group]}
    return {}


def metrics(residual):
    if len(residual) == 0:
        return {"n": 0}
    return {
        "n": len(residual),
        "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "bias_actual_minus_predicted": float(residual.mean()),
    }


def validate(stock, model, x, y, test, folds):
    errors = {}
    fold_details = []
    for label, learn, check in folds:
        fitted = clone(model).fit(x.iloc[learn], y.iloc[learn])
        actual = y.iloc[check]
        predictions = fitted.predict(x.iloc[check])
        residual = actual - predictions
        errors.setdefault(label, []).append(residual)
        fold = {"slice": label, "train_rows": len(learn), **metrics(residual)}
        if stock in (2, 9):
            fold["competition_row_prediction"] = float(fitted.predict(test)[0])
        if stock == 9:
            fold["last_training_day"] = int(x.day.iloc[learn].max())
            fold["detected_change_day"] = fitted.change_day_
        if stock == 7:
            # This residual series measures the ordinary regime's conditional model.
            central = actual < fitted.tail_threshold
            center_errors = actual[central] - fitted.predict_center(x.loc[actual[central].index])
            errors.setdefault("central_price_regime", []).append(center_errors)
        fold_details.append(fold)
    groups = {label: pd.concat(parts) for label, parts in errors.items()}
    base = next(iter(groups.values()))
    groups.update(validation_slices(stock, x, test, base))
    return groups, fold_details


def quantiles_from_residuals(stock, fitted, test, prediction, residuals):
    probabilities = list(QUANTILES.values())
    if stock != 7:
        return dict(zip(QUANTILES, prediction + np.quantile(residuals, probabilities)))
    center = float(fitted.predict_center(test)[0])
    body = np.maximum(1, center + residuals.to_numpy())
    tail = fitted.tail_prices_
    tail_share = fitted.tail_probability_
    values = np.concatenate([body, tail])
    weights = np.repeat(
        [(1 - tail_share) / len(body), tail_share / len(tail)], [len(body), len(tail)]
    )
    order = np.argsort(values)
    positions = np.searchsorted(weights[order].cumsum(), probabilities)
    return dict(zip(QUANTILES, values[order[positions]]))


def estimated_coverage(residuals):
    """Estimate P05–P95 coverage by checking a separate half of the held-out residuals."""
    if len(residuals) < 100:
        return None
    calibration, assessment = train_test_split(residuals, test_size=0.5, random_state=SEED)
    low, high = calibration.quantile([0.05, 0.95])
    return float(assessment.between(low, high).mean())


def data_diagnostics(stock, x, test):
    t = test.iloc[0]
    numeric = x.select_dtypes(include="number")
    observed = t[numeric.columns].dropna()
    outside = [
        column for column, value in observed.items()
        if value < numeric[column].min() or value > numeric[column].max()
    ]
    categories = x.select_dtypes(exclude="number")
    details = {
        "outside_training_range": outside,
        "missing_test_features": t[t.isna()].index.tolist(),
        "matching_train_rows_for_each_test_category": {
            column: int(x[column].eq(t[column]).sum()) for column in categories
        },
    }
    if stock == 2:
        _, train_deviations = block_coordinates(x)
        _, test_deviations = block_coordinates(test)
        details["block_deviation_norm"] = {
            "train_max": float(np.linalg.norm(train_deviations, axis=1).max()),
            "test": float(np.linalg.norm(test_deviations)),
        }
    if stock == 6:
        details["x3_gap"] = [
            float(x.loc[x.x3 < t.x3, "x3"].max()), float(x.loc[x.x3 > t.x3, "x3"].min())
        ]
    if stock == 8:
        details["x2_times_x3"] = {"train_max": float((x.x2 * x.x3).max()), "test": float(t.x2 * t.x3)}
    if stock == 9:
        details["test_horizon_days"] = int(t.day - x.day.max())
    if stock == 10:
        details["test_ticker_prefix"] = t.ticker.split("-", 1)[0]
        details["matching_train_rows_for_test_prefix_and_mode"] = int(
            (x.ticker.str.startswith(details["test_ticker_prefix"] + "-") & x["mode"].eq(t["mode"])).sum()
        )
    return details


def fit_stock(stock, data_dir, out_dir, candidate_name=None):
    x, y, test = load_stock(stock, data_dir)
    folds = validation_folds(stock, x, test)
    candidates = candidate_models(stock)
    name = candidate_name or next(iter(candidates))
    if name not in candidates:
        raise ValueError(f"Stock {stock} candidates: {', '.join(candidates)}")
    primary_slice = PRIMARY_SLICES.get(stock, folds[0][0])
    results = {}
    for option, model in candidates.items():
        groups, fold_metrics = validate(stock, model, x, y, test, folds)
        fitted = model.fit(x, y)
        prediction = float(fitted.predict(test)[0])
        results[option] = {
            "prediction": prediction,
            "validation": {label: metrics(resid) for label, resid in groups.items()},
            "folds": fold_metrics,
        }
        check = results[option]["validation"][primary_slice]
        print(f"  {option:<38} estimate £{prediction:,.2f}  RMSE £{check['rmse']:,.2f}", flush=True)
        if option == name:
            selected_model = fitted
            selected_prediction = prediction
            selected_residuals = groups[primary_slice]

    quantiles = quantiles_from_residuals(
        stock, selected_model, test, selected_prediction, selected_residuals
    )
    coverage = estimated_coverage(selected_residuals)
    coverage_type = "conditional_on_central_regime" if stock == 7 else primary_slice
    result = {
        "stock": stock,
        "model": name,
        "training_rows": len(x),
        "prediction": selected_prediction,
        "primary_validation_slice": primary_slice,
        "validation": results[name]["validation"],
        "empirical_quantiles": quantiles,
        "p05_p95_proxy_coverage": coverage,
        "coverage_slice": coverage_type,
        "diagnostics": data_diagnostics(stock, x, test),
        "candidates": results,
        "notes": NOTES[stock],
    }
    stress_candidates = {
        2: list(candidates),
        6: list(candidates),
        8: ["joined_targeted_interaction", "joined_linear"],
        9: list(candidates),
    }
    if stock in stress_candidates:
        alternatives = [results[option]["prediction"] for option in stress_candidates[stock]]
        result["structural_stress_scenarios"] = {
            "low": float(min(alternatives + [selected_prediction]) + selected_residuals.quantile(0.05)),
            "high": float(max(alternatives + [selected_prediction]) + selected_residuals.quantile(0.95)),
        }
    if stock == 7:
        tail = y >= selected_model.tail_threshold
        tail_scores = cross_val_predict(
            LogisticRegression(), x, tail,
            cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
            method="predict_proba",
        )[:, 1]
        result["tail_mixture"] = {
            "central_prediction": float(selected_model.predict_center(test)[0]),
            "tail_probability": selected_model.tail_probability_,
            "tail_mean": float(selected_model.tail_prices_.mean()),
            "tail_p95": float(np.quantile(selected_model.tail_prices_, 0.95)),
            "logistic_tail_detection_oof_auc": float(roc_auc_score(tail, tail_scores)),
        }
    if stock == 9:
        result["diagnostics"]["detected_change_day"] = selected_model.change_day_
    dest = out_dir / f"stock_{stock:02d}.joblib"
    artifact = {
        "stock": stock,
        "name": name,
        "estimator": selected_model,
        "features": x.columns.tolist(),
        "sklearn_version": sklearn.__version__,
    }
    pending = dest.with_suffix(".tmp")
    joblib.dump(artifact, pending, compress=3)
    reloaded = joblib.load(pending)
    np.testing.assert_allclose(reloaded["estimator"].predict(test), [selected_prediction], atol=1e-10)
    pending.replace(dest)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock", type=int, choices=range(1, 11))
    parser.add_argument("--candidate", help="Override the selected architecture for one stock")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    if args.candidate and args.stock is None:
        parser.error("--candidate requires --stock")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = args.output_dir / "forecasts.json"
    previous = json.loads(summary.read_text()) if args.stock and summary.exists() else {}
    stocks = [args.stock] if args.stock else range(1, 11)
    with threadpool_limits(limits=2):
        for stock in stocks:
            print(f"Stock {stock}", flush=True)
            previous[str(stock)] = fit_stock(stock, args.data_dir, args.output_dir, args.candidate)
            scratch = summary.with_suffix(".tmp")
            scratch.write_text(json.dumps(previous, indent=2, allow_nan=False) + "\n")
            scratch.replace(summary)


if __name__ == "__main__":
    main()
