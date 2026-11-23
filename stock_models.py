"""Model recipes and input preparation for the ten stock forecasts."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler

DATA_DIR = Path(__file__).resolve().parent / "datasets"
SEED = 1701


def load_stock(stock, data_dir=DATA_DIR):
    train = pd.read_csv(data_dir / f"stock_{stock}_train.csv")
    test = pd.read_csv(data_dir / f"stock_{stock}_test.csv")
    if len(test) != 1:
        raise ValueError(f"Stock {stock} must have exactly one competition row.")
    if stock == 8:
        export = pd.read_csv(data_dir / "Copy of export.csv")
        train = train.merge(export, on="uid", how="left", validate="one_to_one")
        test = test.merge(export, on="uid", how="left", validate="one_to_one")
        if test[["m1", "m2"]].isna().any().any():
            raise ValueError("Stock 8's competition row needs both export features.")
        # Train and evaluate joined recipes on the same fully matched population.
        train = train.dropna(subset=["m1", "m2"]).reset_index(drop=True)
    y = train.pop("price")
    return train.drop(columns="uid"), y, test.drop(columns=["uid", "id"])


def select(x, columns):
    return x.loc[:, columns]


def linear_recipe(columns=None, features=None, **kwargs):
    transform = (
        FunctionTransformer(features, kw_args=kwargs)
        if features is not None
        else FunctionTransformer(select, kw_args={"columns": columns})
    )
    return make_pipeline(transform, LinearRegression())


def block_coordinates(x):
    blocks = x[[f"x{i}" for i in range(1, 101)]].to_numpy().reshape(-1, 10, 10)
    averages = blocks.mean(axis=2)
    deviations = (blocks - averages[:, :, None]).reshape(-1, 100)
    return averages, deviations


def stock2_features(x, anchors=None):
    averages, deviations = block_coordinates(x)
    if anchors is not None:
        deviations = deviations[:, np.asarray(anchors) - 1]
    return np.column_stack([averages, deviations])


def stock3_features(x, degree):
    pair = [
        x.x1 ** (order - power) * x.x2 ** power
        for order in range(1, degree + 1)
        for power in range(order + 1)
    ]
    return np.column_stack([*pair, x[["x3", "x4", "x5"]], (x.x3 - 0.5) ** 2])


def stock4_features(x, quadratic=True):
    x2 = x.x2 ** 2 if quadratic else x.x2
    return np.column_stack([x.x1, x2, x.x3])


class MissingProxyRegressor(RegressorMixin, BaseEstimator):
    """Model the available clues and downweight rows where the missing proxy is noisy."""

    def fit(self, x, y):
        design = stock4_features(x)
        preliminary = LinearRegression().fit(design, y)
        residual = np.asarray(y) - preliminary.predict(design)
        noise = pd.DataFrame({"scale": x.x5.abs().to_numpy(), "error2": residual ** 2})
        bins = pd.qcut(noise.scale, 16, duplicates="drop")
        variance = noise.groupby(bins, observed=True).mean()
        local_variance = np.interp(noise.scale, variance.scale, variance.error2)
        weights = 1 / np.maximum(local_variance, 0.1)
        self.regression_ = LinearRegression().fit(design, y, sample_weight=weights)
        return self

    def predict(self, x):
        return self.regression_.predict(stock4_features(x))


def stock5_features(x):
    design = x[["sector", "exchange", "x1", "x2", "x3", "x4"]].copy()
    design["missing_x3"] = design.x3.isna().astype(float)
    design["x3"] = design.x3.fillna(0)
    return design


def group_design(x, categories, numeric, slope_columns):
    continuous = x[numeric].to_numpy()
    indicators = x[categories].to_numpy()
    slopes = indicators[:, :, None] * x[slope_columns].to_numpy()[:, None, :]
    return np.column_stack([continuous, indicators, slopes.reshape(len(x), -1)])


def stock5_recipe(sector_slopes):
    numeric = ["x1", "x2", "x3", "x4", "missing_x3"]
    encode = ColumnTransformer(
        [
            ("sector", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["sector"]),
            ("exchange", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["exchange"]),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    steps = [FunctionTransformer(stock5_features), encode]
    if sector_slopes:
        steps.append(FunctionTransformer(
            stock5_sector_slopes, kw_args={"numeric": numeric, "sector_slopes": sector_slopes}
        ))
    return make_pipeline(*steps, Ridge(alpha=0.1))


def stock5_sector_slopes(x, numeric, sector_slopes):
    sectors = [column for column in x if column.startswith("sector_")]
    exchanges = [column for column in x if column.startswith("exchange_")]
    return np.column_stack([group_design(x, sectors, numeric, sector_slopes), x[exchanges]])


def stock6_features(x, degree):
    centered = x.x3 - 22
    curvature = [centered ** order for order in range(1, degree + 1)]
    return np.column_stack([x[["x1", "x2", "x4"]], *curvature])


def stock7_features(x, sine):
    shape = np.sin(x.x3) if sine else x.x3
    return np.column_stack([x.x1, x.x2 ** 2, shape, x.x4, x.x5 * x.x6])


class TailMixtureRegressor(RegressorMixin, BaseEstimator):
    """Fit the main price regime, with a separate empirical upper-tail regime."""

    def __init__(self, sine=True, tail_threshold=1000):
        self.sine = sine
        self.tail_threshold = tail_threshold

    def fit(self, x, y):
        y = np.asarray(y)
        tail = y >= self.tail_threshold
        if not tail.any() or tail.all():
            raise ValueError("Stock 7 needs observations from both price regimes.")
        self.tail_probability_ = float(tail.mean())
        self.tail_prices_ = y[tail]
        self.center_ = linear_recipe(features=stock7_features, sine=self.sine)
        self.center_.fit(x.iloc[~tail], y[~tail])
        return self

    def predict_center(self, x):
        return self.center_.predict(x)

    def predict(self, x):
        center = self.predict_center(x)
        return (1 - self.tail_probability_) * center + self.tail_probability_ * self.tail_prices_.mean()


def stock8_features(x, joined, interaction):
    columns = ["x1", "x4", "m1", "m2"] if joined else ["x1", "x4"]
    values = x[columns].to_numpy()
    if interaction:
        values = np.column_stack([values, x.x2 * x.x3])
    return values


class TimeTrendRegressor(RegressorMixin, BaseEstimator):
    """Extrapolate the trend and changing x2 coefficient; estimate a possible level shift."""

    def __init__(self, varying_slope=True, weekday=True, level_shift=True):
        self.varying_slope = varying_slope
        self.weekday = weekday
        self.level_shift = level_shift

    def _design(self, x, change_day=None):
        cols = [x.day / 100, x.x1, x.x2, x.x3]
        if self.varying_slope:
            cols.append(x.day * x.x2 / 100)
        if self.weekday:
            cols.extend((x.day % 7 == weekday) for weekday in range(1, 7))
        if change_day is not None:
            cols.append(x.day >= change_day)
        return np.column_stack(cols)

    def fit(self, x, y):
        design = self._design(x)
        initial = LinearRegression().fit(design, y)
        self.change_day_ = None
        if self.level_shift:
            residual = pd.Series(np.asarray(y) - initial.predict(design))
            daily = residual.groupby(x.day.to_numpy()).mean()
            # Compare two four-week windows around each possible break, using
            # only days with observations on both sides of that break.
            previous = daily.rolling(28).mean().shift(1)
            following = daily.iloc[::-1].rolling(28).mean().iloc[::-1]
            contrast = (following - previous).dropna().abs()
            if not contrast.empty and contrast.max() >= 1.5:
                self.change_day_ = int(contrast.idxmax())
        self.regression_ = LinearRegression().fit(self._design(x, self.change_day_), y)
        return self

    def predict(self, x):
        return self.regression_.predict(self._design(x, self.change_day_))


def stock10_features(x, extra=False):
    columns = [f"x{i}" for i in range(1, 23)] + ["x24", "tier", "mode"]
    design = x[columns].copy()
    design["prefix"] = x.ticker.str.split("-", n=1).str[0]
    if extra:
        design["x25"] = x.x25 / 1000
    return design


def stock10_recipe(degree=2, mode_slopes=True, extra=False, neural=False):
    numeric = [f"x{i}" for i in range(1, 23)] + ["x24", "tier"]
    if extra:
        numeric += ["x25"]
    if neural:
        preprocessing = ColumnTransformer([
            ("numeric", StandardScaler(), numeric),
            ("groups", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["mode", "prefix"]),
        ])
        model = TransformedTargetRegressor(
            regressor=MLPRegressor(
                hidden_layer_sizes=(64, 32), max_iter=140, early_stopping=True,
                n_iter_no_change=8, batch_size=512, random_state=SEED,
            ),
            transformer=StandardScaler(),
        )
        return make_pipeline(FunctionTransformer(stock10_features), preprocessing, model)
    preprocessing = ColumnTransformer(
        [
            ("continuous", PolynomialFeatures(degree, include_bias=False), numeric),
            ("groups", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["mode", "prefix"]),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    steps = [FunctionTransformer(stock10_features, kw_args={"extra": extra}), preprocessing]
    if mode_slopes:
        steps.append(FunctionTransformer(stock10_mode_slopes, kw_args={"numeric": numeric}))
    return make_pipeline(*steps, Ridge(alpha=20))


def stock10_mode_slopes(x, numeric):
    modes = [column for column in x if column.startswith("mode_")]
    features = [column for column in x if column not in modes]
    return group_design(x, modes, features, numeric)


def boosted(columns):
    return make_pipeline(
        FunctionTransformer(select, kw_args={"columns": columns}),
        HistGradientBoostingRegressor(max_iter=180, random_state=SEED),
    )


def candidate_models(stock):
    """Return fresh candidate estimators. The first is the first-pass forecast recipe."""
    if stock == 1:
        return {
            "linear_4_clues": linear_recipe(["x1", "x2", "x3", "x4"]),
            "starter_linear_6_clues": linear_recipe([f"x{i}" for i in range(1, 7)]),
        }
    if stock == 2:
        return {
            "block_factors_with_4_deviations": linear_recipe(
                features=stock2_features, anchors=[3, 17, 24, 58]
            ),
            "sparse_lasso": make_pipeline(StandardScaler(), Lasso(alpha=0.3, max_iter=10000)),
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10)),
            "pca_10": make_pipeline(PCA(n_components=10), Ridge(alpha=1)),
        }
    if stock == 3:
        return {
            "targeted_quartic": linear_recipe(features=stock3_features, degree=4),
            "targeted_cubic": linear_recipe(features=stock3_features, degree=3),
            "all_feature_linear": linear_recipe([f"x{i}" for i in range(1, 11)]),
        }
    if stock == 4:
        return {
            "variance_weighted_missing_proxy": MissingProxyRegressor(),
            "unweighted_missing_proxy": linear_recipe(features=stock4_features),
            "linear_available_clues": linear_recipe(features=stock4_features, quadratic=False),
        }
    if stock == 5:
        return {
            "sector_specific_x1_slope": stock5_recipe(["x1"]),
            "categorical_additive": stock5_recipe([]),
            "sector_specific_all_slopes": stock5_recipe(["x1", "x2", "x3", "x4", "missing_x3"]),
        }
    if stock == 6:
        return {
            "quadratic_x3": linear_recipe(features=stock6_features, degree=2),
            "cubic_x3": linear_recipe(features=stock6_features, degree=3),
            "boosted_trees": boosted([f"x{i}" for i in range(1, 6)]),
        }
    if stock == 7:
        return {
            "central_sine_plus_empirical_tail": TailMixtureRegressor(),
            "central_linear_plus_empirical_tail": TailMixtureRegressor(sine=False),
        }
    if stock == 8:
        return {
            "joined_targeted_interaction": linear_recipe(features=stock8_features, joined=True, interaction=True),
            "joined_linear": linear_recipe(features=stock8_features, joined=True, interaction=False),
            "unjoined_targeted_interaction": linear_recipe(features=stock8_features, joined=False, interaction=True),
        }
    if stock == 9:
        return {
            "weekday_drift_and_level_shift": TimeTrendRegressor(),
            "weekday_drift": TimeTrendRegressor(level_shift=False),
            "fixed_coefficient_time_trend": TimeTrendRegressor(varying_slope=False, weekday=False, level_shift=False),
        }
    if stock == 10:
        return {
            "mlp_with_prefix": stock10_recipe(neural=True),
            "quadratic_mode_slopes": stock10_recipe(),
            "quadratic_mode_slopes_with_x25": stock10_recipe(extra=True),
            "linear_with_prefix": stock10_recipe(degree=1, mode_slopes=False),
        }
    raise ValueError(f"Unknown stock: {stock}")
