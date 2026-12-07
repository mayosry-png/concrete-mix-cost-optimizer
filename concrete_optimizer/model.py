"""Strength model: fit, validate by mix design, and predict.

Validation is grouped by ``mix_id``. The dataset tested the same mix at several
ages, so a random row split would put one mix on both sides and reward a model
for recalling it. Every number this module reports comes from a grouped split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import add_features, feature_columns

RANDOM_STATE = 42


def build_estimator(name: str):
    """Return an unfitted estimator for one of the documented model names."""
    if name == "dummy_mean":
        return DummyRegressor(strategy="mean")
    if name == "ridge_engineered":
        return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0, random_state=RANDOM_STATE))])
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=400, min_samples_leaf=2, max_features=0.6, random_state=RANDOM_STATE, n_jobs=-1
        )
    if name == "gradient_boosting":
        return GradientBoostingRegressor(
            n_estimators=600,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.9,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"unknown model {name!r}")


def design_matrix(df: pd.DataFrame, engineered: bool = True):
    """Model inputs and target for a cleaned frame."""
    frame = add_features(df)
    return frame[feature_columns(engineered)], frame["strength"].to_numpy()


@dataclass
class CVResult:
    """One model's grouped cross-validation score."""

    name: str
    rmse_mean: float
    rmse_std: float
    mae_mean: float
    r2_mean: float
    n_splits: int

    def as_row(self) -> dict:
        return {
            "model": self.name,
            "cv_rmse_mean": round(self.rmse_mean, 3),
            "cv_rmse_std": round(self.rmse_std, 3),
            "cv_mae_mean": round(self.mae_mean, 3),
            "cv_r2_mean": round(self.r2_mean, 4),
            "n_splits": self.n_splits,
        }


def cross_validate_by_mix(df: pd.DataFrame, model_names: list[str], n_splits: int = 5) -> list[CVResult]:
    """Grouped CV over mix designs. Returns one result per model."""
    X, y = design_matrix(df)
    groups = df["mix_id"].to_numpy()
    splitter = GroupKFold(n_splits=n_splits)
    results = []
    for name in model_names:
        rmses, maes, r2s = [], [], []
        for train_idx, test_idx in splitter.split(X, y, groups):
            estimator = build_estimator(name)
            estimator.fit(X.iloc[train_idx], y[train_idx])
            pred = estimator.predict(X.iloc[test_idx])
            rmses.append(root_mean_squared_error(y[test_idx], pred))
            maes.append(mean_absolute_error(y[test_idx], pred))
            r2s.append(r2_score(y[test_idx], pred))
        results.append(
            CVResult(name, float(np.mean(rmses)), float(np.std(rmses)), float(np.mean(maes)), float(np.mean(r2s)), n_splits)
        )
    return results


def fit_final(df: pd.DataFrame, name: str = "gradient_boosting"):
    """Fit the chosen model on every row and return (estimator, cv_rmse_used)."""
    X, y = design_matrix(df)
    estimator = build_estimator(name)
    estimator.fit(X, y)
    return estimator


def predict_frame(estimator, df: pd.DataFrame) -> np.ndarray:
    """Predict compressive strength for any frame with the component columns."""
    X, _ = design_matrix(df)
    return estimator.predict(X)


def held_out_predictions(df: pd.DataFrame, name: str, n_splits: int = 5) -> pd.DataFrame:
    """Grouped out-of-fold predictions, one row per record.

    Used by the decision evaluation: every prediction here comes from a model
    that never saw that mix design during fitting.
    """
    X, y = design_matrix(df)
    groups = df["mix_id"].to_numpy()
    out = df.copy()
    out["predicted_strength"] = np.nan
    splitter = GroupKFold(n_splits=n_splits)
    for train_idx, test_idx in splitter.split(X, y, groups):
        estimator = build_estimator(name)
        estimator.fit(X.iloc[train_idx], y[train_idx])
        out.loc[out.index[test_idx], "predicted_strength"] = estimator.predict(X.iloc[test_idx])
    return out
