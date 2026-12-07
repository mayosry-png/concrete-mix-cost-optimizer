"""Did the recommendation hold on mixes the model had never seen?

Two checks, both on grouped out-of-fold predictions, so every prediction comes
from a model that never saw that mix design:

``eligibility_precision``
    Of the held-out mixes whose prediction clears a target, what share really
    did meet it, and what did the cheapest of them cost. Hundreds of mixes, so
    the number is stable.

``policy_evaluation``
    The full decision, run fold by fold: pick the cheapest mix that clears the
    target and check its measured strength. Only a handful of decisions, so it
    is reported as a small sample, not as a precise rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .cost import cost_per_m3
from .model import build_estimator, design_matrix, held_out_predictions

TARGETS = (20, 25, 30, 35, 40, 45, 50)
MARGINS = (0, 1, 2, 3, 5, 7)


def held_out_28day(df: pd.DataFrame, prices: pd.DataFrame, model_name: str = "gradient_boosting", n_splits: int = 5) -> pd.DataFrame:
    """Out-of-fold predictions and costs for the 28-day records."""
    out = held_out_predictions(df, model_name, n_splits=n_splits)
    out["cost"] = cost_per_m3(out, prices)
    return out[out["age"] == 28].copy().reset_index(drop=True)


def eligibility_precision(held_out: pd.DataFrame, targets=TARGETS, margins=MARGINS) -> pd.DataFrame:
    """Share of mixes predicted to clear a target that actually cleared it."""
    rows = []
    for target in targets:
        for margin in margins:
            eligible = held_out[held_out["predicted_strength"] >= target + margin]
            if eligible.empty:
                continue
            rows.append(
                {
                    "target_mpa": target,
                    "margin_mpa": margin,
                    "n_eligible": len(eligible),
                    "precision": round(float((eligible["strength"] >= target).mean()), 3),
                    "cheapest_eligible_cost": round(float(eligible["cost"].min()), 2),
                    "median_eligible_cost": round(float(eligible["cost"].median()), 2),
                }
            )
    return pd.DataFrame(rows)


def margin_for_precision(precision: pd.DataFrame, targets=TARGETS, threshold: float = 0.95) -> pd.DataFrame:
    """Smallest tested margin that reaches a target precision, per target."""
    rows = []
    for target in targets:
        block = precision[precision["target_mpa"] == target].sort_values("margin_mpa")
        passing = block[block["precision"] >= threshold]
        if passing.empty:
            rows.append({"target_mpa": target, "margin_mpa": None, "precision": None, "cheapest_eligible_cost": None, "reached": False})
            continue
        best = passing.iloc[0]
        rows.append(
            {
                "target_mpa": target,
                "margin_mpa": float(best["margin_mpa"]),
                "precision": float(best["precision"]),
                "cheapest_eligible_cost": float(best["cheapest_eligible_cost"]),
                "reached": True,
            }
        )
    return pd.DataFrame(rows)


def policy_evaluation(
    df: pd.DataFrame,
    prices: pd.DataFrame,
    targets=(20, 25, 30, 35, 40, 45),
    margins=(0.0, 2.0, 5.0),
    model_name: str = "gradient_boosting",
    n_splits: int = 5,
) -> pd.DataFrame:
    """The decision run fold by fold: pick the cheapest that clears, then check it."""
    X, y = design_matrix(df)
    groups = df["mix_id"].to_numpy()
    costs = cost_per_m3(df, prices)

    folds = []
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(X, y, groups):
        estimator = build_estimator(model_name)
        estimator.fit(X.iloc[train_idx], y[train_idx])
        test = df.iloc[test_idx].copy()
        test["predicted_strength"] = estimator.predict(X.iloc[test_idx])
        test["cost"] = costs.iloc[test_idx].to_numpy()
        folds.append(test[test["age"] == 28].copy())

    rows = []
    for target in targets:
        for margin in margins:
            picks, met, regrets, oracle_costs = [], 0, [], []
            for test in folds:
                if test.empty:
                    continue
                eligible = test[test["predicted_strength"] >= target + margin]
                if eligible.empty:
                    continue
                pick = eligible.loc[eligible["cost"].idxmin()]
                picks.append(pick["cost"])
                met += int(pick["strength"] >= target)
                oracle = test[test["strength"] >= target]
                if not oracle.empty:
                    oracle_cost = oracle["cost"].min()
                    oracle_costs.append(oracle_cost)
                    regrets.append(pick["cost"] - oracle_cost)
            if not picks:
                continue
            rows.append(
                {
                    "target_mpa": target,
                    "margin_mpa": margin,
                    "n_decisions": len(picks),
                    "decisions_that_held": met,
                    "mean_pick_cost": round(float(np.mean(picks)), 2),
                    "mean_oracle_cost": round(float(np.mean(oracle_costs)), 2) if oracle_costs else None,
                    "mean_regret": round(float(np.mean(regrets)), 2) if regrets else None,
                }
            )
    return pd.DataFrame(rows)


def baseline_comparison(df: pd.DataFrame, prices: pd.DataFrame, targets=TARGETS) -> pd.DataFrame:
    """What a mix that actually meets the target usually costs, measured data only."""
    measured = df[df["age"] == 28].copy()
    measured["cost"] = cost_per_m3(measured, prices)
    rows = []
    for target in targets:
        meets = measured[measured["strength"] >= target]
        if meets.empty:
            continue
        rows.append(
            {
                "target_mpa": target,
                "n_mixes_meeting": len(meets),
                "cheapest_measured_cost": round(float(meets["cost"].min()), 2),
                "median_measured_cost": round(float(meets["cost"].median()), 2),
            }
        )
    return pd.DataFrame(rows)
