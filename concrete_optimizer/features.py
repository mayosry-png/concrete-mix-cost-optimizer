"""Feature construction.

Every feature is a ratio a concrete technologist would recognise, so the model
can be explained on site. Nothing here is fitted, so it is safe to compute
before any split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import COMPONENTS

ENGINEERED = [
    "binder",
    "scm_fraction",
    "water_binder",
    "water_cement",
    "total_aggregate",
    "aggregate_binder",
    "paste_fraction",
    "sp_per_binder",
    "log_age",
]

BASE = COMPONENTS + ["age"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with binder ratios and log-age added."""
    out = df.copy()
    binder = out["cement"] + out["slag"] + out["fly_ash"]
    aggregate = out["coarse_aggregate"] + out["fine_aggregate"]
    # Guard against a divide-by-zero if a mix ever has no binder at all.
    safe_binder = binder.replace(0, np.nan)
    out["binder"] = binder
    out["scm_fraction"] = (out["slag"] + out["fly_ash"]) / safe_binder
    out["water_binder"] = out["water"] / safe_binder
    out["water_cement"] = out["water"] / out["cement"].replace(0, np.nan)
    out["total_aggregate"] = aggregate
    out["aggregate_binder"] = aggregate / safe_binder
    out["paste_fraction"] = (binder + out["water"] + out["superplasticizer"]) / (
        binder + out["water"] + out["superplasticizer"] + aggregate
    )
    out["sp_per_binder"] = out["superplasticizer"] / safe_binder
    out["log_age"] = np.log(out["age"])
    out[["scm_fraction", "water_binder", "water_cement", "aggregate_binder", "sp_per_binder"]] = out[
        ["scm_fraction", "water_binder", "water_cement", "aggregate_binder", "sp_per_binder"]
    ].fillna(0.0)
    return out


def feature_columns(engineered: bool = True) -> list[str]:
    """Column list for the model, in a stable order."""
    return BASE + ENGINEERED if engineered else list(BASE)
