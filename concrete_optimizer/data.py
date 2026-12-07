"""Load and validate the UCI Concrete Compressive Strength data.

Source: UCI Machine Learning Repository, "Concrete Compressive Strength",
donated by Prof. I-Cheng Yeh (Chung-Hua University, Taiwan), 1998/2007.
The raw file is kept untouched in data/raw/Concrete_Data.xls.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW_TO_CLEAN = {
    "Cement (component 1)(kg in a m^3 mixture)": "cement",
    "Blast Furnace Slag (component 2)(kg in a m^3 mixture)": "slag",
    "Fly Ash (component 3)(kg in a m^3 mixture)": "fly_ash",
    "Water  (component 4)(kg in a m^3 mixture)": "water",
    "Superplasticizer (component 5)(kg in a m^3 mixture)": "superplasticizer",
    "Coarse Aggregate  (component 6)(kg in a m^3 mixture)": "coarse_aggregate",
    "Fine Aggregate (component 7)(kg in a m^3 mixture)": "fine_aggregate",
    "Age (day)": "age",
    "Concrete compressive strength(MPa, megapascals) ": "strength",
}

#: The seven mix components, in kg per cubic metre of concrete.
COMPONENTS = [
    "cement",
    "slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
]

#: Physically plausible ranges, used as a guard against a swapped or corrupted column.
PLAUSIBLE_RANGES = {
    "cement": (0.0, 700.0),
    "slag": (0.0, 500.0),
    "fly_ash": (0.0, 400.0),
    "water": (100.0, 300.0),
    "superplasticizer": (0.0, 60.0),
    "coarse_aggregate": (600.0, 1300.0),
    "fine_aggregate": (400.0, 1200.0),
    "age": (1.0, 365.0),
    "strength": (0.0, 120.0),
}

DEFAULT_RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "Concrete_Data.xls"


class DataValidationError(ValueError):
    """Raised when the raw file does not look like the dataset we expect."""


def load_raw(path: str | Path = DEFAULT_RAW_PATH) -> pd.DataFrame:
    """Read the untouched UCI spreadsheet and rename its columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"raw data not found: {path}")
    df = pd.read_excel(path)
    missing = set(RAW_TO_CLEAN) - set(df.columns)
    if missing:
        raise DataValidationError(f"columns missing from {path.name}: {sorted(missing)}")
    return df.rename(columns=RAW_TO_CLEAN)[list(RAW_TO_CLEAN.values())]


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check ranges, types and missing values. Raises instead of training on nonsense."""
    if df.isna().any().any():
        raise DataValidationError("missing values in the raw data")
    for column, (low, high) in PLAUSIBLE_RANGES.items():
        if column not in df.columns:
            raise DataValidationError(f"column {column!r} is missing")
        series = df[column]
        if series.min() < low or series.max() > high:
            raise DataValidationError(
                f"{column} outside plausible range [{low}, {high}]: "
                f"min {series.min()}, max {series.max()}"
            )
    if (df[COMPONENTS] < 0).any().any():
        raise DataValidationError("negative component weight")
    return df


def add_mix_id(df: pd.DataFrame) -> pd.DataFrame:
    """Tag each distinct mix design.

    The dataset tested the same mix at several curing ages, so the component
    weights repeat. Rows sharing a component vector are one mix design and must
    stay on the same side of any train/test split.
    """
    df = df.copy()
    keys = df[COMPONENTS].round(3).astype(str).agg("|".join, axis=1)
    codes = {key: f"M{index:03d}" for index, key in enumerate(sorted(keys.unique()))}
    df["mix_id"] = keys.map(codes)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Validate, drop byte-identical duplicates and tag mix designs."""
    df = validate(df)
    before = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    df.attrs["duplicates_removed"] = before - len(df)
    return add_mix_id(df)


def load_clean(path: str | Path = DEFAULT_RAW_PATH) -> pd.DataFrame:
    """Convenience wrapper: raw file in, clean tagged frame out."""
    return clean(load_raw(path))
