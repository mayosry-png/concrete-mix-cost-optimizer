"""Price a mix from a documented unit-price sheet.

The sheet is a CSV so a user can drop in their own plant's prices. Every row
carries its source and a flag saying whether the number is a published
statistic or a stated assumption.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import COMPONENTS

DEFAULT_PRICE_PATH = Path(__file__).resolve().parents[1] / "data" / "prices" / "unit_prices_us_2024.csv"

REQUIRED_COLUMNS = {"component", "unit_price_usd_per_kg", "basis", "is_assumption", "source", "note"}


class PriceSheetError(ValueError):
    """Raised when the price sheet is incomplete or malformed."""


def load_prices(path: str | Path = DEFAULT_PRICE_PATH) -> pd.DataFrame:
    """Read and check the unit-price sheet."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"price sheet not found: {path}")
    prices = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(prices.columns)
    if missing:
        raise PriceSheetError(f"price sheet missing columns: {sorted(missing)}")
    absent = set(COMPONENTS) - set(prices["component"])
    if absent:
        raise PriceSheetError(f"price sheet has no price for: {sorted(absent)}")
    if (prices["unit_price_usd_per_kg"] < 0).any():
        raise PriceSheetError("negative unit price")
    return prices


def price_map(prices: pd.DataFrame) -> dict[str, float]:
    """component -> dollars per kilogram."""
    return dict(zip(prices["component"], prices["unit_price_usd_per_kg"].astype(float)))


def cost_breakdown(df: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Per-component and total material cost, in USD per cubic metre."""
    unit = price_map(prices)
    out = pd.DataFrame(index=df.index)
    for component in COMPONENTS:
        out[f"cost_{component}"] = df[component].astype(float) * unit[component]
    out["cost_total"] = out[[f"cost_{c}" for c in COMPONENTS]].sum(axis=1)
    return out


def cost_per_m3(df: pd.DataFrame, prices: pd.DataFrame) -> pd.Series:
    """Total material cost of each mix, USD per cubic metre."""
    return cost_breakdown(df, prices)["cost_total"]


def priced(df: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Attach the cost columns to a copy of the frame."""
    return pd.concat([df, cost_breakdown(df, prices)], axis=1)
