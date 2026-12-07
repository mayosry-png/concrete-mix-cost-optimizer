"""Pick the cheapest mix that meets a target strength.

Two candidate pools are supported:

* ``real_mix_pool``  - the mixes actually tested in the dataset, so a
  recommendation can be checked against a measured result.
* ``sample_candidates`` - mixes drawn inside the component ranges the data
  covers, for a wider search. These are synthetic and must be trial-batched
  before anyone pours them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .cost import cost_breakdown, cost_per_m3
from .data import COMPONENTS
from .model import predict_frame

#: Physical constraints applied to any synthetic candidate. Values follow
#: ordinary ready-mix practice, not the data, and are documented in the README.
MIN_BINDER = 250.0
MAX_BINDER = 700.0
WATER_BINDER_RANGE = (0.30, 0.70)
MAX_SP_FRACTION = 0.03
TOTAL_AGGREGATE_RANGE = (1400.0, 2200.0)


@dataclass
class Recommendation:
    """One recommended mix for one target."""

    target_mpa: float
    margin_mpa: float
    pool: str
    mix_id: str | None
    cost_usd_per_m3: float
    predicted_mpa: float
    measured_mpa: float | None
    components: dict = field(default_factory=dict)
    cost_components: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        row = {
            "target_mpa": self.target_mpa,
            "margin_mpa": round(self.margin_mpa, 2),
            "pool": self.pool,
            "mix_id": self.mix_id,
            "cost_usd_per_m3": round(self.cost_usd_per_m3, 2),
            "predicted_mpa": round(self.predicted_mpa, 2),
            "measured_mpa": None if self.measured_mpa is None else round(self.measured_mpa, 2),
        }
        row.update({c: round(v, 1) for c, v in self.components.items()})
        row.update({f"cost_{k}": round(v, 2) for k, v in self.cost_components.items()})
        return row


def real_mix_pool(df: pd.DataFrame, age: int = 28) -> pd.DataFrame:
    """The mixes tested at a given age, one row per mix design."""
    pool = df[df["age"] == age].drop_duplicates(subset="mix_id").reset_index(drop=True)
    if pool.empty:
        raise ValueError(f"no records at age {age}")
    return pool


def sample_candidates(df: pd.DataFrame, n: int = 200_000, age: int = 28, seed: int = 42) -> pd.DataFrame:
    """Draw synthetic mixes inside the ranges the data covers, under physical constraints."""
    rng = np.random.default_rng(seed)
    low = df[COMPONENTS].min()[COMPONENTS].to_numpy()
    high = df[COMPONENTS].max()[COMPONENTS].to_numpy()
    keep = []
    collected = 0
    while collected < n:
        draw = rng.uniform(low, high, size=(n, len(COMPONENTS)))
        frame = pd.DataFrame(draw, columns=COMPONENTS)
        binder = frame["cement"] + frame["slag"] + frame["fly_ash"]
        aggregate = frame["coarse_aggregate"] + frame["fine_aggregate"]
        wb = frame["water"] / binder
        ok = (
            binder.between(MIN_BINDER, MAX_BINDER)
            & wb.between(*WATER_BINDER_RANGE)
            & (frame["superplasticizer"] <= MAX_SP_FRACTION * binder)
            & aggregate.between(*TOTAL_AGGREGATE_RANGE)
        )
        kept = frame[ok].copy()
        if not kept.empty:
            keep.append(kept)
            collected += len(kept)
    candidates = pd.concat(keep, ignore_index=True).iloc[:n].reset_index(drop=True)
    candidates["age"] = age
    candidates["mix_id"] = [f"S{index:06d}" for index in range(len(candidates))]
    candidates["strength"] = np.nan
    return candidates


def _best(candidates, estimator, prices, target, margin, pool):
    scored = candidates.copy()
    scored["predicted_strength"] = predict_frame(estimator, scored)
    eligible = scored[scored["predicted_strength"] >= target + margin]
    if eligible.empty:
        return None
    costs = cost_per_m3(eligible, prices)
    best_index = costs.idxmin()
    row = eligible.loc[best_index]
    breakdown = cost_breakdown(eligible.loc[[best_index]], prices).iloc[0]
    measured = row.get("strength")
    return Recommendation(
        target_mpa=float(target),
        margin_mpa=float(margin),
        pool=pool,
        mix_id=str(row["mix_id"]) if pd.notna(row.get("mix_id")) else None,
        cost_usd_per_m3=float(costs.loc[best_index]),
        predicted_mpa=float(row["predicted_strength"]),
        measured_mpa=None if measured is None or pd.isna(measured) else float(measured),
        components={c: float(row[c]) for c in COMPONENTS},
        cost_components={
            c.replace("cost_", ""): float(breakdown[c])
            for c in breakdown.index
            if c.startswith("cost_") and c != "cost_total"
        },
    )


def recommend(estimator, candidates, prices, target: float, margin: float, pool: str = "real mix") -> Recommendation:
    """Cheapest candidate whose predicted strength clears target + margin."""
    best = _best(candidates, estimator, prices, target, margin, pool)
    if best is None:
        raise ValueError(f"no candidate in the {pool} pool reaches {target + margin:.1f} MPa")
    return best


def recommendation_table(estimator, candidates, prices, targets, margin: float, pool: str = "real mix") -> pd.DataFrame:
    """One recommendation per target strength."""
    rows = []
    for target in targets:
        best = _best(candidates, estimator, prices, target, margin, pool)
        if best is not None:
            rows.append(best.as_row())
    return pd.DataFrame(rows)
