"""Run the cost optimization and the honesty checks; write every report table."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow "python scripts/xx.py" from the repo root
    sys.path.insert(0, str(ROOT))

import json
from pathlib import Path

import joblib
import pandas as pd

from concrete_optimizer import cost, data, evaluate, optimize

REPORTS = ROOT / "reports"
TARGETS = [20, 25, 30, 35, 40, 45, 50]
MARGIN_MAIN = 5.0  # roughly one grouped-CV RMSE, see README


def main() -> None:
    df = data.load_clean()
    prices = cost.load_prices()
    estimator = joblib.load(ROOT / "models" / "strength_model.joblib")

    real_pool = optimize.real_mix_pool(df, age=28)
    synthetic_pool = optimize.sample_candidates(df, n=200_000, age=28)

    frames = []
    for margin, label in ((0.0, "no margin"), (MARGIN_MAIN, "margin")):
        real = optimize.recommendation_table(estimator, real_pool, prices, TARGETS, margin, pool="real mix")
        real["policy"] = label
        synth = optimize.recommendation_table(estimator, synthetic_pool, prices, TARGETS, margin, pool="search")
        synth["policy"] = label
        frames.extend([real, synth])
    recommendations = pd.concat(frames, ignore_index=True)

    # How far is each search recommendation from the nearest mix anyone ever tested?
    components = list(optimize.COMPONENTS)
    scale = real_pool[components].std().replace(0, 1.0)
    reference = real_pool[components].to_numpy() / scale.to_numpy()
    distances, nearest = [], []
    for _, row in recommendations.iterrows():
        point = row[components].astype(float).to_numpy() / scale.to_numpy()
        d = ((reference - point) ** 2).sum(axis=1) ** 0.5
        best = int(d.argmin())
        distances.append(round(float(d[best]), 2))
        nearest.append(str(real_pool.iloc[best]["mix_id"]))
    recommendations["distance_to_nearest_tested_mix"] = distances
    recommendations["nearest_tested_mix"] = nearest
    recommendations.to_csv(REPORTS / "recommendations.csv", index=False)

    held_out = evaluate.held_out_28day(df, prices)
    precision = evaluate.eligibility_precision(held_out)
    precision.to_csv(REPORTS / "reliability_vs_margin.csv", index=False)
    margin_table = evaluate.margin_for_precision(precision, threshold=0.95)
    margin_table.to_csv(REPORTS / "margin_for_95pct.csv", index=False)
    policy = evaluate.policy_evaluation(df, prices)
    policy.to_csv(REPORTS / "policy_simulation.csv", index=False)
    baseline = evaluate.baseline_comparison(df, prices)
    baseline.to_csv(REPORTS / "baseline_comparison.csv", index=False)

    # Headline comparison: the recommendation against a typical mix that really met the target.
    main = recommendations[(recommendations["pool"] == "real mix") & (recommendations["policy"] == "margin")]
    joined = main.merge(baseline, on="target_mpa", how="left")
    joined["saving_vs_median_pct"] = (
        (joined["median_measured_cost"] - joined["cost_usd_per_m3"]) / joined["median_measured_cost"] * 100
    ).round(1)
    joined.to_csv(REPORTS / "recommendation_vs_baseline.csv", index=False)

    search_picks = recommendations[(recommendations["pool"] == "search") & (recommendations["policy"] == "margin")]
    support = {
        "search_pick_min_distance": float(search_picks["distance_to_nearest_tested_mix"].min()),
        "search_pick_max_distance": float(search_picks["distance_to_nearest_tested_mix"].max()),
        "tested_mixes_with_cement_below_120": int((real_pool["cement"] < 120).sum()),
        "tested_mixes_with_cement_below_150": int((real_pool["cement"] < 150).sum()),
        "tested_mixes_at_28_days": int(len(real_pool)),
    }
    headline = {
        "support_diagnostics": support,
        "margin_used_mpa": MARGIN_MAIN,
        "targets": {
            int(row["target_mpa"]): {
                "recommended_cost_usd_per_m3": float(row["cost_usd_per_m3"]),
                "median_measured_cost_usd_per_m3": float(row["median_measured_cost"]),
                "saving_vs_median_pct": float(row["saving_vs_median_pct"]),
                "predicted_mpa": float(row["predicted_mpa"]),
                "measured_mpa": None if pd.isna(row["measured_mpa"]) else float(row["measured_mpa"]),
            }
            for _, row in joined.iterrows()
        },
        "precision_at_margin_0": {
            int(t): float(precision[(precision.target_mpa == t) & (precision.margin_mpa == 0)]["precision"].iloc[0])
            for t in TARGETS
            if not precision[(precision.target_mpa == t) & (precision.margin_mpa == 0)].empty
        },
        "margin_needed_for_95pct": {
            int(row["target_mpa"]): (None if pd.isna(row["margin_mpa"]) else float(row["margin_mpa"]))
            for _, row in margin_table.iterrows()
        },
        "cost_range_usd_per_m3": {
            "min": round(float(cost.cost_per_m3(df, prices).min()), 2),
            "median": round(float(cost.cost_per_m3(df, prices).median()), 2),
            "max": round(float(cost.cost_per_m3(df, prices).max()), 2),
        },
    }
    (REPORTS / "optimization_metrics.json").write_text(json.dumps(headline, indent=2) + "\n")
    print(json.dumps(headline, indent=2))


if __name__ == "__main__":
    main()
