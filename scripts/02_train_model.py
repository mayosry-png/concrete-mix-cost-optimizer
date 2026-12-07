"""Fit the strength model, score it by mix design, and save the artifact."""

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
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from concrete_optimizer import cost, data, evaluate, model

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["dummy_mean", "ridge_engineered", "random_forest", "gradient_boosting"]
CHOSEN = "gradient_boosting"


def main() -> None:
    df = data.load_clean()
    prices = cost.load_prices()

    results = [result.as_row() for result in model.cross_validate_by_mix(df, MODELS)]
    pd.DataFrame(results).to_csv(ROOT / "reports" / "model_cv.csv", index=False)

    estimator = model.fit_final(df, CHOSEN)
    joblib.dump(estimator, ROOT / "models" / "strength_model.joblib")

    held_out = evaluate.held_out_28day(df, prices)
    held_out.to_csv(ROOT / "reports" / "heldout_28day.csv", index=False)
    metrics = {
        "chosen_model": CHOSEN,
        "grouped_cv": results,
        "heldout_28day": {
            "n": int(len(held_out)),
            "rmse": round(float(root_mean_squared_error(held_out["strength"], held_out["predicted_strength"])), 3),
            "mae": round(float(mean_absolute_error(held_out["strength"], held_out["predicted_strength"])), 3),
            "r2": round(float(r2_score(held_out["strength"], held_out["predicted_strength"])), 4),
        },
    }
    (ROOT / "reports" / "model_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
