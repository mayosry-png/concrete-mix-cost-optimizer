"""Validate the raw UCI file and write the cleaned frame used by everything else."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow "python scripts/xx.py" from the repo root
    sys.path.insert(0, str(ROOT))

import json
from pathlib import Path

from concrete_optimizer import data

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    df = data.load_clean()
    df.to_csv(out / "concrete_clean.csv", index=False)
    summary = {
        "raw_records": len(data.load_raw()),
        "duplicates_removed": int(df.attrs.get("duplicates_removed", 0)),
        "records": len(df),
        "mix_designs": int(df["mix_id"].nunique()),
        "records_at_28_days": int((df["age"] == 28).sum()),
        "age_values": sorted(int(a) for a in df["age"].unique()),
        "component_ranges": {
            column: {"min": float(df[column].min()), "max": float(df[column].max())}
            for column in data.COMPONENTS
        },
        "strength_range": {"min": float(df["strength"].min()), "max": float(df["strength"].max())},
        "mean_strength": round(float(df["strength"].mean()), 3),
    }
    (ROOT / "reports" / "data_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
