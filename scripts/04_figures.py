"""Draw the figures in reports/figures from the tables the pipeline wrote."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from concrete_optimizer import cost, data  # noqa: E402

FIG = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"
COMPONENT_LABELS = {
    "cement": "Cement",
    "slag": "Slag",
    "fly_ash": "Fly ash",
    "water": "Water",
    "superplasticizer": "Superplasticizer",
    "coarse_aggregate": "Coarse aggregate",
    "fine_aggregate": "Fine aggregate",
}
COLORS = plt.get_cmap("tab10")


def pareto_front(strength: np.ndarray, cost_values: np.ndarray) -> pd.DataFrame:
    """Cheapest cost among mixes at or above each strength level (measured data only)."""
    order = np.argsort(-strength)
    ordered_strength = strength[order]
    cheapest_above = np.minimum.accumulate(cost_values[order])
    return pd.DataFrame({"strength": ordered_strength[::-1], "cheapest_at_or_above": cheapest_above[::-1]})


def figure_cost_vs_strength(df: pd.DataFrame, prices: pd.DataFrame, recommendations: pd.DataFrame) -> None:
    measured = df[df["age"] == 28].copy()
    measured["cost"] = cost.cost_per_m3(measured, prices)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.scatter(measured["strength"], measured["cost"], s=18, alpha=0.55, color="#4C72B0", label="Mix tested at 28 days")
    front = pareto_front(measured["strength"].to_numpy(), measured["cost"].to_numpy())
    ax.plot(front["strength"], front["cheapest_at_or_above"], color="#C44E52", lw=2, label="Cheapest mix at or above this strength")
    picks = recommendations[(recommendations["pool"] == "real mix") & (recommendations["policy"] == "margin")]
    unique = picks.groupby(["predicted_mpa", "cost_usd_per_m3"])["target_mpa"].apply(lambda t: "/".join(str(int(x)) for x in sorted(t))).reset_index()
    ax.scatter(unique["predicted_mpa"], unique["cost_usd_per_m3"], marker="*", s=200, color="#DD8452", edgecolor="black", zorder=5, label="Recommended mix (predicted strength, 5 MPa margin)")
    for index, row in unique.iterrows():
        offset = (8, 8) if index % 2 == 0 else (8, -14)
        ax.annotate(f"target {row['target_mpa']} MPa", (row["predicted_mpa"], row["cost_usd_per_m3"]),
                    textcoords="offset points", xytext=offset, fontsize=8)
    ax.set_xlabel("Measured 28-day compressive strength (MPa)")
    ax.set_ylabel("Material cost (USD per cubic metre)")
    ax.set_title("Cheap mixes are not weak mixes: the cost of strength in 428 tested designs")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "01_cost_vs_strength.png", dpi=160)
    plt.close(fig)


def figure_precision_vs_margin(precision: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for index, (target, block) in enumerate(precision.groupby("target_mpa")):
        block = block.sort_values("margin_mpa")
        ax.plot(block["margin_mpa"], block["precision"] * 100, marker="o", ms=4, lw=1.8, color=COLORS(index % 10), label=f"{target} MPa")
    ax.axhline(95, color="black", ls="--", lw=1)
    ax.annotate("95% confidence", (0.2, 95.6), fontsize=8)
    ax.set_xlabel("Safety margin added to the target before choosing a mix (MPa)")
    ax.set_ylabel("Share of chosen mixes that really met the target (%)")
    ax.set_title("Reliability of the pick, measured on mix designs the model never saw")
    ax.set_ylim(70, 101)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "02_precision_vs_margin.png", dpi=160)
    plt.close(fig)


def figure_cost_of_target(precision: pd.DataFrame, baseline: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    no_margin = precision[precision["margin_mpa"] == 0].set_index("target_mpa")
    with_margin = precision[precision["margin_mpa"] == 5].set_index("target_mpa")
    ax.plot(no_margin.index, no_margin["cheapest_eligible_cost"], marker="o", label="Cheapest pick, no margin")
    ax.plot(with_margin.index, with_margin["cheapest_eligible_cost"], marker="s", label="Cheapest pick, 5 MPa margin")
    ax.plot(baseline["target_mpa"], baseline["median_measured_cost"], marker="^", ls="--", color="grey", label="Median mix that really met the target")
    ax.set_xlabel("Target 28-day strength (MPa)")
    ax.set_ylabel("Material cost (USD per cubic metre)")
    ax.set_title("What each extra megapascal costs, and what the safety margin costs")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "03_cost_of_target.png", dpi=160)
    plt.close(fig)


def figure_cost_breakdown(df: pd.DataFrame, prices: pd.DataFrame, recommendations: pd.DataFrame) -> None:
    picks = recommendations[(recommendations["pool"] == "real mix") & (recommendations["policy"] == "margin")]
    components = list(COMPONENT_LABELS)
    rows = picks[["target_mpa"] + [f"cost_{c}" for c in components]].set_index("target_mpa")
    median_mix = df[df["age"] == 28].median(numeric_only=True)
    median_cost = {f"cost_{c}": median_mix[c] * float(prices.set_index("component").loc[c, "unit_price_usd_per_kg"]) for c in components}
    rows.loc["median mix"] = median_cost
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    bottom = np.zeros(len(rows))
    for index, component in enumerate(components):
        values = rows[f"cost_{component}"].to_numpy()
        ax.bar([str(int(i)) if isinstance(i, (int, float)) and i == i else str(i) for i in rows.index], values, bottom=bottom,
               color=COLORS(index), label=COMPONENT_LABELS[component], width=0.65)
        bottom += values
    ax.set_xlabel("Target 28-day strength (MPa)")
    ax.set_ylabel("Material cost (USD per cubic metre)")
    ax.set_title("Where the money goes: cement still dominates every recommendation")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "04_cost_breakdown.png", dpi=160)
    plt.close(fig)


def figure_parity(held_out: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    ax.scatter(held_out["strength"], held_out["predicted_strength"], s=20, alpha=0.6, color="#4C72B0")
    limits = [0, 90]
    ax.plot(limits, limits, color="black", lw=1)
    ax.fill_between(limits, [l - 5 for l in limits], [l + 5 for l in limits], color="grey", alpha=0.18, label="±5 MPa")
    ax.set_xlim(*limits)
    ax.set_ylim(*limits)
    ax.set_xlabel("Measured 28-day strength (MPa)")
    ax.set_ylabel("Predicted strength (MPa)")
    ax.set_title("Held-out mixes, grouped by mix design")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "05_parity_heldout.png", dpi=160)
    plt.close(fig)


def figure_residuals(held_out: pd.DataFrame) -> None:
    """Where the model is optimistic: residual against measured strength."""
    frame = held_out.copy()
    frame["residual"] = frame["predicted_strength"] - frame["strength"]
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.scatter(frame["strength"], frame["residual"], s=18, alpha=0.55, color="#4C72B0", label="Held-out mix")
    ax.axhline(0, color="black", lw=1)
    frame["band"] = pd.cut(frame["strength"], np.arange(0, 90, 10))
    binned = frame.groupby("band", observed=True)["residual"].agg(["mean", "count"])
    centres = [interval.mid for interval in binned.index]
    ax.plot(centres, binned["mean"], marker="o", color="#C44E52", lw=2, label="Mean residual per 10 MPa band")
    for centre, (_, row) in zip(centres, binned.iterrows()):
        ax.annotate(f"{row['mean']:+.1f}", (centre, row["mean"]), textcoords="offset points", xytext=(0, -14), fontsize=8, color="#C44E52")
    ax.set_xlabel("Measured 28-day strength (MPa)")
    ax.set_ylabel("Predicted minus measured (MPa)")
    ax.set_title("The model is optimistic where strength is high, which is why the margin has to grow")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "06_residuals.png", dpi=160)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = data.load_clean()
    prices = cost.load_prices()
    recommendations = pd.read_csv(REPORTS / "recommendations.csv")
    precision = pd.read_csv(REPORTS / "reliability_vs_margin.csv")
    baseline = pd.read_csv(REPORTS / "baseline_comparison.csv")
    held_out = pd.read_csv(REPORTS / "heldout_28day.csv")

    figure_cost_vs_strength(df, prices, recommendations)
    figure_precision_vs_margin(precision)
    figure_cost_of_target(precision, baseline)
    figure_cost_breakdown(df, prices, recommendations)
    figure_parity(held_out)
    figure_residuals(held_out)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
