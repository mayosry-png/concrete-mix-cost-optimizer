"""Cost arithmetic must be checkable by hand."""

import pytest

from concrete_optimizer import cost


def test_price_sheet_covers_every_component(prices):
    assert set(prices["component"]) == set(cost.COMPONENTS)
    assert (prices["unit_price_usd_per_kg"] > 0).all()
    assert prices["is_assumption"].isin([True, False]).all()


def test_cost_of_one_mix_matches_hand_calculation(prices, clean):
    row = clean.iloc[0]
    unit = cost.price_map(prices)
    expected = sum(row[component] * unit[component] for component in cost.COMPONENTS)
    assert cost.cost_per_m3(clean.iloc[[0]], prices).iloc[0] == pytest.approx(expected)


def test_breakdown_adds_up_to_total(prices, clean):
    breakdown = cost.cost_breakdown(clean, prices)
    parts = breakdown[[column for column in breakdown.columns if column.startswith("cost_") and column != "cost_total"]]
    assert (parts.sum(axis=1) - breakdown["cost_total"]).abs().max() < 1e-9


def test_more_cement_costs_more(prices, clean):
    row = clean.iloc[[0]].copy()
    heavier = row.copy()
    heavier["cement"] = heavier["cement"] + 50
    assert cost.cost_per_m3(heavier, prices).iloc[0] > cost.cost_per_m3(row, prices).iloc[0]


def test_incomplete_price_sheet_is_rejected(tmp_path, prices):
    broken = prices[prices["component"] != "cement"]
    path = tmp_path / "broken.csv"
    broken.to_csv(path, index=False)
    with pytest.raises(cost.PriceSheetError):
        cost.load_prices(path)
