"""Engineered features must be the ratios a technologist would recognise."""

import numpy as np
import pytest

from concrete_optimizer import features


def test_binder_is_the_sum_of_the_three_binders(clean):
    frame = features.add_features(clean)
    expected = frame["cement"] + frame["slag"] + frame["fly_ash"]
    assert np.allclose(frame["binder"], expected)


def test_water_binder_ratio(clean):
    row = features.add_features(clean).iloc[0]
    assert row["water_binder"] == pytest.approx(row["water"] / row["binder"])


def test_log_age(clean):
    frame = features.add_features(clean)
    assert np.allclose(frame["log_age"], np.log(frame["age"]))


def test_feature_columns_order_is_stable():
    engineered = features.feature_columns(True)
    assert engineered[: len(features.BASE)] == features.BASE
    assert engineered == features.feature_columns(True)
