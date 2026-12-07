"""Validation must be grouped by mix design, and every row must get a prediction."""

import numpy as np
import pytest
from sklearn.model_selection import GroupKFold

from concrete_optimizer import model


def test_grouped_splits_never_share_a_mix(clean):
    X, y = model.design_matrix(clean)
    groups = clean["mix_id"].to_numpy()
    for train_idx, test_idx in GroupKFold(n_splits=5).split(X, y, groups):
        assert not set(groups[train_idx]) & set(groups[test_idx])


def test_held_out_predictions_cover_every_row(clean):
    predicted = model.held_out_predictions(clean, "ridge_engineered", n_splits=3)
    assert len(predicted) == len(clean)
    assert predicted["predicted_strength"].notna().all()


def test_mean_baseline_matches_the_spread_of_the_target(clean):
    result = model.cross_validate_by_mix(clean, ["dummy_mean"], n_splits=3)[0]
    assert result.rmse_mean == pytest.approx(clean["strength"].std(), rel=0.1)


def test_engineered_model_beats_the_mean_baseline(clean):
    results = {result.name: result for result in model.cross_validate_by_mix(clean, ["dummy_mean", "ridge_engineered"], n_splits=3)}
    assert results["ridge_engineered"].rmse_mean < 0.6 * results["dummy_mean"].rmse_mean


def test_predictions_are_finite(clean):
    estimator = model.fit_final(clean, "gradient_boosting")
    predicted = model.predict_frame(estimator, clean.head(50))
    assert np.isfinite(predicted).all()
