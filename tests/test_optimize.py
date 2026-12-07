"""The optimizer must return a candidate that clears the target, or say it cannot."""

import pytest

from concrete_optimizer import model, optimize


def test_real_pool_has_one_row_per_mix(clean):
    pool = optimize.real_mix_pool(clean, age=28)
    assert (pool["age"] == 28).all()
    assert pool["mix_id"].is_unique
    assert len(pool) == clean[clean["age"] == 28]["mix_id"].nunique()


def test_sampled_candidates_respect_constraints(clean):
    candidates = optimize.sample_candidates(clean, n=2000, seed=7)
    binder = candidates["cement"] + candidates["slag"] + candidates["fly_ash"]
    assert binder.between(optimize.MIN_BINDER, optimize.MAX_BINDER).all()
    water_binder = candidates["water"] / binder
    assert water_binder.between(*optimize.WATER_BINDER_RANGE).all()
    assert (candidates["superplasticizer"] <= optimize.MAX_SP_FRACTION * binder).all()
    aggregate = candidates["coarse_aggregate"] + candidates["fine_aggregate"]
    assert aggregate.between(*optimize.TOTAL_AGGREGATE_RANGE).all()


def test_sampling_is_reproducible(clean):
    first = optimize.sample_candidates(clean, n=500, seed=11)
    second = optimize.sample_candidates(clean, n=500, seed=11)
    assert first.equals(second)


def test_recommendation_clears_the_target(clean, prices):
    estimator = model.fit_final(clean, "gradient_boosting")
    pool = optimize.real_mix_pool(clean, age=28)
    best = optimize.recommend(estimator, pool, prices, target=30, margin=5.0)
    assert best.predicted_mpa >= 35.0
    assert best.cost_usd_per_m3 > 0
    assert best.mix_id is not None


def test_impossible_target_raises(clean, prices):
    estimator = model.fit_final(clean, "gradient_boosting")
    pool = optimize.real_mix_pool(clean, age=28)
    with pytest.raises(ValueError):
        optimize.recommend(estimator, pool, prices, target=200, margin=0.0)


def test_table_has_one_row_per_reachable_target(clean, prices):
    estimator = model.fit_final(clean, "gradient_boosting")
    pool = optimize.real_mix_pool(clean, age=28)
    table = optimize.recommendation_table(estimator, pool, prices, [20, 30, 40], margin=0.0)
    assert list(table["target_mpa"]) == [20, 30, 40]
    assert table["cost_usd_per_m3"].is_monotonic_increasing
