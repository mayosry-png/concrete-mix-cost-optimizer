"""The raw file must be what we think it is, and cleaning must be reproducible."""

import pytest

from concrete_optimizer import data


def test_raw_file_shape(raw):
    assert raw.shape == (1030, 9)
    assert list(raw.columns) == list(data.RAW_TO_CLEAN.values())


def test_clean_drops_exact_duplicates(raw):
    clean = data.clean(raw)
    assert len(clean) == 1005
    assert clean.attrs["duplicates_removed"] == 25
    assert not clean.duplicated().any()


def test_mix_ids_group_identical_designs(clean):
    assert clean["mix_id"].nunique() == 428
    same = clean[clean["mix_id"] == "M000"]
    assert same[data.COMPONENTS].drop_duplicates().shape[0] == 1


def test_validate_rejects_impossible_value(raw):
    broken = raw.copy()
    broken.loc[0, "cement"] = 5000.0
    with pytest.raises(data.DataValidationError):
        data.validate(broken)


def test_validate_rejects_missing_column(raw):
    with pytest.raises(data.DataValidationError):
        data.validate(raw.drop(columns=["age"]))


def test_validate_rejects_missing_values(raw):
    broken = raw.copy()
    broken.loc[3, "water"] = float("nan")
    with pytest.raises(data.DataValidationError):
        data.validate(broken)
