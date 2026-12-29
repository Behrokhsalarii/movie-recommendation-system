from __future__ import annotations

import pandas as pd
import pytest

from recsys.data.schema import validate_ratings
from recsys.data.split import random_split, refit_on_train_validation, temporal_split


def test_temporal_and_random_splits_are_disjoint(tiny_dataset) -> None:
    temporal = temporal_split(
        tiny_dataset.ratings,
        test_fraction=0.20,
        validation_fraction=0.20,
        min_train=2,
        min_holdout=1,
    )
    random = random_split(
        tiny_dataset.ratings,
        seed=7,
        test_fraction=0.20,
        validation_fraction=0.20,
        min_train=2,
        min_holdout=1,
    )
    for split in (temporal, random):
        keys = ["user_id", "item_id", "timestamp"]
        train_test = split.train.merge(split.test, on=keys)
        train_validation = split.train.merge(split.validation, on=keys)
        validation_test = split.validation.merge(split.test, on=keys)
        assert train_test.empty and train_validation.empty and validation_test.empty
        assert set(split.train["user_id"]) == set(tiny_dataset.ratings["user_id"])
        assert split.summary()["train_rows"] == len(split.train)


def test_final_refit_keeps_test_disjoint_and_marks_validation_as_seen(tiny_dataset) -> None:
    split = temporal_split(
        tiny_dataset.ratings,
        test_fraction=0.20,
        validation_fraction=0.20,
        min_train=2,
        min_holdout=1,
    )
    final = refit_on_train_validation(split)
    assert len(final.train) == len(split.train) + len(split.validation)
    assert not final.train.merge(final.test, on=["user_id", "item_id"]).shape[0]
    validation_items = set(map(tuple, final.validation[["user_id", "item_id"]].to_numpy()))
    final_history = set(map(tuple, final.train[["user_id", "item_id"]].to_numpy()))
    assert validation_items <= final_history
    assert not validation_items & set(map(tuple, final.test[["user_id", "item_id"]].to_numpy()))


def test_rating_schema_rejects_duplicates_and_out_of_range(tiny_dataset) -> None:
    duplicate = pd.concat([tiny_dataset.ratings, tiny_dataset.ratings.head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_ratings(duplicate)
    invalid = tiny_dataset.ratings.copy()
    invalid.loc[invalid.index[0], "rating"] = 9
    with pytest.raises(ValueError, match="interval"):
        validate_ratings(invalid)
