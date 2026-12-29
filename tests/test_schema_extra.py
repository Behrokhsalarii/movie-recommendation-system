from __future__ import annotations

import pytest

from recsys.data.schema import validate_ratings


def test_schema_null_and_empty_checks(tiny_dataset) -> None:
    with pytest.raises(ValueError, match="empty"):
        validate_ratings(tiny_dataset.ratings.iloc[0:0])
    invalid = tiny_dataset.ratings.copy()
    invalid.loc[invalid.index[0], "rating"] = None
    with pytest.raises(ValueError, match="null"):
        validate_ratings(invalid)
    invalid_ids = tiny_dataset.ratings.copy()
    invalid_ids.loc[invalid_ids.index[0], "user_id"] = -1
    with pytest.raises(ValueError, match="positive"):
        validate_ratings(invalid_ids)
