from __future__ import annotations

import numpy as np
import pytest

from recsys.models.baselines import (
    BiasOnlyRecommender,
    GlobalMeanRecommender,
    ItemMeanRecommender,
    PopularityRecommender,
    RandomRecommender,
    UserMeanRecommender,
)
from recsys.models.content import ContentRecommender
from recsys.models.knn import ItemKNNRecommender, UserKNNRecommender
from recsys.models.linear import EASERecommender
from recsys.models.mf import BiasMFRecommender


def factories():
    return [
        RandomRecommender(seed=1),
        GlobalMeanRecommender(),
        UserMeanRecommender(),
        ItemMeanRecommender(),
        PopularityRecommender(),
        BiasOnlyRecommender(iterations=5),
        ContentRecommender(),
        ItemKNNRecommender(neighbors=2, shrinkage=2),
        UserKNNRecommender(neighbors=2, shrinkage=2),
        BiasMFRecommender(n_factors=3, epochs=2, seed=1),
        EASERecommender(regularization=2),
    ]


@pytest.mark.parametrize("model", factories(), ids=lambda model: model.name)
def test_common_contract_and_cold_start(model, tiny_dataset) -> None:
    model.fit(tiny_dataset.ratings, tiny_dataset)
    user_id = int(tiny_dataset.ratings["user_id"].iloc[0])
    seen = set(tiny_dataset.ratings[tiny_dataset.ratings["user_id"] == user_id]["item_id"])
    recommendations = model.recommend(user_id, k=2)
    assert len(recommendations) == len(set(recommendations))
    assert not seen.intersection(recommendations)
    assert len(model.recommend(999999, k=2)) <= 2
    if model.supports_rating:
        prediction = model.predict(user_id, int(tiny_dataset.ratings["item_id"].iloc[0]))
        assert prediction is not None and 1.0 <= prediction <= 5.0
    else:
        assert model.predict(user_id, 101) is None


def test_content_similar_excludes_query_and_ease_diagonal_is_zero(tiny_dataset) -> None:
    content = ContentRecommender().fit(tiny_dataset.ratings, tiny_dataset)
    similar = content.similar(101, k=3)
    assert 101 not in similar
    ease = EASERecommender(regularization=2).fit(tiny_dataset.ratings, tiny_dataset)
    assert np.allclose(np.diag(ease._weights), 0.0)


def test_mf_is_seeded_and_predictions_are_clipped(tiny_dataset) -> None:
    first = BiasMFRecommender(n_factors=3, epochs=3, seed=42).fit(
        tiny_dataset.ratings, tiny_dataset
    )
    second = BiasMFRecommender(n_factors=3, epochs=3, seed=42).fit(
        tiny_dataset.ratings, tiny_dataset
    )
    users = tiny_dataset.ratings["user_id"].head(5).astype(int).tolist()
    items = tiny_dataset.ratings["item_id"].head(5).astype(int).tolist()
    assert np.allclose(first.predict_many(users, items), second.predict_many(users, items))
    assert np.all((first.predict_many(users, items) >= 1) & (first.predict_many(users, items) <= 5))
