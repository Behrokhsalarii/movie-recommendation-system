from __future__ import annotations

import numpy as np
import pytest

from recsys.models.base import rank_normalize
from recsys.models.baselines import PopularityRecommender
from recsys.models.content import ContentRecommender
from recsys.models.hybrid import HybridRecommender
from recsys.models.linear import EASERecommender
from recsys.models.mf import BiasMFRecommender


def test_hybrid_explain_and_fallbacks(tiny_dataset) -> None:
    train = tiny_dataset.ratings
    popularity = PopularityRecommender().fit(train, tiny_dataset)
    mf = BiasMFRecommender(n_factors=2, epochs=1, seed=1).fit(train, tiny_dataset)
    ease = EASERecommender(regularization=2).fit(train, tiny_dataset)
    content = ContentRecommender().fit(train, tiny_dataset)
    hybrid = HybridRecommender(
        mf, ease, content, popularity, content_weight=0.2, ease_weight=0.4
    ).fit(train, tiny_dataset)
    user = int(train["user_id"].iloc[0])
    assert len(hybrid.recommend(user, k=2)) <= 2
    explanation = hybrid.explain(user, k=2)
    assert explanation["strategy"] in {
        "rank_fusion_mf_ease_content",
        "content_popularity_low_activity",
    }
    assert hybrid.recommend(999999, k=2)
    with pytest.raises(ValueError):
        HybridRecommender(mf, ease, content, popularity, content_weight=0.8, ease_weight=0.8).fit(
            train, tiny_dataset
        )


def test_base_helpers_and_rank_normalization(tiny_dataset) -> None:
    model = PopularityRecommender().fit(tiny_dataset.ratings, tiny_dataset)
    user = int(tiny_dataset.ratings["user_id"].iloc[0])
    assert model.activity(user) > 0
    assert not model.history(999999).shape[0]
    values = model.score(user, (item for item in [101, 999999]))
    assert values.shape == (2,) and values[1] == model.global_mean
    assert len(model.recommend(user, k=1, candidate_items=[101, 202], exclude_item_id=101)) <= 1
    normalized = rank_normalize(np.array([1.0, 1.0, 2.0]))
    assert normalized.shape == (3,) and normalized.min() >= 0 and normalized.max() <= 1
    assert rank_normalize(np.array([])).size == 0


def test_mf_unknown_ids_are_safe(tiny_dataset) -> None:
    model = BiasMFRecommender(n_factors=2, epochs=1, seed=1).fit(tiny_dataset.ratings, tiny_dataset)
    assert 1.0 <= model.predict(999999, 101) <= 5.0
    assert 1.0 <= model.predict(10, 999999) <= 5.0
    values = model.predict_many([999999, 10], [101, 999999])
    assert values.shape == (2,) and np.isfinite(values).all()
    assert model.score_all(999999).shape == model.catalog_ids.shape
