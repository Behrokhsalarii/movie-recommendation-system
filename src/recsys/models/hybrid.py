"""Validated rank-fusion hybrid with explicit cold-start behavior."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from recsys.data.schema import Dataset
from recsys.models.base import BaseRecommender, rank_normalize


class HybridRecommender(BaseRecommender):
    """Fuse MF, EASE and content ranks without mixing incompatible scales.

    ``content_weight`` and ``ease_weight`` are selected on validation data.
    Users with fewer than five observed interactions use a content/popularity
    path; users with no history use popularity only. This is an explicit
    strategy, not an untested claim of cold-start correctness.
    """

    name = "hybrid"
    supports_rating = False

    def __init__(
        self,
        mf: BaseRecommender,
        ease: BaseRecommender,
        content: BaseRecommender,
        popularity: BaseRecommender,
        content_weight: float = 0.20,
        ease_weight: float = 0.40,
    ) -> None:
        self.mf = mf
        self.ease = ease
        self.content = content
        self.popularity = popularity
        self.content_weight = float(content_weight)
        self.ease_weight = float(ease_weight)

    def fit(self, train: pd.DataFrame, dataset: Dataset) -> HybridRecommender:
        self._initialize(train, dataset)
        if (
            self.content_weight < 0
            or self.ease_weight < 0
            or self.content_weight + self.ease_weight >= 1
        ):
            raise ValueError("Hybrid weights must be non-negative and leave a positive MF weight")
        return self

    def _known_strategy_scores(self, user_id: int) -> np.ndarray:
        activity = self.activity(user_id)
        if activity == 0:
            return self.popularity.score_all(user_id)
        content_rank = rank_normalize(self.content.score_all(user_id))
        if activity < 5:
            popularity_rank = rank_normalize(self.popularity.score_all(user_id))
            return np.asarray(0.25 * content_rank + 0.75 * popularity_rank, dtype=float)
        mf_rank = rank_normalize(self.mf.score_all(user_id))
        ease_rank = rank_normalize(self.ease.score_all(user_id))
        mf_weight = 1.0 - self.content_weight - self.ease_weight
        return np.asarray(
            mf_weight * mf_rank + self.ease_weight * ease_rank + self.content_weight * content_rank,
            dtype=float,
        )

    def score_all(self, user_id: int) -> np.ndarray:
        return self._known_strategy_scores(int(user_id))

    def explain(self, user_id: int, k: int = 10) -> dict[str, Any]:
        """Return recommendations plus auditable component ranks and strategy."""
        user_id = int(user_id)
        activity = self.activity(user_id)
        if activity == 0:
            strategy = "popularity_fallback_no_history"
        elif activity < 5:
            strategy = "content_popularity_low_activity"
        else:
            strategy = "rank_fusion_mf_ease_content"
        scores = self.score_all(user_id)
        recommendations = self.recommend(user_id, k=k)
        component_scores: dict[str, list[float]] = {}
        if activity >= 5:
            for label, model in (("mf", self.mf), ("ease", self.ease), ("content", self.content)):
                component_scores[label] = [
                    float(rank_normalize(model.score_all(user_id))[self.item_to_index[item]])
                    for item in recommendations
                ]
        return {
            "user_id": user_id,
            "strategy": strategy,
            "activity": activity,
            "content_weight": self.content_weight if activity >= 5 else 0.25,
            "ease_weight": self.ease_weight if activity >= 5 else 0.0,
            "recommendations": [
                {
                    "item_id": item,
                    "score": float(scores[self.item_to_index[item]]),
                    "component_ranks": {
                        label: values[i] for label, values in component_scores.items()
                    },
                }
                for i, item in enumerate(recommendations)
            ],
        }
