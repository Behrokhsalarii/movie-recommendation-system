"""Personalized content-based recommendation with a safe cold-start path."""

from __future__ import annotations

import numpy as np
import pandas as pd

from recsys.data.schema import Dataset
from recsys.features.content import ContentFeatures, build_content_features
from recsys.models.base import BaseRecommender


class ContentRecommender(BaseRecommender):
    """Build a weighted user profile from liked item-content vectors."""

    name = "content"
    supports_rating = False

    def fit(self, train: pd.DataFrame, dataset: Dataset) -> ContentRecommender:
        self._initialize(train, dataset)
        features: ContentFeatures = build_content_features(dataset.movies)
        self.features = features
        if not np.array_equal(features.item_ids, self.catalog_ids):
            raise ValueError("Content feature item order does not match catalog order")
        self._feature_matrix = features.matrix
        profiles = np.zeros((len(self.user_ids), features.matrix.shape[1]), dtype=float)
        for user_id, group in train.groupby("user_id"):
            user_index = self.user_to_index.get(int(user_id))
            if user_index is None:
                continue
            indices = np.array(
                [self.item_to_index[int(item)] for item in group["item_id"]], dtype=int
            )
            # Positive-only weighting prevents disliked items from becoming a
            # second profile; low-rated items still receive a small weight.
            weights = np.maximum(group["rating"].to_numpy(dtype=float) - self.global_mean, 0.05)
            vector = np.asarray(
                features.matrix[indices].multiply(weights[:, None]).sum(axis=0)
            ).ravel()
            vector /= max(float(weights.sum()), 1e-8)
            norm = float(np.linalg.norm(vector))
            profiles[user_index] = vector / norm if norm > 0 else 0.0
        self._profiles = profiles
        if profiles.shape[0] and np.any(profiles):
            score_matrix = (features.matrix @ profiles.T).T
            self._score_matrix = np.asarray(score_matrix, dtype=float)
        else:
            self._score_matrix = np.zeros((len(self.user_ids), len(self.catalog_ids)), dtype=float)
        return self

    def score_all(self, user_id: int) -> np.ndarray:
        index = self.user_to_index.get(int(user_id))
        if index is None or not np.any(self._profiles[index]):
            return self.fallback_scores()
        return np.asarray(self._score_matrix[index].copy(), dtype=float)

    def similar(self, item_id: int, k: int = 10) -> list[int]:
        """Return content-similar items, explicitly excluding the query item."""
        index = self.item_to_index.get(int(item_id))
        if index is None:
            return []
        query = self._feature_matrix[index]
        similarities = np.asarray((self._feature_matrix @ query.T).toarray()).ravel()
        similarities[index] = -np.inf
        order = sorted(
            (i for i in range(len(self.catalog_ids)) if np.isfinite(similarities[i])),
            key=lambda i: (-float(similarities[i]), int(self.catalog_ids[i])),
        )
        return [int(self.catalog_ids[i]) for i in order[:k]]
