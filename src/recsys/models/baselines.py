"""Reference baselines and regularized bias models."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from recsys.data.schema import Dataset
from recsys.models.base import BaseRecommender


class RandomRecommender(BaseRecommender):
    """Seeded random scores and random rating predictions."""

    name = "random"
    supports_rating = True

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def fit(self, train: pd.DataFrame, dataset: Dataset) -> RandomRecommender:
        self._initialize(train, dataset)
        rng = np.random.default_rng(self.seed)
        self._random_scores = rng.random((len(self.user_ids), len(self.catalog_ids)))
        self._unknown_scores = rng.random(len(self.catalog_ids))
        return self

    def score_all(self, user_id: int) -> np.ndarray:
        index = self.user_to_index.get(int(user_id))
        return (
            self._random_scores[index].copy() if index is not None else self._unknown_scores.copy()
        )

    def predict(self, user_id: int, item_id: int) -> float:
        rng = np.random.default_rng(self.seed + int(user_id) * 100003 + int(item_id))
        return float(rng.uniform(1.0, 5.0))


class GlobalMeanRecommender(BaseRecommender):
    """Predict the training global mean for every pair."""

    name = "global_mean"
    supports_rating = True

    def fit(self, train: pd.DataFrame, dataset: Dataset) -> GlobalMeanRecommender:
        self._initialize(train, dataset)
        return self

    def score_all(self, user_id: int) -> np.ndarray:
        return np.full(len(self.catalog_ids), self.global_mean, dtype=float)

    def predict(self, user_id: int, item_id: int) -> float:
        return self.global_mean


class UserMeanRecommender(BaseRecommender):
    """Shrink each user's mean toward the global mean."""

    name = "user_mean"
    supports_rating = True

    def __init__(self, prior_strength: float = 10.0) -> None:
        self.prior_strength = prior_strength

    def fit(self, train: pd.DataFrame, dataset: Dataset) -> UserMeanRecommender:
        self._initialize(train, dataset)
        sums = (
            train.groupby("user_id")["rating"]
            .sum()
            .reindex(self.user_ids, fill_value=0.0)
            .to_numpy()
        )
        counts = self.user_counts.astype(float)
        prior = max(self.prior_strength, 1e-8)
        self._means = (sums + prior * self.global_mean) / (counts + prior)
        return self

    def _mean_for(self, user_id: int) -> float:
        index = self.user_to_index.get(int(user_id))
        return float(self._means[index]) if index is not None else self.global_mean

    def score_all(self, user_id: int) -> np.ndarray:
        return np.full(len(self.catalog_ids), self._mean_for(user_id), dtype=float)

    def predict(self, user_id: int, item_id: int) -> float:
        return self._mean_for(user_id)


class ItemMeanRecommender(BaseRecommender):
    """Shrink each item's mean toward the global mean."""

    name = "item_mean"
    supports_rating = True

    def __init__(self, prior_strength: float = 10.0) -> None:
        self.prior_strength = prior_strength

    def fit(self, train: pd.DataFrame, dataset: Dataset) -> ItemMeanRecommender:
        self._initialize(train, dataset)
        sums = (
            train.groupby("item_id")["rating"]
            .sum()
            .reindex(self.catalog_ids, fill_value=0.0)
            .to_numpy()
        )
        counts = self.item_counts
        prior = max(self.prior_strength, 1e-8)
        self._means = (sums + prior * self.global_mean) / (counts + prior)
        return self

    def score_all(self, user_id: int) -> np.ndarray:
        return np.asarray(self._means.copy(), dtype=float)

    def predict(self, user_id: int, item_id: int) -> float:
        index = self.item_to_index.get(int(item_id))
        return float(self._means[index]) if index is not None else self.global_mean

    def predict_many(self, user_ids: Sequence[int], item_ids: Sequence[int]) -> np.ndarray:
        return np.array(
            [self.predict(user, item) for user, item in zip(user_ids, item_ids, strict=True)],
            dtype=float,
        )


class PopularityRecommender(BaseRecommender):
    """Beta-style smoothed item popularity baseline."""

    name = "popularity"
    supports_rating = True

    def __init__(self, prior_strength: float = 25.0) -> None:
        self.prior_strength = prior_strength

    def fit(self, train: pd.DataFrame, dataset: Dataset) -> PopularityRecommender:
        self._initialize(train, dataset)
        self._scores = self.item_counts.astype(float).copy()
        self._rating_scores = self._smoothed_popularity(self.prior_strength)
        return self

    def score_all(self, user_id: int) -> np.ndarray:
        return self._scores.copy()

    def predict(self, user_id: int, item_id: int) -> float:
        index = self.item_to_index.get(int(item_id))
        return float(self._rating_scores[index]) if index is not None else self.global_mean

    def predict_many(self, user_ids: Sequence[int], item_ids: Sequence[int]) -> np.ndarray:
        return np.array(
            [self.predict(user, item) for user, item in zip(user_ids, item_ids, strict=True)],
            dtype=float,
        )


class BiasOnlyRecommender(BaseRecommender):
    """Regularized ``mu + b_user + b_item`` model fitted on observed pairs."""

    name = "bias_only"
    supports_rating = True

    def __init__(self, regularization: float = 0.05, iterations: int = 100) -> None:
        self.regularization = regularization
        self.iterations = iterations

    def fit(self, train: pd.DataFrame, dataset: Dataset) -> BiasOnlyRecommender:
        self._initialize(train, dataset)
        user_index = train["user_id"].map(self.user_to_index).to_numpy(dtype=int)
        item_index = train["item_id"].map(self.item_to_index).to_numpy(dtype=int)
        ratings = train["rating"].to_numpy(dtype=float)
        user_counts = np.bincount(user_index, minlength=len(self.user_ids)).astype(float)
        item_counts = np.bincount(item_index, minlength=len(self.catalog_ids)).astype(float)
        self._user_bias = np.zeros(len(self.user_ids), dtype=float)
        self._item_bias = np.zeros(len(self.catalog_ids), dtype=float)
        reg = max(float(self.regularization), 1e-8)
        for _ in range(self.iterations):
            self._user_bias = np.bincount(
                user_index,
                weights=ratings - self.global_mean - self._item_bias[item_index],
                minlength=len(self.user_ids),
            ) / (user_counts + reg)
            self._item_bias = np.bincount(
                item_index,
                weights=ratings - self.global_mean - self._user_bias[user_index],
                minlength=len(self.catalog_ids),
            ) / (item_counts + reg)
        return self

    def _known_user_scores(self, user_index: int) -> np.ndarray:
        return np.asarray(
            self.global_mean + self._user_bias[user_index] + self._item_bias, dtype=float
        )

    def score_all(self, user_id: int) -> np.ndarray:
        index = self.user_to_index.get(int(user_id))
        if index is None:
            return self.fallback_scores()
        return np.clip(self._known_user_scores(index), 1.0, 5.0)

    def predict(self, user_id: int, item_id: int) -> float:
        user_index = self.user_to_index.get(int(user_id))
        item_index = self.item_to_index.get(int(item_id))
        if item_index is None:
            return self.global_mean
        user_bias = self._user_bias[user_index] if user_index is not None else 0.0
        return float(np.clip(self.global_mean + user_bias + self._item_bias[item_index], 1.0, 5.0))

    def predict_many(self, user_ids: Sequence[int], item_ids: Sequence[int]) -> np.ndarray:
        u_idx = np.array([self.user_to_index.get(int(u), -1) for u in user_ids], dtype=int)
        i_idx = np.array([self.item_to_index.get(int(i), -1) for i in item_ids], dtype=int)
        user_bias = np.where(u_idx >= 0, self._user_bias[np.maximum(u_idx, 0)], 0.0)
        item_bias = np.where(i_idx >= 0, self._item_bias[np.maximum(i_idx, 0)], 0.0)
        return np.asarray(np.clip(self.global_mean + user_bias + item_bias, 1.0, 5.0), dtype=float)
