"""Observed-pair matrix factorization with L2 regularization."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numba import njit

from recsys.data.schema import Dataset
from recsys.models.base import BaseRecommender


@njit(cache=True)
def _sgd_factorize(
    user_index: np.ndarray,
    item_index: np.ndarray,
    ratings: np.ndarray,
    n_users: int,
    n_items: int,
    n_factors: int,
    learning_rate: float,
    regularization: float,
    epochs: int,
    seed: int,
    global_mean: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    np.random.seed(seed)
    user_factors = np.random.normal(0.0, 0.1, (n_users, n_factors))
    item_factors = np.random.normal(0.0, 0.1, (n_items, n_factors))
    user_bias = np.zeros(n_users, dtype=np.float64)
    item_bias = np.zeros(n_items, dtype=np.float64)
    indices = np.arange(len(ratings))
    for _ in range(epochs):
        np.random.shuffle(indices)
        for index in indices:
            u = user_index[index]
            i = item_index[index]
            prediction = global_mean + user_bias[u] + item_bias[i]
            for factor in range(n_factors):
                prediction += user_factors[u, factor] * item_factors[i, factor]
            error = ratings[index] - prediction
            old_user_bias = user_bias[u]
            old_item_bias = item_bias[i]
            user_bias[u] = old_user_bias + learning_rate * (error - regularization * old_user_bias)
            item_bias[i] = old_item_bias + learning_rate * (error - regularization * old_item_bias)
            for factor in range(n_factors):
                old_user = user_factors[u, factor]
                old_item = item_factors[i, factor]
                user_factors[u, factor] = old_user + learning_rate * (
                    error * old_item - regularization * old_user
                )
                item_factors[i, factor] = old_item + learning_rate * (
                    error * old_user - regularization * old_item
                )
    return user_factors, item_factors, user_bias, item_bias


class BiasMFRecommender(BaseRecommender):
    """Biased matrix factorization trained only on observed rating pairs.

    Missing cells are never converted to zero. Predictions are clipped to the
    original [1, 5] rating scale at the inference boundary.
    """

    name = "bias_mf"
    supports_rating = True

    def __init__(
        self,
        n_factors: int = 32,
        regularization: float = 0.05,
        learning_rate: float = 0.01,
        epochs: int = 80,
        seed: int = 42,
    ) -> None:
        self.n_factors = n_factors
        self.regularization = regularization
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.seed = seed

    def fit(self, train: pd.DataFrame, dataset: Dataset) -> BiasMFRecommender:
        self._initialize(train, dataset)
        user_index_float = train["user_id"].map(self.user_to_index).to_numpy(dtype=float)
        item_index_float = train["item_id"].map(self.item_to_index).to_numpy(dtype=float)
        if np.isnan(user_index_float).any() or np.isnan(item_index_float).any():
            raise ValueError("Training IDs are not present in the metadata maps")
        user_index = user_index_float.astype(np.int64)
        item_index = item_index_float.astype(np.int64)
        (
            self._user_factors,
            self._item_factors,
            self._user_bias,
            self._item_bias,
        ) = _sgd_factorize(
            user_index,
            item_index,
            train["rating"].to_numpy(dtype=np.float64),
            len(self.user_ids),
            len(self.catalog_ids),
            int(self.n_factors),
            float(self.learning_rate),
            float(self.regularization),
            int(self.epochs),
            int(self.seed),
            float(self.global_mean),
        )
        # Items with no observed training interaction receive a neutral vector;
        # this avoids treating an all-zero/missing item as a strong recommendation.
        observed_items = np.zeros(len(self.catalog_ids), dtype=bool)
        observed_items[np.unique(item_index)] = True
        self._item_factors[~observed_items] = 0.0
        self._item_bias[~observed_items] = 0.0
        return self

    def _raw_scores(self, user_index: int) -> np.ndarray:
        return np.asarray(
            (
                self.global_mean
                + self._user_bias[user_index]
                + self._item_bias
                + self._item_factors @ self._user_factors[user_index]
            ),
            dtype=float,
        )

    def score_all(self, user_id: int) -> np.ndarray:
        index = self.user_to_index.get(int(user_id))
        if index is None or self.user_counts[index] == 0:
            return self.fallback_scores()
        return np.clip(self._raw_scores(index), 1.0, 5.0)

    def predict(self, user_id: int, item_id: int) -> float:
        item_index = self.item_to_index.get(int(item_id))
        if item_index is None:
            return self.global_mean
        user_index = self.user_to_index.get(int(user_id))
        if user_index is None or self.user_counts[user_index] == 0:
            return float(np.clip(self.global_mean + self._item_bias[item_index], 1.0, 5.0))
        return float(np.clip(self._raw_scores(user_index)[item_index], 1.0, 5.0))

    def predict_many(self, user_ids: Sequence[int], item_ids: Sequence[int]) -> np.ndarray:
        u_idx = np.array([self.user_to_index.get(int(u), -1) for u in user_ids], dtype=int)
        i_idx = np.array([self.item_to_index.get(int(i), -1) for i in item_ids], dtype=int)
        safe_u = np.maximum(u_idx, 0)
        safe_i = np.maximum(i_idx, 0)
        user_bias = np.where(u_idx >= 0, self._user_bias[safe_u], 0.0)
        factors = np.sum(self._user_factors[safe_u] * self._item_factors[safe_i], axis=1)
        item_bias = np.where(i_idx >= 0, self._item_bias[safe_i], 0.0)
        known_user = (u_idx >= 0) & (self.user_counts[safe_u] > 0)
        prediction = self.global_mean + np.where(known_user, user_bias + factors, 0.0) + item_bias
        return np.asarray(np.clip(prediction, 1.0, 5.0), dtype=float)
