"""Neighborhood models with explicit rating and top-N views.

Top-N ranking uses binary co-rating cosine similarity: a rating is an observed
interaction, but the numeric rating scale is not an implicit relevance label.
Optional rating estimates use mean-centered adjusted cosine similarity. The
common interface keeps these concerns separate: ``score_all`` is for ranking
and ``predict`` is for the rating task. Both use only training interactions.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from recsys.data.schema import Dataset
from recsys.models.base import BaseRecommender


def _top_k_positive(matrix: np.ndarray, k: int) -> np.ndarray:
    """Keep at most k positive neighbors per row and remove self-similarity."""
    result = np.asarray(matrix, dtype=float).copy()
    np.fill_diagonal(result, 0.0)
    result[result < 0] = 0.0
    if result.shape[0] == 0:
        return result
    k = min(max(int(k), 1), result.shape[1])
    if k < result.shape[1]:
        indices = np.argpartition(-result, kth=k - 1, axis=1)[:, :k]
        mask = np.zeros_like(result, dtype=bool)
        np.put_along_axis(mask, indices, True, axis=1)
        result[~mask] = 0.0
    return result


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = denominator > 1e-12
    result = np.zeros_like(numerator, dtype=float)
    np.divide(numerator, denominator, out=result, where=valid)
    return result, valid


def _item_binary_similarity(
    binary: sparse.csr_matrix, shrinkage: float, neighbors: int
) -> np.ndarray:
    dot = (binary.T @ binary).toarray()
    common = dot.copy()
    norms = np.sqrt(np.maximum(np.diag(dot), 0.0))
    denominator = np.outer(norms, norms)
    similarity = np.zeros_like(dot)
    np.divide(dot, denominator, out=similarity, where=denominator > 1e-12)
    similarity *= common / (common + max(float(shrinkage), 1e-8))
    return _top_k_positive(similarity, neighbors)


def _user_binary_similarity(
    binary: sparse.csr_matrix, shrinkage: float, neighbors: int
) -> np.ndarray:
    dot = (binary @ binary.T).toarray()
    common = dot.copy()
    norms = np.sqrt(np.maximum(np.diag(dot), 0.0))
    denominator = np.outer(norms, norms)
    similarity = np.zeros_like(dot)
    np.divide(dot, denominator, out=similarity, where=denominator > 1e-12)
    similarity *= common / (common + max(float(shrinkage), 1e-8))
    return _top_k_positive(similarity, neighbors)


class ItemKNNRecommender(BaseRecommender):
    """Item-kNN with binary top-N scores and adjusted rating estimates."""

    name = "item_knn"
    supports_rating = True

    def __init__(self, neighbors: int = 30, shrinkage: float = 50.0) -> None:
        self.neighbors = neighbors
        self.shrinkage = shrinkage

    def fit(self, train: pd.DataFrame, dataset: Dataset) -> ItemKNNRecommender:
        self._initialize(train, dataset)
        user_index = train["user_id"].map(self.user_to_index).to_numpy(dtype=int)
        item_index = train["item_id"].map(self.item_to_index).to_numpy(dtype=int)
        ratings = train["rating"].to_numpy(dtype=float)
        sums = (
            train.groupby("item_id")["rating"]
            .sum()
            .reindex(self.catalog_ids, fill_value=0.0)
            .to_numpy()
        )
        self._item_mean = np.where(
            self.item_counts > 0, sums / np.maximum(self.item_counts, 1), self.global_mean
        )
        user_sums = (
            train.groupby("user_id")["rating"]
            .sum()
            .reindex(self.user_ids, fill_value=0.0)
            .to_numpy()
        )
        self._user_mean = np.where(
            self.user_counts > 0,
            (user_sums + 10.0 * self.global_mean) / (self.user_counts + 10.0),
            self.global_mean,
        )
        centered = sparse.csr_matrix(
            (ratings - self._item_mean[item_index], (user_index, item_index)),
            shape=(len(self.user_ids), len(self.catalog_ids)),
        )
        binary = sparse.csr_matrix(
            (np.ones(len(train), dtype=float), (user_index, item_index)),
            shape=centered.shape,
        )
        dot = (centered.T @ centered).toarray()
        common = (binary.T @ binary).toarray()
        norms = np.sqrt(np.maximum(np.diag(dot), 0.0))
        denominator = np.outer(norms, norms)
        rating_similarity = np.zeros_like(dot)
        np.divide(dot, denominator, out=rating_similarity, where=denominator > 1e-12)
        rating_similarity *= common / (common + max(float(self.shrinkage), 1e-8))
        self._rating_similarity = _top_k_positive(rating_similarity, self.neighbors)
        numerator = np.asarray(centered @ self._rating_similarity, dtype=float)
        neighbor_count = np.asarray(binary @ np.abs(self._rating_similarity), dtype=float)
        adjustment, valid = _safe_divide(numerator, neighbor_count)
        prediction = self._item_mean[None, :] + adjustment
        prediction[~valid] = np.broadcast_to(self._user_mean[:, None], prediction.shape)[~valid]
        self._prediction_matrix = np.clip(prediction, 1.0, 5.0)

        self._similarity = _item_binary_similarity(binary, self.shrinkage, self.neighbors)
        self._ranking_score_matrix = np.asarray(binary @ self._similarity, dtype=float)
        return self

    def score_all(self, user_id: int) -> np.ndarray:
        index = self.user_to_index.get(int(user_id))
        if index is None or self.user_counts[index] == 0:
            return self.fallback_scores()
        return np.asarray(self._ranking_score_matrix[index].copy(), dtype=float)

    def predict(self, user_id: int, item_id: int) -> float:
        user_index = self.user_to_index.get(int(user_id))
        item_index = self.item_to_index.get(int(item_id))
        if item_index is None:
            return self.global_mean
        if user_index is None or self.user_counts[user_index] == 0:
            return float(self._item_mean[item_index])
        return float(self._prediction_matrix[user_index, item_index])

    def predict_many(self, user_ids: Sequence[int], item_ids: Sequence[int]) -> np.ndarray:
        return np.array(
            [self.predict(user, item) for user, item in zip(user_ids, item_ids, strict=True)],
            dtype=float,
        )

    def similar(self, item_id: int, k: int = 10) -> list[int]:
        index = self.item_to_index.get(int(item_id))
        if index is None:
            return []
        row = self._similarity[index].copy()
        row[index] = -np.inf
        order = sorted(
            (i for i in range(len(self.catalog_ids)) if np.isfinite(row[i]) and row[i] > 0),
            key=lambda i: (-float(row[i]), int(self.catalog_ids[i])),
        )
        return [int(self.catalog_ids[i]) for i in order[:k]]


class UserKNNRecommender(BaseRecommender):
    """User-kNN with binary top-N scores and adjusted rating estimates."""

    name = "user_knn"
    supports_rating = True

    def __init__(self, neighbors: int = 30, shrinkage: float = 50.0) -> None:
        self.neighbors = neighbors
        self.shrinkage = shrinkage

    def fit(self, train: pd.DataFrame, dataset: Dataset) -> UserKNNRecommender:
        self._initialize(train, dataset)
        user_index = train["user_id"].map(self.user_to_index).to_numpy(dtype=int)
        item_index = train["item_id"].map(self.item_to_index).to_numpy(dtype=int)
        ratings = train["rating"].to_numpy(dtype=float)
        user_sums = (
            train.groupby("user_id")["rating"]
            .sum()
            .reindex(self.user_ids, fill_value=0.0)
            .to_numpy()
        )
        self._user_mean = np.where(
            self.user_counts > 0,
            (user_sums + 10.0 * self.global_mean) / (self.user_counts + 10.0),
            self.global_mean,
        )
        centered = sparse.csr_matrix(
            (ratings - self._user_mean[user_index], (user_index, item_index)),
            shape=(len(self.user_ids), len(self.catalog_ids)),
        )
        binary = sparse.csr_matrix(
            (np.ones(len(train), dtype=float), (user_index, item_index)),
            shape=centered.shape,
        )
        dot = (centered @ centered.T).toarray()
        common = (binary @ binary.T).toarray()
        norms = np.sqrt(np.maximum(np.diag(dot), 0.0))
        denominator = np.outer(norms, norms)
        rating_similarity = np.zeros_like(dot)
        np.divide(dot, denominator, out=rating_similarity, where=denominator > 1e-12)
        rating_similarity *= common / (common + max(float(self.shrinkage), 1e-8))
        self._rating_similarity = _top_k_positive(rating_similarity, self.neighbors)
        rating_sparse = sparse.csr_matrix(self._rating_similarity)
        numerator = (rating_sparse @ centered).toarray().astype(float)
        neighbor_count = (abs(rating_sparse) @ binary).toarray().astype(float)
        adjustment, valid = _safe_divide(numerator, neighbor_count)
        prediction = self._user_mean[:, None] + adjustment
        prediction[~valid] = np.broadcast_to(self._user_mean[:, None], prediction.shape)[~valid]
        self._prediction_matrix = np.clip(prediction, 1.0, 5.0)

        self._similarity = _user_binary_similarity(binary, self.shrinkage, self.neighbors)
        self._ranking_score_matrix = (
            (sparse.csr_matrix(self._similarity) @ binary).toarray().astype(float)
        )
        return self

    def score_all(self, user_id: int) -> np.ndarray:
        index = self.user_to_index.get(int(user_id))
        if index is None or self.user_counts[index] == 0:
            return self.fallback_scores()
        return np.asarray(self._ranking_score_matrix[index].copy(), dtype=float)

    def predict(self, user_id: int, item_id: int) -> float:
        user_index = self.user_to_index.get(int(user_id))
        item_index = self.item_to_index.get(int(item_id))
        if item_index is None:
            return self.global_mean
        if user_index is None or self.user_counts[user_index] == 0:
            return self.global_mean
        return float(self._prediction_matrix[user_index, item_index])

    def predict_many(self, user_ids: Sequence[int], item_ids: Sequence[int]) -> np.ndarray:
        return np.array(
            [self.predict(user, item) for user, item in zip(user_ids, item_ids, strict=True)],
            dtype=float,
        )
