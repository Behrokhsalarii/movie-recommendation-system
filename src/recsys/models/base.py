"""Shared recommender contract and safe top-k ranking utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from recsys.data.schema import Dataset


class BaseRecommender(ABC):
    """Base class implementing the common ``recommend`` contract.

    Subclasses implement ``score_all`` and may override ``predict`` when a
    calibrated rating prediction is meaningful. Ranking-only models explicitly
    return ``None`` from ``predict`` instead of inventing an RMSE target.
    """

    name: str = "base"
    supports_rating: bool = False
    catalog_ids: np.ndarray
    user_ids: np.ndarray
    global_mean: float
    user_counts: np.ndarray
    item_counts: np.ndarray
    item_rating_sums: np.ndarray
    _popularity_scores: np.ndarray

    def _initialize(self, train: pd.DataFrame, dataset: Dataset) -> None:
        self.train = train.reset_index(drop=True).copy()
        self.dataset = dataset
        self.catalog_ids = np.array(sorted(dataset.movies["movie_id"].unique()), dtype=np.int64)
        self.user_ids = np.array(sorted(dataset.users["user_id"].unique()), dtype=np.int64)
        self.item_to_index = {int(item): i for i, item in enumerate(self.catalog_ids)}
        self.user_to_index = {int(user): i for i, user in enumerate(self.user_ids)}
        self.global_mean = float(self.train["rating"].mean())
        self.seen: dict[int, set[int]] = {
            int(user): set(group["item_id"].astype(int))
            for user, group in self.train.groupby("user_id")
        }
        self.user_counts = (
            self.train.groupby("user_id").size().reindex(self.user_ids, fill_value=0).to_numpy()
        )
        self.item_counts = (
            self.train.groupby("item_id")
            .size()
            .reindex(self.catalog_ids, fill_value=0)
            .to_numpy(dtype=float)
        )
        self.item_rating_sums = (
            self.train.groupby("item_id")["rating"]
            .sum()
            .reindex(self.catalog_ids, fill_value=0.0)
            .to_numpy(dtype=float)
        )
        # Ranking popularity is a count; rating prediction uses a separate
        # smoothed mean so the two tasks are not accidentally conflated.
        self._popularity_scores = self.item_counts.astype(float).copy()

    @abstractmethod
    def fit(self, train: pd.DataFrame, dataset: Dataset) -> BaseRecommender:
        """Fit on observed training pairs only."""

    @abstractmethod
    def score_all(self, user_id: int) -> np.ndarray:
        """Return one finite ranking score per catalog item, in catalog order."""

    def predict(self, user_id: int, item_id: int) -> float | None:
        """Return a clipped rating prediction, or ``None`` for ranking-only models."""
        return None

    def predict_many(self, user_ids: Sequence[int], item_ids: Sequence[int]) -> np.ndarray:
        """Vector-friendly default; subclasses can override for speed."""
        if len(user_ids) != len(item_ids):
            raise ValueError("user_ids and item_ids must have equal length")
        values = [
            self.predict(int(user), int(item))
            for user, item in zip(user_ids, item_ids, strict=True)
        ]
        if any(value is None for value in values):
            return np.full(len(values), np.nan, dtype=float)
        return np.array(values, dtype=float)

    def _smoothed_popularity(self, prior_strength: float) -> np.ndarray:
        prior = max(float(prior_strength), 1e-8)
        return np.asarray(
            (self.item_rating_sums + prior * self.global_mean) / (self.item_counts + prior),
            dtype=float,
        )

    def fallback_scores(self) -> np.ndarray:
        """Safe cold-start ranking scores based on smoothed training popularity."""
        return self._popularity_scores.copy()

    def activity(self, user_id: int) -> int:
        """Number of observed training interactions for a user."""
        return len(self.seen.get(int(user_id), set()))

    def history(self, user_id: int) -> pd.DataFrame:
        """Return a user's training history in chronological order."""
        if int(user_id) not in self.seen:
            return self.train.iloc[0:0].copy()
        return self.train[self.train["user_id"] == int(user_id)].sort_values("timestamp")

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_seen: bool = True,
        candidate_items: Sequence[int] | None = None,
        exclude_item_id: int | None = None,
    ) -> list[int]:
        """Return item IDs sorted by score, with deterministic tie breaking.

        Seen items and the query item are removed explicitly; no slicing trick
        is used, so self-recommendation cannot occur even when scores tie.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        scores = np.asarray(self.score_all(int(user_id)), dtype=float).copy()
        if scores.shape != (len(self.catalog_ids),):
            raise ValueError(f"{self.name}.score_all returned an invalid shape")
        scores[~np.isfinite(scores)] = -np.inf
        allowed = np.ones(len(self.catalog_ids), dtype=bool)
        if candidate_items is not None:
            allowed[:] = False
            for item in candidate_items:
                index = self.item_to_index.get(int(item))
                if index is not None:
                    allowed[index] = True
        if exclude_seen:
            for item in self.seen.get(int(user_id), set()):
                index = self.item_to_index.get(int(item))
                if index is not None:
                    allowed[index] = False
        if exclude_item_id is not None:
            index = self.item_to_index.get(int(exclude_item_id))
            if index is not None:
                allowed[index] = False
        indices = np.flatnonzero(allowed & np.isfinite(scores))
        # Python's stable sort plus item ID gives reproducible ordering for ties.
        ordered = sorted(
            indices.tolist(), key=lambda i: (-float(scores[i]), int(self.catalog_ids[i]))
        )
        return [int(self.catalog_ids[i]) for i in ordered[:k]]

    def score(self, user_id: int, item_ids: Iterable[int]) -> np.ndarray:
        """Score a sequence of item IDs; unknown IDs receive the global mean."""
        scores = self.score_all(int(user_id))
        # Materialize once for generators and preserve the caller's order.
        items = list(item_ids)
        result = np.full(len(items), self.global_mean, dtype=float)
        for i, item in enumerate(items):
            index = self.item_to_index.get(int(item))
            if index is not None:
                result[i] = scores[index]
        return result


def rank_normalize(scores: np.ndarray) -> np.ndarray:
    """Convert scores to average ranks in [0, 1], robust to ties and scale."""
    values = np.asarray(scores, dtype=float)
    if values.size == 0:
        return values.copy()
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values)
    filled = np.where(finite, values, np.nanmin(values[finite]) - 1.0)
    ranks = rankdata(filled, method="average") / max(1, len(filled) - 1)
    return np.asarray(np.clip(ranks, 0.0, 1.0), dtype=float)
