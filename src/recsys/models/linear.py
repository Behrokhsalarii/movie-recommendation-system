"""EASE^R: a closed-form linear top-N recommender."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from recsys.data.schema import Dataset
from recsys.models.base import BaseRecommender


class EASERecommender(BaseRecommender):
    """EASE^R fitted to positive implicit interactions (rating >= 4).

    The closed-form solution is ``B = I - P diag(1 / diag(P))`` with
    ``P = (X'X + lambda I)^-1``; the diagonal is then fixed to zero. Rating
    prediction is not applicable, so this model deliberately returns ``None``
    from ``predict`` rather than assigning a fictitious RMSE.
    """

    name = "ease"
    supports_rating = False

    def __init__(self, regularization: float = 100.0, relevance_threshold: float = 4.0) -> None:
        self.regularization = regularization
        self.relevance_threshold = relevance_threshold

    def fit(self, train: pd.DataFrame, dataset: Dataset) -> EASERecommender:
        self._initialize(train, dataset)
        positive = train[train["rating"] >= self.relevance_threshold]
        user_index = positive["user_id"].map(self.user_to_index).to_numpy(dtype=int)
        item_index = positive["item_id"].map(self.item_to_index).to_numpy(dtype=int)
        matrix = sparse.csr_matrix(
            (np.ones(len(positive), dtype=float), (user_index, item_index)),
            shape=(len(self.user_ids), len(self.catalog_ids)),
        )
        self._input_matrix = matrix
        gram = (matrix.T @ matrix).toarray() + float(self.regularization) * np.eye(
            len(self.catalog_ids)
        )
        inverse = np.linalg.inv(gram)
        diagonal = np.diag(inverse).copy()
        diagonal[np.abs(diagonal) < 1e-12] = 1e-12
        # Off-diagonal form of I - P diag(1 / diag(P)).
        weights = -inverse / diagonal[None, :]
        np.fill_diagonal(weights, 0.0)
        self._weights = weights.astype(np.float32)
        score_matrix = matrix @ self._weights
        self._score_matrix = np.asarray(score_matrix, dtype=float)
        return self

    def score_all(self, user_id: int) -> np.ndarray:
        index = self.user_to_index.get(int(user_id))
        if index is None or not np.any(self._input_matrix[index].toarray()):
            return self.fallback_scores()
        return np.asarray(self._score_matrix[index].copy(), dtype=float)
