"""Rating and top-k ranking metrics with explicit definitions."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def rating_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Return RMSE and MAE on the original rating scale."""
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    if actual_array.shape != predicted_array.shape or actual_array.size == 0:
        raise ValueError("Rating arrays must have the same non-empty shape")
    if not np.isfinite(predicted_array).all():
        raise ValueError("Rating predictions contain non-finite values")
    error = actual_array - predicted_array
    return {
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mae": float(np.mean(np.abs(error))),
    }


def ranking_metrics_at_k(
    recommended: Sequence[int], relevant: set[int], k: int
) -> dict[str, float]:
    """Compute binary-relevance top-k metrics.

    Precision uses ``k`` as denominator, Recall uses all relevant test items,
    and MAP@K uses ``min(number_of_relevant_items, k)`` as its normalizer.
    MRR@K is non-zero only when the first relevant item appears within K.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    top = list(recommended[:k])
    hits = [index + 1 for index, item in enumerate(top) if item in relevant]
    n_relevant = len(relevant)
    n_hits = len(hits)
    precision = n_hits / k
    recall = n_hits / n_relevant if n_relevant else 0.0
    discounts = np.log2(np.arange(2, len(top) + 2, dtype=float))
    dcg = float(np.sum([1.0 / discounts[index - 1] for index in hits])) if hits else 0.0
    ideal_length = min(n_relevant, k)
    ideal_dcg = (
        float(np.sum(1.0 / np.log2(np.arange(2, ideal_length + 2, dtype=float))))
        if ideal_length
        else 0.0
    )
    ndcg = dcg / ideal_dcg if ideal_dcg else 0.0
    if hits and ideal_length:
        average_precision = (
            sum((position / rank) for position, rank in enumerate(hits, start=1)) / ideal_length
        )
    else:
        average_precision = 0.0
    mrr = 1.0 / hits[0] if hits else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "ndcg": float(ndcg),
        "map": float(average_precision),
        "mrr": float(mrr),
        "hit_rate": float(n_hits > 0),
    }


def top_k_from_scores(
    scores: np.ndarray,
    catalog_ids: np.ndarray,
    seen: set[int],
    k: int,
    exclude_item_id: int | None = None,
) -> list[int]:
    """Rank scores once and explicitly mask seen/query items."""
    values = np.asarray(scores, dtype=float).copy()
    values[~np.isfinite(values)] = -np.inf
    allowed = np.ones(len(catalog_ids), dtype=bool)
    if seen:
        allowed &= ~np.isin(catalog_ids, np.array(list(seen), dtype=int))
    if exclude_item_id is not None:
        allowed &= catalog_ids != int(exclude_item_id)
    indices = np.flatnonzero(allowed & np.isfinite(values))
    ordered = sorted(indices.tolist(), key=lambda i: (-float(values[i]), int(catalog_ids[i])))
    return [int(catalog_ids[i]) for i in ordered[:k]]
