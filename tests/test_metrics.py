from __future__ import annotations

import numpy as np

from recsys.evaluation.metrics import ranking_metrics_at_k, rating_metrics, top_k_from_scores


def test_rating_metrics_known_values() -> None:
    values = rating_metrics(np.array([1.0, 5.0]), np.array([1.0, 3.0]))
    assert values["rmse"] == np.sqrt(2.0)
    assert values["mae"] == 1.0


def test_ranking_metrics_and_explicit_masking() -> None:
    relevant = {2, 4}
    values = ranking_metrics_at_k([1, 2, 3, 4], relevant, k=4)
    assert values["precision"] == 0.5
    assert values["recall"] == 1.0
    assert values["hit_rate"] == 1.0
    catalog = np.array([1, 2, 3, 4])
    top = top_k_from_scores(np.array([0.9, 0.8, 0.7, 0.6]), catalog, {1, 2}, k=2)
    assert top == [3, 4]
    assert 1 not in top and 2 not in top


def test_ties_have_deterministic_item_id_order() -> None:
    catalog = np.array([30, 10, 20])
    assert top_k_from_scores(np.ones(3), catalog, set(), k=3) == [10, 20, 30]
