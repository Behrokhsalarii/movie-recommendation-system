from __future__ import annotations

import numpy as np
import pandas as pd

from recsys.evaluation.stats import bootstrap_ci, bootstrap_rating_ci, holm_adjust, paired_wilcoxon


def test_bootstrap_edge_cases_and_rating_intervals() -> None:
    assert np.isnan(bootstrap_ci([], n_boot=10)[0])
    assert bootstrap_ci([0.2], n_boot=10) == (0.2, 0.2)
    errors = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2],
            "n": [2, 2, 1, 1],
            "se_sum": [1.0, 1.0, 2.0, 2.0],
            "ae_sum": [1.0, 1.0, 1.0, 1.0],
        }
    )
    intervals = bootstrap_rating_ci(errors, n_boot=20, seed=3)
    assert intervals["rmse"][0] <= intervals["rmse"][1]
    assert intervals["mae"][0] <= intervals["mae"][1]
    assert holm_adjust([]) == []


def test_paired_wilcoxon_zero_difference() -> None:
    frame = pd.DataFrame(
        {
            "model": ["a", "a", "b", "b"],
            "user_id": [1, 2, 1, 2],
            "k": [10] * 4,
            "ndcg@10": [0.2, 0.3, 0.2, 0.3],
        }
    )
    result = paired_wilcoxon(frame, "a", "b", n_boot=10)
    assert result["p_value"] == 1.0 and result["rank_biserial"] == 0.0
