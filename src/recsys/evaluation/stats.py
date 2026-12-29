"""Bootstrap uncertainty and paired statistical comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


def bootstrap_ci(
    values: np.ndarray | list[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap CI for a per-user mean, resampling users."""
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return float("nan"), float("nan")
    if array.size == 1 or n_boot <= 1:
        return float(array.mean()), float(array.mean())
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(n_boot, array.size))
    samples = array[indices].mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_rating_ci(
    errors: pd.DataFrame,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Cluster-bootstrap RMSE/MAE by user using per-user error sums."""
    if errors.empty:
        return {"rmse": (float("nan"), float("nan")), "mae": (float("nan"), float("nan"))}
    arrays = {
        "rmse": errors[["user_id", "n", "se_sum"]].drop_duplicates("user_id"),
        "mae": errors[["user_id", "n", "ae_sum"]].drop_duplicates("user_id"),
    }
    rng = np.random.default_rng(seed)
    n_users = arrays["rmse"]["user_id"].nunique()
    indices = (
        rng.integers(0, n_users, size=(n_boot, n_users))
        if n_users > 1
        else np.zeros((n_boot, 1), dtype=int)
    )
    result: dict[str, tuple[float, float]] = {}
    for metric, frame in arrays.items():
        ordered = frame.sort_values("user_id").reset_index(drop=True)
        n_values = ordered["n"].to_numpy(dtype=float)[indices]
        if metric == "rmse":
            numerator = ordered["se_sum"].to_numpy(dtype=float)[indices]
            samples = np.sqrt(numerator.sum(axis=1) / np.maximum(n_values.sum(axis=1), 1e-12))
        else:
            numerator = ordered["ae_sum"].to_numpy(dtype=float)[indices]
            samples = numerator.sum(axis=1) / np.maximum(n_values.sum(axis=1), 1e-12)
        low, high = np.percentile(samples, [2.5, 97.5])
        result[metric] = (float(low), float(high))
    return result


def paired_wilcoxon(
    per_user: pd.DataFrame,
    model_a: str,
    model_b: str,
    *,
    metric: str = "ndcg",
    k: int = 10,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Paired user-level Wilcoxon test and rank-biserial effect size."""
    column = f"{metric}@{k}"
    wide = per_user[per_user["k"] == k].pivot(index="user_id", columns="model", values=column)
    if model_a not in wide or model_b not in wide:
        raise ValueError(f"Missing model columns for {model_a} or {model_b}")
    paired = wide[[model_a, model_b]].dropna()
    difference = paired[model_a].to_numpy(dtype=float) - paired[model_b].to_numpy(dtype=float)
    nonzero = difference[np.abs(difference) > 1e-12]
    mean_difference = float(difference.mean())
    ci_low, ci_high = bootstrap_ci(difference, n_boot=n_boot, seed=seed)
    if len(nonzero) == 0:
        return {
            "n_pairs": int(len(paired)),
            "mean_difference": mean_difference,
            "mean_difference_ci95_low": ci_low,
            "mean_difference_ci95_high": ci_high,
            "median_difference": 0.0,
            "p_value": 1.0,
            "rank_biserial": 0.0,
        }
    test = wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
    ranks = rankdata(np.abs(nonzero))
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    effect = (positive - negative) / max(positive + negative, 1e-12)
    return {
        "n_pairs": int(len(paired)),
        "mean_difference": mean_difference,
        "mean_difference_ci95_low": ci_low,
        "mean_difference_ci95_high": ci_high,
        "median_difference": float(np.median(difference)),
        "p_value": float(test.pvalue),
        "rank_biserial": float(effect),
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm family-wise correction for a set of paired comparisons."""
    if not p_values:
        return []
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    m = len(p_values)
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * float(p_values[index]))
        running = max(running, value)
        adjusted[index] = running
    return [float(value) for value in adjusted]
