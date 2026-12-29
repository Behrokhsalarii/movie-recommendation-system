"""Catalog, popularity, diversity and descriptive group diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from recsys.data.loader import GENRES
from recsys.data.schema import Dataset


def add_beyond_accuracy_metrics(
    summary: pd.DataFrame,
    recommendations: pd.DataFrame,
    split_train: pd.DataFrame,
    dataset: Dataset,
) -> pd.DataFrame:
    """Add coverage, novelty, ARP, popular-share and intra-list diversity."""
    if recommendations.empty:
        return summary
    catalog_ids = np.array(sorted(dataset.movies["movie_id"].unique()), dtype=np.int64)
    item_to_index = {int(item): i for i, item in enumerate(catalog_ids)}
    counts = (
        split_train.groupby("item_id")
        .size()
        .reindex(catalog_ids, fill_value=0)
        .to_numpy(dtype=float)
    )
    total = max(float(len(split_train)), 1.0)
    probabilities = (counts + 1.0) / (total + 1.0)
    popularity_threshold = np.quantile(counts, 0.90)
    genre = dataset.movies.sort_values("movie_id")[GENRES].to_numpy(dtype=float)
    genre_norm = np.linalg.norm(genre, axis=1, keepdims=True)
    genre = np.divide(genre, genre_norm, out=np.zeros_like(genre), where=genre_norm > 0)
    rows: list[dict[str, object]] = []
    for model_name, model_frame in recommendations.groupby("model"):
        lists = [
            group.sort_values("rank")["item_id"].astype(int).tolist()
            for _, group in model_frame.groupby("user_id")
        ]
        flat = [item for items in lists for item in items]
        indices = np.array([item_to_index[item] for item in flat], dtype=int)
        ild_values = []
        for items in lists:
            if len(items) < 2:
                continue
            vectors = genre[[item_to_index[item] for item in items]]
            similarity = vectors @ vectors.T
            ild_values.append(
                1.0
                - float((similarity.sum() - np.trace(similarity)) / (len(items) * (len(items) - 1)))
            )
        rows.append(
            {
                "model": model_name,
                "catalog_coverage@10": float(len(set(flat)) / len(catalog_ids)),
                "novelty@10": float(np.mean(-np.log2(probabilities[indices]))),
                "arp@10": float(np.mean(counts[indices])),
                "popular_10pct_share@10": float(np.mean(counts[indices] >= popularity_threshold)),
                "ild@10": float(np.mean(ild_values)) if ild_values else 0.0,
            }
        )
    extra = pd.DataFrame(rows)
    return summary.merge(extra, on="model", how="left", validate="one_to_one")


def fairness_tables(
    per_user: pd.DataFrame, *, min_group_size: int = 30
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute descriptive group metrics and max-min gaps for NDCG@10."""
    if per_user.empty:
        return pd.DataFrame(), pd.DataFrame()
    frame = per_user[per_user["k"] == 10].copy()
    rows: list[dict[str, object]] = []
    for group_type, column in (
        ("gender", "gender"),
        ("age_band", "age_band"),
        ("activity_band", "activity_band"),
    ):
        for (model, group), subset in frame.groupby(["model", column]):
            if len(subset) < min_group_size:
                continue
            rows.append(
                {
                    "model": model,
                    "group_type": group_type,
                    "group": str(group),
                    "n_users": int(len(subset)),
                    "ndcg@10": float(subset["ndcg@10"].mean()),
                    "precision@10": float(subset["precision@10"].mean()),
                    "recall@10": float(subset["recall@10"].mean()),
                }
            )
    detail = pd.DataFrame(rows)
    if detail.empty:
        return detail, pd.DataFrame()
    summary_rows = []
    for (model, group_type), subset in detail.groupby(["model", "group_type"]):
        values = subset["ndcg@10"].to_numpy(dtype=float)
        summary_rows.append(
            {
                "model": model,
                "group_type": group_type,
                "n_groups": int(len(subset)),
                "min_group_ndcg@10": float(values.min()),
                "max_group_ndcg@10": float(values.max()),
                "max_min_gap": float(values.max() - values.min()),
                "groups": ";".join(subset["group"].astype(str).tolist()),
            }
        )
    return detail, pd.DataFrame(summary_rows)
