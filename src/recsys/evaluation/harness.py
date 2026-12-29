"""One common evaluation harness for every recommender implementation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from recsys.data.schema import Dataset
from recsys.data.split import Split
from recsys.evaluation.metrics import ranking_metrics_at_k, rating_metrics, top_k_from_scores
from recsys.models.base import BaseRecommender

METRIC_NAMES = ["precision", "recall", "ndcg", "map", "mrr", "hit_rate"]


@dataclass
class EvaluationResult:
    """Serializable outputs from a single held-out evaluation."""

    summary: pd.DataFrame
    by_k: pd.DataFrame
    per_user: pd.DataFrame
    recommendations: pd.DataFrame
    rating_predictions: pd.DataFrame
    rating_errors: pd.DataFrame


def _user_metadata(dataset: Dataset, frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    metadata = dataset.users[["user_id", "age", "gender"]].copy()
    result = frame.merge(metadata, on="user_id", how="left", validate="many_to_one")
    bins = [-np.inf, 24, 34, 44, 54, np.inf]
    labels = ["<25", "25-34", "35-44", "45-54", "55+"]
    result["age_band"] = pd.cut(result["age"], bins=bins, labels=labels).astype(str)
    return result


def evaluate_models(
    models: dict[str, BaseRecommender],
    split: Split,
    dataset: Dataset,
    *,
    ks: tuple[int, ...] = (5, 10, 20),
    relevance_threshold: float = 4.0,
) -> EvaluationResult:
    """Evaluate all models on all eligible users, never a first-N subset."""
    if not ks or tuple(sorted(ks)) != tuple(ks):
        raise ValueError("ks must be a non-empty ascending sequence")
    max_k = max(ks)
    test = split.test.copy()
    relevant = {
        int(user): set(group["item_id"].astype(int))
        for user, group in test[test["rating"] >= relevance_threshold].groupby("user_id")
    }
    catalog_ids = np.array(sorted(dataset.movies["movie_id"].unique()), dtype=np.int64)
    item_index = {int(item): i for i, item in enumerate(catalog_ids)}
    seen_by_user = {
        int(user): set(group["item_id"].astype(int))
        for user, group in split.train.groupby("user_id")
    }
    eligible_users = []
    for user_id in sorted(relevant):
        seen = seen_by_user.get(user_id, set())
        if len(set(catalog_ids.tolist()) - seen) >= max_k:
            eligible_users.append(user_id)
    per_user_rows: list[dict[str, object]] = []
    recommendation_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    error_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    by_k_rows: list[dict[str, object]] = []

    for model_name, model in models.items():
        model_prediction_rows: list[dict[str, object]] = []
        if model.supports_rating:
            predicted = model.predict_many(
                test["user_id"].astype(int).tolist(), test["item_id"].astype(int).tolist()
            )
            predicted = np.asarray(predicted, dtype=float)
            valid = np.isfinite(predicted)
            if valid.any():
                actual = test.loc[valid, "rating"].to_numpy(dtype=float)
                predicted_valid = predicted[valid]
                overall = rating_metrics(actual, predicted_valid)
                for user_id, item_id, actual_value, predicted_value in zip(
                    test.loc[valid, "user_id"].astype(int),
                    test.loc[valid, "item_id"].astype(int),
                    actual,
                    predicted_valid,
                    strict=True,
                ):
                    model_prediction_rows.append(
                        {
                            "model": model_name,
                            "user_id": int(user_id),
                            "item_id": int(item_id),
                            "actual": float(actual_value),
                            "predicted": float(predicted_value),
                            "squared_error": float((actual_value - predicted_value) ** 2),
                            "absolute_error": float(abs(actual_value - predicted_value)),
                        }
                    )
                prediction_rows.extend(model_prediction_rows)
                error_frame = pd.DataFrame(model_prediction_rows)
                grouped_errors = error_frame.groupby(["model", "user_id"], as_index=False).agg(
                    n=("squared_error", "size"),
                    se_sum=("squared_error", "sum"),
                    ae_sum=("absolute_error", "sum"),
                )
                error_rows.extend(grouped_errors.to_dict("records"))
                rmse = overall["rmse"]
                mae = overall["mae"]
                rating_note = "available"
                n_ratings = int(valid.sum())
            else:
                rmse = mae = float("nan")
                rating_note = "no_finite_predictions"
                n_ratings = 0
        else:
            rmse = mae = float("nan")
            rating_note = "not_applicable_ranking_only"
            n_ratings = 0

        model_user_metrics: list[dict[str, object]] = []
        for user_id in eligible_users:
            seen = seen_by_user.get(user_id, set())
            scores = model.score_all(user_id)
            top = top_k_from_scores(scores, catalog_ids, seen, max_k)
            user_relevant = relevant[user_id]
            for k in ks:
                values = ranking_metrics_at_k(top, user_relevant, k)
                row: dict[str, object] = {
                    "model": model_name,
                    "user_id": int(user_id),
                    "k": int(k),
                    **{f"{name}@{k}": float(values[name]) for name in METRIC_NAMES},
                }
                per_user_rows.append(row)
                model_user_metrics.append(row)
            if 10 in ks:
                for rank, item_id in enumerate(top[:10], start=1):
                    score_index = item_index[item_id]
                    recommendation_rows.append(
                        {
                            "model": model_name,
                            "user_id": int(user_id),
                            "item_id": int(item_id),
                            "rank": int(rank),
                            "score": float(scores[score_index]),
                        }
                    )
        if model_user_metrics:
            frame = pd.DataFrame(model_user_metrics)
            for k in ks:
                subset = frame[frame["k"] == k]
                row = {
                    "model": model_name,
                    "k": int(k),
                    "n_users": int(subset["user_id"].nunique()),
                }
                row.update(
                    {f"{name}@{k}": float(subset[f"{name}@{k}"].mean()) for name in METRIC_NAMES}
                )
                by_k_rows.append(row)
        summary: dict[str, object] = {
            "model": model_name,
            "n_users_ranking": int(len(eligible_users)),
            "n_ratings": int(n_ratings),
            "rmse": rmse,
            "mae": mae,
            "rating_metrics_note": rating_note,
        }
        for k in ks:
            matching = [row for row in by_k_rows if row["model"] == model_name and row["k"] == k]
            if matching:
                for name in METRIC_NAMES:
                    summary[f"{name}@{k}"] = matching[0][f"{name}@{k}"]
        summary_rows.append(summary)

    per_user = _user_metadata(dataset, pd.DataFrame(per_user_rows))
    if not per_user.empty:
        activity = split.train.groupby("user_id").size()
        per_user["activity"] = per_user["user_id"].map(activity).fillna(0).astype(int)
        per_user["activity_band"] = pd.cut(
            per_user["activity"], bins=[-1, 49, 99, np.inf], labels=["<50", "50-99", "100+"]
        ).astype(str)
    return EvaluationResult(
        summary=pd.DataFrame(summary_rows),
        by_k=pd.DataFrame(by_k_rows),
        per_user=per_user,
        recommendations=pd.DataFrame(recommendation_rows),
        rating_predictions=pd.DataFrame(prediction_rows),
        rating_errors=pd.DataFrame(error_rows),
    )
