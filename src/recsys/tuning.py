"""Validation-only hyperparameter search; test data is never passed here."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from recsys.config import Settings
from recsys.data.schema import Dataset
from recsys.data.split import Split
from recsys.evaluation.metrics import ranking_metrics_at_k, rating_metrics, top_k_from_scores
from recsys.models.base import BaseRecommender
from recsys.models.baselines import (
    BiasOnlyRecommender,
    GlobalMeanRecommender,
    ItemMeanRecommender,
    PopularityRecommender,
    RandomRecommender,
    UserMeanRecommender,
)
from recsys.models.content import ContentRecommender
from recsys.models.hybrid import HybridRecommender
from recsys.models.knn import ItemKNNRecommender, UserKNNRecommender
from recsys.models.linear import EASERecommender
from recsys.models.mf import BiasMFRecommender


@dataclass(frozen=True)
class RankingContext:
    """Precomputed validation users and relevance sets."""

    users: list[int]
    relevant: dict[int, set[int]]
    seen: dict[int, set[int]]
    catalog_ids: np.ndarray


def make_ranking_context(
    split: Split,
    dataset: Dataset,
    *,
    relevance_threshold: float = 4.0,
    k: int = 10,
) -> RankingContext:
    """Build all eligible validation users, with no sampling."""
    relevant = {
        int(user): set(group["item_id"].astype(int))
        for user, group in split.validation[
            split.validation["rating"] >= relevance_threshold
        ].groupby("user_id")
    }
    catalog_ids = np.array(sorted(dataset.movies["movie_id"].unique()), dtype=np.int64)
    seen = {
        int(user): set(group["item_id"].astype(int))
        for user, group in split.train.groupby("user_id")
    }
    users = [
        user
        for user in sorted(relevant)
        if len(set(catalog_ids.tolist()) - seen.get(user, set())) >= k
    ]
    return RankingContext(users=users, relevant=relevant, seen=seen, catalog_ids=catalog_ids)


def validation_ranking_score(model: Any, context: RankingContext, *, k: int = 10) -> float:
    """Mean NDCG@K over every eligible validation user."""
    values = []
    for user_id in context.users:
        top = top_k_from_scores(
            model.score_all(user_id), context.catalog_ids, context.seen.get(user_id, set()), k
        )
        values.append(ranking_metrics_at_k(top, context.relevant[user_id], k)["ndcg"])
    return float(np.mean(values)) if values else float("nan")


def validation_rating_score(model: Any, split: Split) -> tuple[float, float]:
    """Return validation RMSE and MAE for rating-capable models."""
    if not model.supports_rating:
        return float("nan"), float("nan")
    predicted = np.asarray(
        model.predict_many(
            split.validation["user_id"].astype(int).tolist(),
            split.validation["item_id"].astype(int).tolist(),
        ),
        dtype=float,
    )
    valid = np.isfinite(predicted)
    if not valid.any():
        return float("nan"), float("nan")
    values = rating_metrics(
        split.validation.loc[valid, "rating"].to_numpy(dtype=float), predicted[valid]
    )
    return values["rmse"], values["mae"]


def _trial(
    trials: list[dict[str, Any]],
    model: str,
    params: dict[str, Any],
    selection_metric: str,
    selection_value: float,
    *,
    ndcg: float = float("nan"),
    rmse: float = float("nan"),
    mae: float = float("nan"),
) -> None:
    trials.append(
        {
            "model": model,
            "params_json": json.dumps(params, sort_keys=True),
            "selection_metric": selection_metric,
            "selection_value": float(selection_value),
            "ndcg@10": float(ndcg),
            "rmse": float(rmse),
            "mae": float(mae),
        }
    )


def _best(trials: list[dict[str, Any]], model: str, *, maximize: bool = True) -> dict[str, Any]:
    subset = [
        row for row in trials if row["model"] == model and np.isfinite(row["selection_value"])
    ]
    if not subset:
        raise RuntimeError(f"No finite validation trials for {model}")
    chooser = max if maximize else min
    return chooser(subset, key=lambda row: row["selection_value"])


def tune_models(
    settings: Settings, split: Split, dataset: Dataset
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame, dict[str, Any]]:
    """Tune on train/validation only and return parameters plus an audit trail."""
    seed = settings.seed
    model_config = settings.raw.get("model", {})
    threshold = float(settings.raw.get("split", {}).get("relevance_threshold", 4.0))
    context = make_ranking_context(split, dataset, relevance_threshold=threshold)
    trials: list[dict[str, Any]] = []
    model: BaseRecommender

    # Popularity and bias baselines are selected for rating error; their ranking
    # scores remain explicit and are reported in the final common harness.
    for prior in model_config.get("popularity", {}).get("prior_strength", [25]):
        model = PopularityRecommender(prior_strength=float(prior)).fit(split.train, dataset)
        rmse, mae = validation_rating_score(model, split)
        _trial(
            trials, "popularity", {"prior_strength": float(prior)}, "rmse", rmse, rmse=rmse, mae=mae
        )
    for regularization in model_config.get("bias_only", {}).get("regularization", [0.05]):
        model = BiasOnlyRecommender(regularization=float(regularization)).fit(split.train, dataset)
        rmse, mae = validation_rating_score(model, split)
        _trial(
            trials,
            "bias_only",
            {"regularization": float(regularization)},
            "rmse",
            rmse,
            rmse=rmse,
            mae=mae,
        )

    # Matrix factorization is selected for rating error; validation NDCG@10 is
    # retained alongside every trial so the rating/ranking trade-off is visible.
    mf_config = model_config.get("mf", {})
    for factors in mf_config.get("factors", [32]):
        for regularization in mf_config.get("regularization", [0.05]):
            params: dict[str, Any] = {
                "n_factors": int(factors),
                "regularization": float(regularization),
                "learning_rate": float(mf_config.get("learning_rate", 0.01)),
                "epochs": int(mf_config.get("epochs", 80)),
                "seed": int(seed),
            }
            model = BiasMFRecommender(**params).fit(split.train, dataset)
            rmse, mae = validation_rating_score(model, split)
            ndcg = validation_ranking_score(model, context)
            _trial(trials, "bias_mf", params, "rmse", rmse, ndcg=ndcg, rmse=rmse, mae=mae)

    knn_config = model_config.get("knn", {})
    for model_name, factory in (
        ("item_knn", ItemKNNRecommender),
        ("user_knn", UserKNNRecommender),
    ):
        for neighbors in knn_config.get("neighbors", [30]):
            for shrinkage in knn_config.get("shrinkage", [50]):
                knn_params: dict[str, Any] = {
                    "neighbors": int(neighbors),
                    "shrinkage": float(shrinkage),
                }
                model = factory(**knn_params).fit(split.train, dataset)
                ndcg = validation_ranking_score(model, context)
                rmse, mae = validation_rating_score(model, split)
                _trial(
                    trials, model_name, knn_params, "ndcg@10", ndcg, ndcg=ndcg, rmse=rmse, mae=mae
                )

    for regularization in model_config.get("ease", {}).get("lambdas", [100]):
        params = {"regularization": float(regularization), "relevance_threshold": threshold}
        model = EASERecommender(**params).fit(split.train, dataset)
        ndcg = validation_ranking_score(model, context)
        _trial(trials, "ease", params, "ndcg@10", ndcg, ndcg=ndcg)

    content = ContentRecommender().fit(split.train, dataset)
    content_ndcg = validation_ranking_score(content, context)
    _trial(trials, "content", {}, "ndcg@10", content_ndcg, ndcg=content_ndcg)

    best: dict[str, dict[str, Any]] = {}
    for name in ("popularity", "bias_only", "bias_mf"):
        row = _best(trials, name, maximize=False)
        best[name] = json.loads(row["params_json"])
    for name in ("item_knn", "user_knn", "ease"):
        row = _best(trials, name, maximize=True)
        best[name] = json.loads(row["params_json"])
    best["content"] = {}

    # Reuse the selected components while tuning only the fusion weights.
    popularity = PopularityRecommender(**best["popularity"]).fit(split.train, dataset)
    mf = BiasMFRecommender(**best["bias_mf"]).fit(split.train, dataset)
    ease = EASERecommender(**best["ease"]).fit(split.train, dataset)
    content = ContentRecommender().fit(split.train, dataset)
    hybrid_config = model_config.get("hybrid", {})
    for content_weight in hybrid_config.get("content_weights", [0.2]):
        for ease_weight in hybrid_config.get("ease_weights", [0.4]):
            if float(content_weight) + float(ease_weight) >= 1.0:
                continue
            params = {"content_weight": float(content_weight), "ease_weight": float(ease_weight)}
            hybrid = HybridRecommender(mf, ease, content, popularity, **params).fit(
                split.train, dataset
            )
            ndcg = validation_ranking_score(hybrid, context)
            _trial(trials, "hybrid", params, "ndcg@10", ndcg, ndcg=ndcg)
    best["hybrid"] = json.loads(_best(trials, "hybrid", maximize=True)["params_json"])

    # Validation-only production choice; test is touched later exactly once.
    final_validation_models = {
        "popularity": popularity,
        "content": content,
        "bias_mf": mf,
        "ease": ease,
        "hybrid": HybridRecommender(mf, ease, content, popularity, **best["hybrid"]).fit(
            split.train, dataset
        ),
    }
    for name in ("item_knn", "user_knn"):
        factory = ItemKNNRecommender if name == "item_knn" else UserKNNRecommender
        final_validation_models[name] = factory(**best[name]).fit(split.train, dataset)
    validation_scores = {
        name: validation_ranking_score(model, context)
        for name, model in final_validation_models.items()
    }
    production_model = max(validation_scores, key=lambda name: validation_scores[name])
    metadata = {
        "selection_protocol": "temporal train/validation; test untouched",
        "validation_users": len(context.users),
        "validation_ndcg@10": validation_scores,
        "production_model_by_validation": production_model,
    }
    return best, pd.DataFrame(trials), metadata


def build_models(
    settings: Settings,
    train: pd.DataFrame,
    dataset: Dataset,
    params: dict[str, dict[str, Any]],
    *,
    names: set[str] | None = None,
) -> dict[str, Any]:
    """Instantiate the selected configuration on a new training partition."""
    seed = settings.seed
    available: dict[str, Any] = {
        "random": RandomRecommender(seed=seed),
        "global_mean": GlobalMeanRecommender(),
        "user_mean": UserMeanRecommender(),
        "item_mean": ItemMeanRecommender(),
        "popularity": PopularityRecommender(**params.get("popularity", {})),
        "bias_only": BiasOnlyRecommender(**params.get("bias_only", {})),
        "content": ContentRecommender(),
        "item_knn": ItemKNNRecommender(**params.get("item_knn", {})),
        "user_knn": UserKNNRecommender(**params.get("user_knn", {})),
        "bias_mf": BiasMFRecommender(**params.get("bias_mf", {})),
        "ease": EASERecommender(**params.get("ease", {})),
    }
    # Components must be fitted before the hybrid can be constructed.
    fitted: dict[str, Any] = {}
    for name, model in available.items():
        if names is not None and name not in names:
            continue
        fitted[name] = model.fit(train, dataset)
    if names is None or "hybrid" in names:
        required = {"bias_mf", "ease", "content", "popularity"}
        if required.issubset(fitted):
            fitted["hybrid"] = HybridRecommender(
                fitted["bias_mf"],
                fitted["ease"],
                fitted["content"],
                fitted["popularity"],
                **params.get("hybrid", {}),
            ).fit(train, dataset)
    return fitted
