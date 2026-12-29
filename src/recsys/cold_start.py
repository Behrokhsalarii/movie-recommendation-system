"""Nested cold-start simulation with refitting and no test leakage."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from recsys.config import Settings
from recsys.data.schema import Dataset
from recsys.data.split import Split, refit_on_train_validation
from recsys.tuning import RankingContext, build_models, validation_ranking_score


def run_cold_start_experiment(
    settings: Settings,
    dataset: Dataset,
    split: Split,
    params: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate 0/1/3/5/10 onboarding ratings for a fixed target-user sample.

    For each bin, target users' original non-test histories (train + validation)
    are removed and only the requested number of those interactions are restored.
    Models are refit after hyperparameter selection. Test interactions remain
    untouched and are never used for onboarding, fitting, or selection.
    """
    seed = settings.seed
    final_split = refit_on_train_validation(split)
    historical = final_split.train
    threshold = float(settings.raw.get("split", {}).get("relevance_threshold", 4.0))
    relevant_all = {
        int(user): set(group["item_id"].astype(int))
        for user, group in split.test[split.test["rating"] >= threshold].groupby("user_id")
    }
    train_counts = historical.groupby("user_id").size()
    candidates = sorted(user for user in relevant_all if int(train_counts.get(user, 0)) >= 10)
    rng = np.random.default_rng(seed + 991)
    n_targets = min(
        int(settings.raw.get("evaluation", {}).get("cold_start_users", 200)), len(candidates)
    )
    if n_targets == 0:
        return pd.DataFrame(), pd.DataFrame()
    target_ids = sorted(int(user) for user in rng.choice(candidates, size=n_targets, replace=False))
    target_set = set(target_ids)
    relevant = {user: items for user, items in relevant_all.items() if user in target_set}
    catalog_ids = np.array(sorted(dataset.movies["movie_id"].unique()), dtype=np.int64)
    rows: list[dict[str, object]] = []
    names = {"popularity", "content", "bias_mf", "ease", "hybrid"}
    for onboarding_count in (0, 1, 3, 5, 10):
        train_parts = [historical[~historical["user_id"].isin(target_set)].copy()]
        for user_id in target_ids:
            history = historical[historical["user_id"] == user_id]
            if onboarding_count:
                choose = min(onboarding_count, len(history))
                indices = rng.choice(history.index.to_numpy(), size=choose, replace=False)
                train_parts.append(history.loc[indices])
        train = pd.concat(train_parts, ignore_index=True).sort_index()
        seen = {
            int(user): set(group["item_id"].astype(int)) for user, group in train.groupby("user_id")
        }
        users = [
            user
            for user in target_ids
            if user in relevant and len(set(catalog_ids.tolist()) - seen.get(user, set())) >= 10
        ]
        context = RankingContext(users=users, relevant=relevant, seen=seen, catalog_ids=catalog_ids)
        models = build_models(settings, train, dataset, params, names=names)
        for model_name in ("popularity", "content", "bias_mf", "ease", "hybrid"):
            score = validation_ranking_score(models[model_name], context, k=10)
            rows.append(
                {
                    "onboarding_ratings": int(onboarding_count),
                    "model": model_name,
                    "ndcg@10": float(score),
                    "n_users": int(len(users)),
                    "train_rows": int(len(train)),
                }
            )
    result = pd.DataFrame(rows)
    targets = pd.DataFrame({"user_id": target_ids})
    return result, targets
