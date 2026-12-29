from __future__ import annotations

import pandas as pd
import pytest

from recsys.data.loader import MOVIE_COLUMNS, USER_COLUMNS, data_health, load_movielens_100k
from recsys.data.schema import Dataset, validate_dataset
from recsys.evaluation.bias import add_beyond_accuracy_metrics, fairness_tables


def test_real_style_loader_and_health_card(tiny_dataset, tmp_path) -> None:
    tiny_dataset.ratings.to_csv(tmp_path / "u.data", sep="\t", header=False, index=False)
    tiny_dataset.movies[MOVIE_COLUMNS].to_csv(
        tmp_path / "u.item", sep="|", header=False, index=False, encoding="latin-1"
    )
    tiny_dataset.users[USER_COLUMNS].to_csv(tmp_path / "u.user", sep="|", header=False, index=False)
    loaded = load_movielens_100k(tmp_path)
    assert len(loaded.ratings) == len(tiny_dataset.ratings)
    assert loaded.movies["release_year"].notna().all()
    health = data_health(loaded)
    assert health["n_ratings"] == len(tiny_dataset.ratings)
    assert health["duplicate_user_item_pairs"] == 0
    with pytest.raises(FileNotFoundError):
        load_movielens_100k(tmp_path / "missing")


def test_dataset_schema_rejects_metadata_mismatch(tiny_dataset) -> None:
    broken = Dataset(
        ratings=tiny_dataset.ratings,
        movies=tiny_dataset.movies.iloc[1:].reset_index(drop=True),
        users=tiny_dataset.users,
    )
    with pytest.raises(ValueError, match="Metadata mismatch"):
        validate_dataset(broken)


def test_beyond_accuracy_and_fairness_tables(tiny_dataset) -> None:
    recommendations = pd.DataFrame(
        [
            {"model": "m", "user_id": 10, "item_id": 101, "rank": 1, "score": 1.0},
            {"model": "m", "user_id": 10, "item_id": 202, "rank": 2, "score": 0.5},
            {"model": "m", "user_id": 20, "item_id": 303, "rank": 1, "score": 1.0},
            {"model": "m", "user_id": 20, "item_id": 404, "rank": 2, "score": 0.5},
        ]
    )
    summary = add_beyond_accuracy_metrics(
        pd.DataFrame({"model": ["m"]}), recommendations, tiny_dataset.ratings, tiny_dataset
    )
    assert {"catalog_coverage@10", "novelty@10", "arp@10", "ild@10"}.issubset(summary.columns)
    rows = []
    for model in ["m"]:
        for group in ["F", "M"]:
            for user in range(30):
                rows.append(
                    {
                        "model": model,
                        "k": 10,
                        "user_id": user,
                        "gender": group,
                        "age_band": "25-34",
                        "activity_band": "<50",
                        "ndcg@10": 0.1 if group == "F" else 0.2,
                        "precision@10": 0.1,
                        "recall@10": 0.2,
                    }
                )
    detail, gaps = fairness_tables(pd.DataFrame(rows), min_group_size=30)
    assert not detail.empty and not gaps.empty
    assert (gaps["max_min_gap"] > 0).any()
