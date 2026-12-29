"""Loaders for the public MovieLens-100k distribution."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.data.schema import RATING_COLUMNS, Dataset, validate_dataset

GENRES = [
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]
MOVIE_COLUMNS = [
    "movie_id",
    "title",
    "release_date",
    "video_release_date",
    "imdb_url",
    *GENRES,
]
USER_COLUMNS = ["user_id", "age", "gender", "occupation", "zip_code"]


def _release_year(value: object) -> float:
    match = re.search(r"(\d{4})\s*$", str(value))
    return float(match.group(1)) if match else float("nan")


def load_movielens_100k(raw_dir: str | Path) -> Dataset:
    """Load ``u.data``, ``u.item`` and ``u.user`` without assuming contiguous IDs."""
    root = Path(raw_dir)
    ratings_path = root / "u.data"
    movies_path = root / "u.item"
    users_path = root / "u.user"
    for path in (ratings_path, movies_path, users_path):
        if not path.exists():
            raise FileNotFoundError(f"Required MovieLens file not found: {path}")

    ratings = pd.read_csv(
        ratings_path,
        sep="\t",
        header=None,
        names=RATING_COLUMNS,
        dtype={"user_id": "int64", "item_id": "int64", "rating": "float64", "timestamp": "int64"},
    )
    movies = pd.read_csv(
        movies_path,
        sep="|",
        header=None,
        names=MOVIE_COLUMNS,
        encoding="latin-1",
        keep_default_na=False,
        dtype=str,
    )
    movies["movie_id"] = movies["movie_id"].astype("int64")
    for genre in GENRES:
        movies[genre] = movies[genre].astype("int64")
    movies["release_year"] = movies["release_date"].map(_release_year)
    movies["decade"] = (movies["release_year"] // 10 * 10).astype("Int64")
    movies["title_text"] = movies["title"].fillna("")

    users = pd.read_csv(
        users_path,
        sep="|",
        header=None,
        names=USER_COLUMNS,
        dtype={"user_id": "int64", "age": "int64", "occupation": "str"},
        keep_default_na=False,
    )
    # ZIP codes are deliberately retained only in the raw source and never used as features.
    dataset = Dataset(ratings=ratings, movies=movies, users=users)
    validate_dataset(dataset)
    return dataset


def data_health(dataset: Dataset) -> dict[str, object]:
    """Compute a compact data-health card using only training-independent source metadata."""
    ratings = dataset.ratings
    n_users = int(ratings["user_id"].nunique())
    n_items = int(ratings["item_id"].nunique())
    n_ratings = int(len(ratings))
    user_counts = ratings.groupby("user_id").size()
    item_counts = ratings.groupby("item_id").size()
    possible = n_users * n_items
    timestamps = pd.to_datetime(ratings["timestamp"], unit="s", utc=True)
    top_items = item_counts.nlargest(max(1, int(np.ceil(len(item_counts) * 0.10))))
    return {
        "dataset": "MovieLens-100k",
        "n_ratings": n_ratings,
        "n_users": n_users,
        "n_items": n_items,
        "sparsity_percent": round(100 * (1 - n_ratings / possible), 4),
        "duplicate_user_item_pairs": int(ratings.duplicated(["user_id", "item_id"]).sum()),
        "null_cells": int(ratings.isna().sum().sum()),
        "rating_min": float(ratings["rating"].min()),
        "rating_max": float(ratings["rating"].max()),
        "rating_distribution": {
            str(int(key)): int(value)
            for key, value in ratings["rating"].value_counts().sort_index().items()
        },
        "timestamp_min_utc": timestamps.min().isoformat(),
        "timestamp_max_utc": timestamps.max().isoformat(),
        "user_ratings_min": int(user_counts.min()),
        "user_ratings_median": float(user_counts.median()),
        "user_ratings_max": int(user_counts.max()),
        "users_below_20_ratings_percent": round(100 * float((user_counts < 20).mean()), 2),
        "users_with_100_plus_ratings_percent": round(100 * float((user_counts >= 100).mean()), 2),
        "items_below_5_ratings_percent": round(100 * float((item_counts < 5).mean()), 2),
        "top_10_percent_items_rating_share_percent": round(
            100 * float(top_items.sum() / n_ratings), 2
        ),
        "ids_contiguous": bool(
            set(ratings["user_id"]) == set(range(1, n_users + 1))
            and set(ratings["item_id"]) == set(range(1, n_items + 1))
        ),
    }
