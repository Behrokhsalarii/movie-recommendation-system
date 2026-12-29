"""Data contracts and schema validation for MovieLens-style tables."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

RATING_COLUMNS = ["user_id", "item_id", "rating", "timestamp"]


@dataclass(frozen=True)
class Dataset:
    """In-memory dataset with explicit, stable schemas."""

    ratings: pd.DataFrame
    movies: pd.DataFrame
    users: pd.DataFrame


def validate_ratings(ratings: pd.DataFrame) -> None:
    """Raise a useful error when ratings violate the data contract."""
    missing = set(RATING_COLUMNS) - set(ratings.columns)
    if missing:
        raise ValueError(f"Missing rating columns: {sorted(missing)}")
    if ratings.empty:
        raise ValueError("Ratings table is empty")
    if ratings[RATING_COLUMNS].isna().any().any():
        raise ValueError("Ratings contain null values")
    if ratings.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Duplicate user-item rating pairs are not allowed")
    if not ratings["rating"].between(1, 5).all():
        raise ValueError("Ratings must be in the closed interval [1, 5]")
    if (ratings["user_id"] <= 0).any() or (ratings["item_id"] <= 0).any():
        raise ValueError("User and item identifiers must be positive integers")


def validate_dataset(dataset: Dataset) -> None:
    """Validate ratings and the referenced movie/user metadata."""
    validate_ratings(dataset.ratings)
    if dataset.movies.empty or dataset.users.empty:
        raise ValueError("Movie and user metadata must not be empty")
    if dataset.movies["movie_id"].duplicated().any():
        raise ValueError("Movie identifiers must be unique")
    if dataset.users["user_id"].duplicated().any():
        raise ValueError("User identifiers must be unique")
    unknown_items = set(dataset.ratings["item_id"]) - set(dataset.movies["movie_id"])
    unknown_users = set(dataset.ratings["user_id"]) - set(dataset.users["user_id"])
    if unknown_items or unknown_users:
        raise ValueError(
            f"Metadata mismatch: {len(unknown_items)} unknown items, "
            f"{len(unknown_users)} unknown users"
        )
