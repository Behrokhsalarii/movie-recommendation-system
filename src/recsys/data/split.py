"""Leakage-safe per-user temporal and random data splits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Split:
    """Three disjoint partitions; every user is represented when possible."""

    name: str
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def summary(self) -> dict[str, object]:
        """Return partition sizes and a compact leakage diagnostic."""
        train_items = set(self.train["item_id"])
        test_items = set(self.test["item_id"])
        popular_train = self.train["item_id"].value_counts().head(4).index
        popular_test = self.test["item_id"].value_counts().head(4).index
        return {
            "name": self.name,
            "train_rows": int(len(self.train)),
            "validation_rows": int(len(self.validation)),
            "test_rows": int(len(self.test)),
            "train_users": int(self.train["user_id"].nunique()),
            "validation_users": int(self.validation["user_id"].nunique()),
            "test_users": int(self.test["user_id"].nunique()),
            "train_mean_rating": round(float(self.train["rating"].mean()), 6),
            "test_mean_rating": round(float(self.test["rating"].mean()), 6),
            "test_items_unseen_in_train_percent": round(
                100 * len(test_items - train_items) / max(1, len(test_items)), 2
            ),
            "top4_train_items_in_test_top4": int(len(set(popular_train) & set(popular_test))),
        }


def refit_on_train_validation(split: Split) -> Split:
    """Return a split ready for final fitting after validation-only tuning.

    Hyperparameters are selected on ``split.validation``. For the one-time test
    evaluation, those validation interactions become available training history;
    test interactions remain disjoint and are also excluded from ``seen`` items.
    The original validation frame is retained for auditability.
    """
    final_train = pd.concat([split.train, split.validation], ignore_index=True).sort_index()
    return Split(name=split.name, train=final_train, validation=split.validation, test=split.test)


def _holdout_counts(
    n: int, test_fraction: float, validation_fraction: float, min_train: int, min_holdout: int
) -> tuple[int, int]:
    if n < min_train + 2 * min_holdout:
        raise ValueError(f"User has only {n} ratings; cannot create three non-empty partitions")
    n_test = max(min_holdout, int(round(n * test_fraction)))
    n_validation = max(min_holdout, int(round(n * validation_fraction)))
    while n - n_test - n_validation < min_train:
        if n_test >= n_validation and n_test > min_holdout:
            n_test -= 1
        elif n_validation > min_holdout:
            n_validation -= 1
        else:
            raise ValueError("Unable to satisfy minimum training size")
    return n_test, n_validation


def temporal_split(
    ratings: pd.DataFrame,
    *,
    test_fraction: float = 0.10,
    validation_fraction: float = 0.10,
    min_train: int = 5,
    min_holdout: int = 2,
) -> Split:
    """Use each user's latest interactions for test and preceding ones for validation."""
    train_parts: list[pd.DataFrame] = []
    validation_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    for _, group in ratings.groupby("user_id", sort=True):
        ordered = group.sort_values(["timestamp", "item_id"], kind="mergesort")
        n_test, n_validation = _holdout_counts(
            len(ordered), test_fraction, validation_fraction, min_train, min_holdout
        )
        test_parts.append(ordered.iloc[-n_test:])
        validation_parts.append(ordered.iloc[-n_test - n_validation : -n_test])
        train_parts.append(ordered.iloc[: -n_test - n_validation])
    return Split(
        name="temporal_per_user",
        train=pd.concat(train_parts).sort_index(),
        validation=pd.concat(validation_parts).sort_index(),
        test=pd.concat(test_parts).sort_index(),
    )


def random_split(
    ratings: pd.DataFrame,
    *,
    seed: int = 42,
    test_fraction: float = 0.10,
    validation_fraction: float = 0.10,
    min_train: int = 5,
    min_holdout: int = 2,
) -> Split:
    """Randomize within each user while preserving the temporal partition sizes."""
    rng = np.random.default_rng(seed)
    train_parts: list[pd.DataFrame] = []
    validation_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    for _, group in ratings.groupby("user_id", sort=True):
        n_test, n_validation = _holdout_counts(
            len(group), test_fraction, validation_fraction, min_train, min_holdout
        )
        indices = group.index.to_numpy().copy()
        rng.shuffle(indices)
        test_parts.append(group.loc[indices[:n_test]])
        validation_parts.append(group.loc[indices[n_test : n_test + n_validation]])
        train_parts.append(group.loc[indices[n_test + n_validation :]])
    return Split(
        name="random_per_user_sensitivity",
        train=pd.concat(train_parts).sort_index(),
        validation=pd.concat(validation_parts).sort_index(),
        test=pd.concat(test_parts).sort_index(),
    )
