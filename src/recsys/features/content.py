"""Content features built only from movie metadata, never from test ratings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from recsys.data.loader import GENRES


@dataclass(frozen=True)
class ContentFeatures:
    """Sparse item feature matrix aligned to sorted movie IDs."""

    matrix: sparse.csr_matrix
    item_ids: np.ndarray
    feature_names: list[str]


def build_content_features(movies: pd.DataFrame) -> ContentFeatures:
    """Combine title TF-IDF, genre indicators, and release-decade indicators."""
    ordered = movies.sort_values("movie_id").reset_index(drop=True)
    item_ids = ordered["movie_id"].to_numpy(dtype=np.int64)
    titles = ordered["title_text"].fillna("").astype(str).tolist()
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        max_features=3000,
        sublinear_tf=True,
    )
    title_matrix = vectorizer.fit_transform(titles)
    genre_matrix = sparse.csr_matrix(ordered[GENRES].to_numpy(dtype=float) * 2.0)
    decade_values = ordered["decade"].astype("Int64").astype(str).fillna("unknown")
    decade_matrix = pd.get_dummies(decade_values, dtype=float)
    decade_matrix = sparse.csr_matrix(decade_matrix.to_numpy())
    matrix = sparse.hstack([title_matrix, genre_matrix, decade_matrix], format="csr", dtype=float)
    matrix = normalize(matrix, norm="l2", axis=1).tocsr()
    feature_names = vectorizer.get_feature_names_out().tolist()
    feature_names += [f"genre:{genre}" for genre in GENRES]
    feature_names += (
        [f"decade:{column}" for column in decade_matrix.columns]
        if hasattr(decade_matrix, "columns")
        else []
    )
    return ContentFeatures(matrix=matrix, item_ids=item_ids, feature_names=feature_names)
