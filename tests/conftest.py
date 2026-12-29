from __future__ import annotations

import pandas as pd
import pytest

from recsys.data.loader import GENRES
from recsys.data.schema import Dataset


@pytest.fixture
def tiny_dataset() -> Dataset:
    users = pd.DataFrame(
        {
            "user_id": [10, 20, 30, 40, 50],
            "age": [22, 31, 45, 57, 29],
            "gender": ["F", "M", "F", "M", "F"],
            "occupation": ["student", "engineer", "teacher", "artist", "engineer"],
            "zip_code": ["00000"] * 5,
        }
    )
    movie_ids = [101, 202, 303, 404, 505, 606, 707, 808]
    movies = pd.DataFrame({"movie_id": movie_ids, "title": [f"Movie {item}" for item in movie_ids]})
    movies["title_text"] = movies["title"]
    movies["release_date"] = ["01-01-2000"] * len(movies)
    movies["video_release_date"] = [""] * len(movies)
    movies["imdb_url"] = ["https://example.invalid"] * len(movies)
    movies["release_year"] = 2000.0
    movies["decade"] = pd.array([2000] * len(movies), dtype="Int64")
    for index, genre in enumerate(GENRES):
        movies[genre] = [(index + row) % 2 for row in range(len(movies))]
    rows = []
    timestamp = 1_000_000
    for user_index, user_id in enumerate(users["user_id"]):
        for item_index, item_id in enumerate(movie_ids[:6]):
            if (user_index + item_index) % 7 == 0:
                continue
            rows.append(
                {
                    "user_id": int(user_id),
                    "item_id": int(item_id),
                    "rating": float((user_index + item_index) % 5 + 1),
                    "timestamp": timestamp,
                }
            )
            timestamp += 100
    ratings = pd.DataFrame(rows)
    return Dataset(ratings=ratings, movies=movies, users=users)
