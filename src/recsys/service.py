"""Serving-layer helpers shared by FastAPI, CLI and Streamlit."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import joblib

from recsys.config import PROJECT_ROOT

DEFAULT_BUNDLE = PROJECT_ROOT / "reports/artifacts/models/model_bundle.joblib"


def load_bundle(path: str | Path | None = None) -> dict[str, Any]:
    """Load the sanitized, training-only model bundle."""
    bundle_path = Path(path) if path is not None else DEFAULT_BUNDLE
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle not found: {bundle_path}. Run `make all` first.")
    return cast(dict[str, Any], joblib.load(bundle_path))


def recommendation_payload(
    bundle: dict[str, Any], user_id: int, *, k: int = 10, model_name: str | None = None
) -> dict[str, Any]:
    """Create an explainable API/CLI payload from a fitted model."""
    models = bundle["models"]
    selected = model_name or bundle["production_model"]
    if selected not in models:
        raise KeyError(f"Unknown model '{selected}'. Available: {sorted(models)}")
    model = models[selected]
    if k <= 0 or k > 50:
        raise ValueError("k must be between 1 and 50")
    item_ids = model.recommend(int(user_id), k=k, exclude_seen=True)
    scores = model.score_all(int(user_id))
    movies = bundle["dataset"].movies.set_index("movie_id")
    activity = model.activity(int(user_id))
    if hasattr(model, "explain"):
        explanation = model.explain(int(user_id), k=k)
        strategy = explanation["strategy"]
        component_ranks = [
            item.get("component_ranks", {}) for item in explanation["recommendations"]
        ]
    else:
        strategy = "popularity_fallback_no_history" if activity == 0 else selected
        component_ranks = [{} for _ in item_ids]
    items = []
    for rank, (item_id, components) in enumerate(
        zip(item_ids, component_ranks, strict=True), start=1
    ):
        movie = movies.loc[item_id]
        items.append(
            {
                "rank": rank,
                "item_id": int(item_id),
                "title": str(movie["title"]),
                "score": float(scores[model.item_to_index[int(item_id)]]),
                "strategy": strategy,
                "activity": int(activity),
                "component_ranks": components,
            }
        )
    return {
        "user_id": int(user_id),
        "model": selected,
        "strategy": strategy,
        "activity": int(activity),
        "cold_start": activity == 0,
        "recommendations": items,
    }


def similar_payload(
    bundle: dict[str, Any], item_id: int, *, k: int = 10, model_name: str = "content"
) -> dict[str, Any]:
    """Return content- or item-kNN-similar movies with self excluded."""
    models = bundle["models"]
    if model_name not in models or not hasattr(models[model_name], "similar"):
        raise KeyError(f"Model '{model_name}' does not provide similar-item recommendations")
    model = models[model_name]
    item_ids = model.similar(int(item_id), k=k)
    movies = bundle["dataset"].movies.set_index("movie_id")
    return {
        "item_id": int(item_id),
        "model": model_name,
        "similar_items": [
            {"item_id": int(similar), "title": str(movies.loc[similar, "title"])}
            for similar in item_ids
        ],
    }
