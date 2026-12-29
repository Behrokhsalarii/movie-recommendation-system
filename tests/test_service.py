from __future__ import annotations

from fastapi.testclient import TestClient

from recsys.api import app
from recsys.service import recommendation_payload, similar_payload


def test_api_health() -> None:
    assert TestClient(app).get("/health").status_code == 200


def test_explainable_service_payload(tiny_dataset) -> None:
    from recsys.models.content import ContentRecommender
    from recsys.models.linear import EASERecommender

    content = ContentRecommender().fit(tiny_dataset.ratings, tiny_dataset)
    ease = EASERecommender(regularization=2).fit(tiny_dataset.ratings, tiny_dataset)
    dataset = tiny_dataset
    dataset.users.drop(columns=["zip_code"])
    bundle = {
        "models": {"content": content, "ease": ease},
        "production_model": "ease",
        "dataset": dataset,
    }
    payload = recommendation_payload(bundle, 999999, k=2, model_name="content")
    assert payload["cold_start"] is True
    assert len(payload["recommendations"]) <= 2
    similar = similar_payload(bundle, 101, k=2, model_name="content")
    assert all(item["item_id"] != 101 for item in similar["similar_items"])
