"""FastAPI inference service for the sanitized recommender bundle."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from recsys.service import load_bundle, recommendation_payload, similar_payload


class RecommendationItem(BaseModel):
    rank: int
    item_id: int
    title: str
    score: float
    strategy: str
    activity: int
    component_ranks: dict[str, float] = Field(default_factory=dict)


class RecommendationResponse(BaseModel):
    user_id: int
    model: str
    strategy: str
    activity: int
    cold_start: bool
    recommendations: list[RecommendationItem]


class SimilarItem(BaseModel):
    item_id: int
    title: str


class SimilarResponse(BaseModel):
    item_id: int
    model: str
    similar_items: list[SimilarItem]


def _bundle() -> dict[str, Any]:
    return load_bundle()


def create_app() -> FastAPI:
    """Create the API without loading a model at import time."""
    app = FastAPI(title="Context-aware Movie Recommender", version="1.0.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "recsys", "version": "1.0.0"}

    @app.get("/models")
    def models() -> dict[str, Any]:
        bundle = _bundle()
        return {
            "production_model": bundle["production_model"],
            "available_models": sorted(bundle["models"]),
        }

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        bundle = _bundle()
        return {"production_model": bundle["production_model"], "models": bundle["metrics"]}

    @app.get("/recommend/{user_id}", response_model=RecommendationResponse)
    def recommend(
        user_id: int,
        k: int = Query(default=10, ge=1, le=50),
        model: str | None = Query(default=None),
    ) -> dict[str, Any]:
        try:
            return recommendation_payload(_bundle(), int(user_id), k=k, model_name=model)
        except (KeyError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.get("/similar/{item_id}", response_model=SimilarResponse)
    def similar(
        item_id: int,
        k: int = Query(default=10, ge=1, le=50),
        model: str = Query(default="content"),
    ) -> dict[str, Any]:
        try:
            return similar_payload(_bundle(), int(item_id), k=k, model_name=model)
        except (KeyError, ValueError) as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

    return app


app = create_app()
