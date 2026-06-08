"""Pydantic schemas for the recommendation API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AnimeRating(BaseModel):
    anime_id: int = Field(..., description="MAL anime ID")
    score: float = Field(..., ge=1, le=10, description="User rating (1-10)")


class RecommendRequest(BaseModel):
    user_ratings: list[AnimeRating] = Field(
        ..., min_length=1, description="List of anime ratings"
    )
    top_k: int = Field(default=10, ge=1, le=100, description="Number of recommendations")
    rank_by: str = Field(
        default="catboost",
        description=(
            "Ranking signal: catboost, als, ease, bert4rec, multivae, "
            "external_animerecbert, popular, content, text_description"
        ),
    )


class AnimeRecommendation(BaseModel):
    anime_id: int
    title: str
    genres: str
    score: float = Field(..., description="Predicted relevance score")
    rank_by: str = "catboost"
    reason: str | None = None


class RecommendResponse(BaseModel):
    recommendations: list[AnimeRecommendation]
    model_version: str = "0.1.0"


class GPTRecommendRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Natural-language request describing what the user wants to watch",
    )
    user_ratings: list[AnimeRating] = Field(
        default_factory=list,
        description="Optional list of anime ratings used as personalization seeds",
    )
    top_k: int = Field(default=10, ge=1, le=30, description="Number of recommendations")
    candidate_pool_size: int = Field(
        default=60,
        ge=20,
        le=120,
        description="Local model candidates exposed to the GPT reranker",
    )
    gpt_candidate_limit: int = Field(
        default=24,
        ge=0,
        le=40,
        description="Extra catalog-matched candidates proposed by the GPT candidater",
    )
    fallback_rank_by: str = Field(
        default="catboost",
        description="Local ranking signal used to order the candidate context",
    )
    seed_strategy: str = Field(
        default="auto",
        description=(
            "Seed strategy override: auto, profile_only, prompt_titles_only, "
            "profile_and_prompt, gpt_candidates_only"
        ),
    )


class GPTRecommendResponse(RecommendResponse):
    summary: str = ""
    intent: str = ""
    seed_strategy: str = ""
    profile_usage_reason: str = ""
    selected_models: list[str] = Field(default_factory=list)
    model_weights: dict[str, float] = Field(default_factory=dict)
    gpt_candidate_matches: list[dict[str, Any]] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    n_users: int = 0
    n_anime: int = 0
