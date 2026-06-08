"""FastAPI app for serving anime recommendations."""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from loguru import logger

from src.api.routers import recommend
from src.api.schemas import HealthResponse
from src.pipeline.inference import RecommendationPipeline

ARTIFACTS_DIR = os.getenv("ANIME_RECSYS_ARTIFACTS_DIR", "artifacts")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Load the recommendation pipeline on startup."""
    if Path(ARTIFACTS_DIR).exists():
        logger.info("Loading recommendation pipeline...")
        pipe = RecommendationPipeline(artifacts_dir=ARTIFACTS_DIR)
        pipe.load()
        recommend.pipeline = pipe
        logger.info("Pipeline loaded successfully")
    else:
        logger.warning(
            f"Artifacts directory '{ARTIFACTS_DIR}' not found. "
            "API will start without models. Train models first."
        )
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Anime Recommendation System",
    description=(
        "Two-stage anime recommendation API.\n"
        "Library-backed retrieval models generate candidates, then CatBoost reranks them."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(recommend.router)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    pipe = recommend.pipeline
    if pipe is None or pipe.mappings is None:
        return HealthResponse(status="degraded", models_loaded=False)
    return HealthResponse(
        status="ok",
        models_loaded=True,
        n_users=pipe.mappings.get("n_users", 0),
        n_anime=pipe.mappings.get("n_anime", 0),
    )
