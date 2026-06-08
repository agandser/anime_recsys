"""Recommendation API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from src.api.schemas import (
    AnimeRecommendation,
    GPTRecommendRequest,
    GPTRecommendResponse,
    RecommendRequest,
    RecommendResponse,
)
from src.pipeline.gpt_reranker import GPTReranker, LLMConfigError
from src.pipeline.inference import RecommendationPipeline
from src.utils.text import clean_display_text

router = APIRouter(tags=["recommendations"])

# Set during FastAPI startup.
pipeline: RecommendationPipeline | None = None


def get_pipeline() -> RecommendationPipeline:
    if pipeline is None or pipeline.mappings is None:
        raise HTTPException(status_code=503, detail="Models not loaded yet")
    return pipeline


@router.post("/recommend", response_model=RecommendResponse)
def recommend_by_ratings(request: RecommendRequest) -> RecommendResponse:
    """Get recommendations based on provided anime ratings.

    Accepts a list of (anime_id, score) pairs and returns personalized recommendations.
    """
    pipe = get_pipeline()
    ratings = [{"anime_id": r.anime_id, "score": r.score} for r in request.user_ratings]
    try:
        results = pipe.recommend_for_ratings(
            ratings,
            top_k=request.top_k,
            rank_by=request.rank_by,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    recommendations = [
        AnimeRecommendation(
            anime_id=r["anime_id"],
            title=r["title"],
            genres=r.get("genres", ""),
            score=r["score"],
            rank_by=r.get("rank_by", request.rank_by),
        )
        for r in results
    ]
    return RecommendResponse(recommendations=recommendations)


@router.post("/recommend/gpt", response_model=GPTRecommendResponse)
def recommend_by_gpt_request(request: GPTRecommendRequest) -> GPTRecommendResponse:
    """Natural-language recommendation with GPT candidates and GPT reranking."""
    pipe = get_pipeline()
    allowed_seed_strategies = {
        "auto",
        "profile_only",
        "prompt_titles_only",
        "profile_and_prompt",
        "gpt_candidates_only",
    }
    if request.seed_strategy not in allowed_seed_strategies:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown seed_strategy '{request.seed_strategy}'",
        )
    ratings = [{"anime_id": r.anime_id, "score": r.score} for r in request.user_ratings]
    reranker = GPTReranker()
    try:
        planning_context = pipe.build_gpt_planning_context(
            query=request.query,
            ratings=ratings,
        )
        plan = reranker.interpret_query(query=request.query, context=planning_context)
        if request.seed_strategy != "auto":
            plan["seed_strategy"] = request.seed_strategy
            plan["seed_strategy_override"] = True
            plan["profile_usage_reason"] = (
                f"Manual seed strategy override from request: {request.seed_strategy}."
            )
        context = pipe.build_gpt_rerank_context(
            query=request.query,
            ratings=ratings,
            candidate_pool_size=request.candidate_pool_size,
            fallback_rank_by=request.fallback_rank_by,
            seed_plan=plan,
        )
        gpt_candidate_matches = []
        if request.gpt_candidate_limit > 0:
            generated = reranker.generate_candidates(
                query=request.query,
                context=context,
                limit=request.gpt_candidate_limit,
                plan=plan,
            )
            context, gpt_candidate_matches = pipe.merge_gpt_candidates(
                context,
                generated.get("candidates", []),
                limit=request.gpt_candidate_limit,
            )
        gpt_result = reranker.rerank(
            query=request.query,
            context=context,
            top_k=request.top_k,
            plan=plan,
        )
        results = pipe.format_gpt_reranked_results(
            context.get("candidates", []),
            gpt_result.get("recommendations", []),
            top_k=request.top_k,
        )
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM reranker failed: {exc}") from exc

    recommendations = [
        AnimeRecommendation(
            anime_id=r["anime_id"],
            title=r["title"],
            genres=r.get("genres", ""),
            score=r["score"],
            rank_by=r.get("rank_by", "gpt_rerank"),
            reason=r.get("reason"),
        )
        for r in results
    ]
    return GPTRecommendResponse(
        recommendations=recommendations,
        summary=str(gpt_result.get("summary", "")),
        intent=str(gpt_result.get("intent", "")),
        seed_strategy=str(context.get("seed_strategy", plan.get("seed_strategy", ""))),
        profile_usage_reason=str(plan.get("profile_usage_reason", "")),
        selected_models=[
            str(model_name) for model_name in gpt_result.get("selected_models", [])
        ],
        model_weights={
            str(model_name): float(weight)
            for model_name, weight in gpt_result.get("model_weights", {}).items()
        },
        gpt_candidate_matches=gpt_candidate_matches,
    )


@router.get("/recommend/{user_id}", response_model=RecommendResponse)
def recommend_for_user(
    user_id: int,
    top_k: int = Query(default=10, ge=1, le=100),
) -> RecommendResponse:
    """Get recommendations for an existing user by their original ID."""
    pipe = get_pipeline()
    user2idx = pipe.mappings.get("user2idx", {})

    if user_id not in user2idx:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found")

    user_idx = user2idx[user_id]
    results = pipe.recommend_for_user(user_idx, top_k=top_k)

    recommendations = [
        AnimeRecommendation(
            anime_id=r["anime_id"],
            title=r["title"],
            genres=r.get("genres", ""),
            score=r["score"],
        )
        for r in results
    ]
    return RecommendResponse(recommendations=recommendations)


@router.get("/similar/{anime_id}")
def get_similar_anime(
    anime_id: int,
    top_k: int = Query(default=10, ge=1, le=50),
) -> dict:
    """Get similar anime from ALS item embeddings."""
    pipe = get_pipeline()
    anime2idx = pipe.mappings.get("anime2idx", {})
    idx2anime = pipe.mappings.get("idx2anime", {})

    if anime_id not in anime2idx:
        raise HTTPException(status_code=404, detail=f"Anime {anime_id} not found")

    anime_idx = anime2idx[anime_id]
    target_emb = pipe.als_model.get_item_embedding(anime_idx)

    import numpy as np
    n_items = pipe.mappings["n_anime"]
    similarities = []
    for idx in range(n_items):
        if idx == anime_idx:
            continue
        emb = pipe.als_model.get_item_embedding(idx)
        cos_sim = np.dot(target_emb, emb) / (
            np.linalg.norm(target_emb) * np.linalg.norm(emb) + 1e-8
        )
        similarities.append((idx, float(cos_sim)))

    similarities.sort(key=lambda x: x[1], reverse=True)
    top = similarities[:top_k]

    anime_names = dict(zip(pipe.anime_meta["anime_idx"], pipe.anime_meta["name"]))
    results = [
        {
            "anime_id": int(idx2anime.get(idx, idx)),
            "title": clean_display_text(anime_names.get(idx, f"Anime_{idx}")),
            "similarity": round(sim, 4),
        }
        for idx, sim in top
    ]
    return {"anime_id": anime_id, "similar": results}


@router.get("/anime/search")
def search_anime(
    q: str = Query(..., min_length=2, description="Part of an anime title"),
    limit: int = Query(default=10, ge=1, le=50),
) -> dict:
    """Search anime available in the trained catalog."""
    pipe = get_pipeline()
    meta = pipe.anime_meta
    if meta is None:
        raise HTTPException(status_code=503, detail="Anime metadata not loaded")

    mask = meta["name"].str.contains(q, case=False, na=False, regex=False)
    rows = meta.loc[mask, ["anime_id", "name", "genre", "type"]].head(limit)
    results = [
        {
            "anime_id": int(row["anime_id"]),
            "title": clean_display_text(row["name"]),
            "genres": clean_display_text(row.get("genre", "")),
            "type": clean_display_text(row.get("type", "")),
        }
        for _, row in rows.iterrows()
    ]
    return {"query": q, "results": results}


@router.get("/users/sample")
def sample_users(limit: int = Query(default=10, ge=1, le=100)) -> dict:
    """Return user IDs that exist in the trained dataset."""
    pipe = get_pipeline()
    user_ids = list(pipe.mappings.get("user2idx", {}).keys())[:limit]
    return {"user_ids": [int(uid) for uid in user_ids]}
