"""HTTP API (FastAPI).

    uvicorn anime_recsys.serving.api:create_app --factory --port 8000   # docs: /docs

Endpoints
  GET  /health                       model version, which optional backends are up
  GET  /anime/lookup?q=              title autocomplete (to build a profile)
  GET  /anime/{id}                   title card
  GET  /anime/{id}/similar           more like this (collaborative or by description)
  POST /recommend                    feed for a profile of ratings (anonymous, no login)
  POST /search                       free-text plot / mood search, optionally personal
  POST /ask                          natural-language request: LLM (or rules) parses it
                                     into filters + English search text, then /search
  POST /agent                        vibe dialogue: an LLM calls our models as tools
                                     (llm/agent.py); rules + search without an LLM.
                                     A visitor may bring their own key: X-LLM-Key,
                                     X-LLM-Base-Url (from an allowlist), X-LLM-Model
  POST /events                       client feedback: click / rate
  POST /admin/reload                 hot-swap to the run the production pointer names
                                     (called by the Airflow DAG after promotion;
                                     needs X-Admin-Token, disabled without ADMIN_TOKEN)

The service is stateless: a visitor's profile travels in the request, so any replica
can answer and nothing needs a user database. Redis caches responses, ClickHouse logs
impressions and feedback; both are optional and the API degrades gracefully.
"""

from __future__ import annotations

import secrets
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Literal

import requests
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel, Field

from anime_recsys.llm.query_parser import QueryParser
from anime_recsys.retrieval.filters import RequestFilters
from anime_recsys.serving.cache import Cache, NullCache, RedisCache, make_cache, request_key
from anime_recsys.serving.events import (
    EventLogger,
    NullEventLogger,
    event_row,
    make_event_logger,
)
from anime_recsys.serving.explain import add_explanations
from anime_recsys.serving.settings import Settings

# ------------------------------------------------------------------ schemas


class RatingIn(BaseModel):
    anime_id: int
    rating: int = Field(ge=1, le=10)


class FiltersIn(BaseModel):
    include_adult: bool = False
    exclude_ids: list[int] = Field(default_factory=list)
    max_per_franchise: int | None = Field(default=2, ge=1)
    hide_disliked_franchises: bool = False
    franchise_order: Literal["model", "release", "grouped"] = "model"
    # post-ranking discovery preset (serving.recommender.DISCOVERY); "balanced" costs no
    # NDCG on held-out users and surfaces ~30 % more hits from new, non-head franchises
    discovery: Literal["off", "balanced", "more", "surprise", "finds"] = "balanced"
    genre_diversity: bool = False
    # how obscure a find must be (serving.recommender.FINDS_DEPTH); used by the find slots
    finds_depth: Literal["known", "deeper", "underground"] = "known"


class RecommendRequest(BaseModel):
    ratings: list[RatingIn] = Field(default_factory=list, max_length=2000)
    k: int = Field(default=20, ge=1, le=100)
    filters: FiltersIn = Field(default_factory=FiltersIn)
    model: str = Field(default="ranker", max_length=32,
                       description='"ranker" (CatBoost over all sources) or one source name')
    explain: bool = True
    explain_llm: bool = False
    session_id: str | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    k: int = Field(default=20, ge=1, le=100)
    include_adult: bool = False
    require_synopsis: bool = True
    ratings: list[RatingIn] = Field(default_factory=list, max_length=2000)
    personalize: float = Field(default=0.5, ge=0.0, le=2.0)
    session_id: str | None = None


class AskRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    k: int = Field(default=20, ge=1, le=100)
    include_adult: bool = False
    ratings: list[RatingIn] = Field(default_factory=list, max_length=2000)
    personalize: float = Field(default=0.5, ge=0.0, le=2.0)
    use_llm: bool = True             # parse with the LLM if one is configured; else rules
    explain_llm: bool = False
    session_id: str | None = None


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class AgentRequest(BaseModel):
    """A dialogue with the vibe agent; the history travels in the request (stateless)."""
    messages: list[ChatMessage] = Field(min_length=1, max_length=20)
    ratings: list[RatingIn] = Field(default_factory=list, max_length=2000)
    include_adult: bool = False
    session_id: str | None = None


class EventIn(BaseModel):
    event: Literal["click", "rate"]
    anime_id: int
    request_id: str | None = None
    session_id: str | None = None
    position: int | None = None
    rating: int | None = Field(default=None, ge=1, le=10)
    mode: str = "feed"


class ListResponse(BaseModel):
    request_id: str
    model_version: str
    mode: str
    cached: bool
    latency_ms: float
    items: list[dict]
    meta: dict | None = None


# ------------------------------------------------------------------ app


def create_app(recommender=None, cache: Cache | None = None,
               events: EventLogger | None = None, settings: Settings | None = None,
               llm: Any = "env") -> FastAPI:
    """Factory: production loads artifacts from settings, tests inject fakes.

    `llm="env"` builds an LLMClient from environment variables; None disables it.
    """
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        t = time.time()
        # One request is one profile: BLAS work is a few tiny matrix-vector products.
        # OpenBLAS defaults to a thread per core and the threads fight over them; on a
        # 12-core box ALS fold-in took ~120 ms instead of 0.3 ms with 4 threads.
        from threadpoolctl import threadpool_limits

        threadpool_limits(settings.blas_threads, user_api="blas")
        app.state.rec = recommender
        if app.state.rec is None:
            from anime_recsys.serving.recommender import Recommender

            app.state.rec = Recommender.load(settings)
            app.state.rec.warmup()
        app.state.cache = cache if cache is not None else make_cache(settings.redis_url,
                                                                     settings.cache_ttl)
        app.state.events = events if events is not None else make_event_logger(
            settings.clickhouse_host, settings.clickhouse_port, settings.clickhouse_user,
            settings.clickhouse_password, settings.clickhouse_db)
        if llm == "env":
            from anime_recsys.llm.client import LLMClient

            app.state.llm = LLMClient()
        else:
            app.state.llm = llm
        app.state.parser = QueryParser(app.state.llm,
                                       getattr(app.state.rec, "tag_vocabulary", []))
        logger.info(f"LLM: {'on' if app.state.parser.uses_llm else 'off (rules parser)'}")
        logger.info(f"API ready in {time.time() - t:.1f}s, "
                    f"model version {app.state.rec.model_version}")
        yield
        app.state.events.close()

    app = FastAPI(title="anime-recsys", version="2.0.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                       allow_methods=["*"], allow_headers=["*"])

    def _list(request: Request, mode: str, payload: dict, compute, session_id: str | None
              ) -> ListResponse:
        """Cache lookup -> compute -> log impressions. One place for every list mode."""
        t = time.perf_counter()
        st = request.app.state
        rid = str(uuid.uuid4())
        key = request_key(mode, st.rec.model_version, payload)
        hit = st.cache.get(key)
        cached = hit is not None
        if hit is None:
            out = compute()
            hit = out if isinstance(out, dict) else {"items": out}
            st.cache.set(key, hit)
        items, meta = hit["items"], hit.get("meta")
        st.events.log([
            event_row("impression", mode, st.rec.model_version, rid, session_id,
                      anime_id=it["anime_id"], position=p, score=it.get("score"),
                      payload={"cached": cached} if p == 0 else None)
            for p, it in enumerate(items)
        ])
        return ListResponse(request_id=rid, model_version=st.rec.model_version, mode=mode,
                            cached=cached, latency_ms=round((time.perf_counter() - t) * 1e3, 1),
                            items=items, meta=meta)

    def _explained(items: list[dict], request: Request, query: str | None = None,
                   use_llm: bool = False) -> list[dict]:
        return add_explanations(items, request.app.state.llm, query, use_llm)

    @app.get("/health")
    def health(request: Request) -> dict:
        st = request.app.state
        return {
            "status": "ok",
            "model_version": st.rec.model_version,
            "ranker": getattr(st.rec, "ranker", None) is not None,
            "sources": [s.name for s in getattr(st.rec, "pool_sources", [])],
            # selectable in the UI: every ranker of the run, then every model on its own
            "models": list(getattr(st.rec, "rankers", {"ranker": None}))
                      + [s.name for s in getattr(st.rec, "sources", [])],
            "rankers": {name: [s.name for s in pool]
                        for name, pool in getattr(st.rec, "ranker_pools", {}).items()},
            "model_metrics": getattr(st.rec, "model_info", {}),
            "cache": "redis" if isinstance(st.cache, RedisCache) else
                     ("off" if isinstance(st.cache, NullCache) else type(st.cache).__name__),
            "events": "off" if isinstance(st.events, NullEventLogger) else "clickhouse",
            "llm": st.parser.uses_llm,
            # providers a visitor can use with their own key in /agent
            "byok": list(settings.byok_base_urls),
        }

    @app.get("/anime/lookup")
    def lookup(request: Request, q: str = Query(min_length=1, max_length=100),
               limit: int = Query(10, ge=1, le=50), include_adult: bool = False) -> list[dict]:
        return request.app.state.rec.lookup(q, limit=limit, include_adult=include_adult)

    @app.get("/anime/{anime_id}")
    def card(request: Request, anime_id: int) -> dict:
        rec = request.app.state.rec
        if not rec.exists(anime_id):
            raise HTTPException(404, f"anime {anime_id} not found")
        return rec.card(anime_id, synopsis_chars=5000)

    @app.get("/anime/{anime_id}/similar", response_model=ListResponse)
    def similar(request: Request, anime_id: int, k: int = Query(20, ge=1, le=100),
                include_adult: bool = False, exclude_franchise: bool = True,
                mode: Literal["auto", "collaborative", "content"] = "auto",
                session_id: str | None = None) -> ListResponse:
        rec = request.app.state.rec
        if not rec.exists(anime_id):
            raise HTTPException(404, f"anime {anime_id} not found")
        payload = {"id": anime_id, "k": k, "adult": include_adult,
                   "xf": exclude_franchise, "mode": mode}
        return _list(request, "similar", payload,
                     lambda: _explained(rec.similar(anime_id, k, include_adult,
                                                    exclude_franchise, mode), request),
                     session_id)

    @app.post("/recommend", response_model=ListResponse)
    def recommend(request: Request, body: RecommendRequest) -> ListResponse:
        rec = request.app.state.rec
        ratings = {r.anime_id: r.rating for r in body.ratings}
        f = body.filters
        filters = RequestFilters(include_adult=f.include_adult,
                                 exclude_ids=frozenset(f.exclude_ids),
                                 hide_disliked_franchises=f.hide_disliked_franchises)
        if (body.model not in getattr(rec, "rankers", {"ranker": None})
                and body.model not in getattr(rec, "models", {})):
            raise HTTPException(422, f"unknown model {body.model!r}")
        payload = {"r": sorted(ratings.items()), "k": body.k, "f": f.model_dump(),
                   "explain": body.explain, "llm": body.explain_llm, "m": body.model}

        def compute():
            items = rec.recommend(ratings, body.k, filters, f.max_per_franchise, body.explain,
                                  model=body.model, franchise_order=f.franchise_order,
                                  discovery=f.discovery, genre_diversity=f.genre_diversity,
                                  finds_depth=f.finds_depth)
            return _explained(items, request, use_llm=body.explain_llm) if body.explain else items

        return _list(request, "feed", payload, compute, body.session_id)

    @app.post("/search", response_model=ListResponse)
    def search(request: Request, body: SearchRequest) -> ListResponse:
        rec = request.app.state.rec
        ratings = {r.anime_id: r.rating for r in body.ratings}
        payload = {"q": body.query.strip().lower(), "k": body.k, "adult": body.include_adult,
                   "syn": body.require_synopsis, "r": sorted(ratings.items()),
                   "p": body.personalize}
        resp = _list(request, "search", payload,
                     lambda: _explained(rec.search(body.query, body.k, body.include_adult,
                                                   body.require_synopsis, ratings,
                                                   body.personalize), request),
                     body.session_id)
        request.app.state.events.log([event_row(
            "query", "search", rec.model_version, resp.request_id, body.session_id,
            payload={"query": body.query, "n_ratings": len(ratings)})])
        return resp

    @app.post("/ask", response_model=ListResponse)
    def ask(request: Request, body: AskRequest) -> ListResponse:
        st = request.app.state
        ratings = {r.anime_id: r.rating for r in body.ratings}
        payload = {"q": body.query.strip().lower(), "k": body.k, "adult": body.include_adult,
                   "r": sorted(ratings.items()), "p": body.personalize,
                   "llm": body.explain_llm,
                   "parser": st.parser.uses_llm and body.use_llm}

        def compute() -> dict:
            plan = st.parser.parse(body.query, use_llm=body.use_llm)
            out = st.rec.ask(plan, body.k, body.include_adult, ratings, body.personalize)
            out["items"] = _explained(out["items"], request, body.query, body.explain_llm)
            return out

        resp = _list(request, "ask", payload, compute, body.session_id)
        st.events.log([event_row("query", "ask", st.rec.model_version, resp.request_id,
                                 body.session_id, payload={"query": body.query,
                                                           "plan": (resp.meta or {}).get("plan")})])
        return resp

    def _visitor_llm(key: str | None, base_url: str | None, model: str | None):
        """An LLM client on the visitor's own key, used for this request only: the key is
        neither stored nor logged. The base URL must be on the allowlist."""
        if not key:
            return None
        url = (base_url or "").rstrip("/")
        if url not in settings.byok_base_urls:
            raise HTTPException(400, f"unsupported LLM provider; allowed: "
                                     f"{', '.join(settings.byok_base_urls)}")
        if not model:
            raise HTTPException(400, "X-LLM-Model is required with X-LLM-Key")
        from anime_recsys.llm.client import LLMClient

        return LLMClient(api_key=key, base_url=url, model=model, timeout=60)

    @app.post("/agent")
    def agent(request: Request, body: AgentRequest,
              x_llm_key: str | None = Header(default=None, max_length=300),
              x_llm_base_url: str | None = Header(default=None, max_length=200),
              x_llm_model: str | None = Header(default=None, max_length=100)) -> dict:
        """The LLM talks, our models are its tools (llm/agent.py). Not cached: a dialogue
        is rarely repeated word for word. Without an LLM it falls back to /ask on the last
        user message, so the endpoint never depends on a third party."""
        st = request.app.state
        if body.messages[-1].role != "user":
            raise HTTPException(422, "the last message must come from the user")
        ratings = {r.anime_id: r.rating for r in body.ratings}
        last = body.messages[-1].content
        t = time.perf_counter()
        llm = _visitor_llm(x_llm_key, x_llm_base_url, x_llm_model)
        if llm is None and st.llm is not None and getattr(st.llm, "available", False):
            llm = st.llm
        if llm is None:
            plan = st.parser.parse(last, use_llm=False)
            out = st.rec.ask(plan, 8, body.include_adult, ratings)
            out = {"message": "LLM не настроена: показываю обычный поиск по описанию.",
                   "items": out["items"], "steps": [], "dropped_ids": [], "fallback": True}
        else:
            from anime_recsys.llm.agent import VibeAgent

            try:
                out = VibeAgent(st.rec, llm).run([m.model_dump() for m in body.messages],
                                                 ratings, body.include_adult)
            except requests.HTTPError as e:   # bad key, no balance, unknown model, ...
                code = e.response.status_code if e.response is not None else "?"
                logger.warning(f"agent: LLM provider returned {code}")
                raise HTTPException(502, f"LLM provider returned HTTP {code}") from e
            except Exception as e:  # noqa: BLE001  provider down / bad reply
                logger.warning(f"agent failed: {type(e).__name__}")
                raise HTTPException(502, "LLM provider error") from e
        out["latency_ms"] = round((time.perf_counter() - t) * 1e3, 1)
        out["request_id"] = str(uuid.uuid4())
        st.events.log([event_row("query", "agent", st.rec.model_version, out["request_id"],
                                 body.session_id,
                                 payload={"query": last, "steps": out.get("steps", [])})])
        return out

    @app.post("/admin/reload")
    def reload_model(request: Request,
                     x_admin_token: str | None = Header(default=None)) -> dict:
        """Load the promoted run next to the current one, then swap the reference.

        In-flight requests finish on the old model; cache keys carry the model version,
        so nothing stale is served. Costs 2x model memory for the ~10 s of the load.
        """
        if not settings.admin_token:
            raise HTTPException(404, "admin endpoints are disabled")
        if not secrets.compare_digest(x_admin_token or "", settings.admin_token):
            raise HTTPException(403, "bad admin token")
        from anime_recsys.serving.recommender import Recommender

        st = request.app.state
        t = time.time()
        fresh = Recommender.load(Settings.from_env())   # re-resolves production.json
        fresh.warmup()
        previous = st.rec.model_version
        st.rec = fresh
        st.parser = QueryParser(st.llm, fresh.tag_vocabulary)
        logger.info(f"model reloaded: {previous} -> {fresh.model_version}")
        return {"previous": previous, "model_version": fresh.model_version,
                "seconds": round(time.time() - t, 1)}

    @app.post("/events", status_code=202)
    def feedback(request: Request, body: EventIn) -> dict:
        st = request.app.state
        rid = body.request_id or str(uuid.uuid4())
        try:
            uuid.UUID(rid)
        except ValueError as exc:
            raise HTTPException(422, "request_id must be a UUID") from exc
        st.events.log([event_row(body.event, body.mode, st.rec.model_version, rid,
                                 body.session_id, anime_id=body.anime_id,
                                 position=body.position,
                                 payload={"rating": body.rating} if body.rating else None)])
        return {"accepted": True}

    if settings.static_dir is not None:
        # one-container demo: the built web UI next to the API; routes above win
        from fastapi.staticfiles import StaticFiles

        app.mount("/", StaticFiles(directory=settings.static_dir, html=True), name="web")
    return app
