"""Streamlit frontend for the anime recommender API."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("ANIME_RECSYS_API_URL", "http://localhost:8000").rstrip("/")


def api_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    response = requests.get(f"{API_URL}{path}", params=params, timeout=20)
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = requests.post(f"{API_URL}{path}", json=payload, timeout=60)
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise requests.HTTPError(f"{response.status_code} API error: {detail}", response=response)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=60)
def check_health() -> dict[str, Any]:
    try:
        return api_get("/health")
    except requests.RequestException as exc:
        return {"status": "offline", "models_loaded": False, "detail": str(exc)}


@st.cache_data(ttl=300)
def search_anime(query: str, limit: int = 50) -> list[dict[str, Any]]:
    if len(query.strip()) < 2:
        return []
    try:
        return api_get("/anime/search", {"q": query, "limit": limit})["results"]
    except requests.RequestException:
        return []


RANKING_OPTIONS = {
    "CatBoost final": "catboost",
    "EASE collaborative": "ease",
    "ALS profile": "als",
    "BERT4Rec online": "bert4rec",
    "AnimeRecBERT external": "external_animerecbert",
    "MultiVAE online": "multivae",
    "Description similarity": "text_description",
    "Content embeddings": "content",
    "Popularity": "popular",
}

SEED_STRATEGY_OPTIONS = {
    "Auto": "auto",
    "Profile only": "profile_only",
    "Prompt titles": "prompt_titles_only",
    "Profile + prompt": "profile_and_prompt",
    "GPT candidates": "gpt_candidates_only",
}


def get_recommendations(
    profile: dict[int, dict[str, Any]],
    top_k: int,
    rank_by: str,
) -> list[dict[str, Any]]:
    payload = {
        "user_ratings": [
            {"anime_id": anime_id, "score": item["score"]}
            for anime_id, item in profile.items()
        ],
        "top_k": top_k,
        "rank_by": rank_by,
    }
    return api_post("/recommend", payload)["recommendations"]


def get_gpt_recommendations(
    profile: dict[int, dict[str, Any]],
    query: str,
    top_k: int,
    candidate_pool_size: int,
    gpt_candidate_limit: int,
    seed_strategy: str,
) -> dict[str, Any]:
    payload = {
        "query": query,
        "user_ratings": [
            {"anime_id": anime_id, "score": item["score"]}
            for anime_id, item in profile.items()
        ],
        "top_k": top_k,
        "candidate_pool_size": candidate_pool_size,
        "gpt_candidate_limit": gpt_candidate_limit,
        "fallback_rank_by": "catboost",
        "seed_strategy": seed_strategy,
    }
    return api_post("/recommend/gpt", payload)


def ensure_state() -> None:
    st.session_state.setdefault("profile", {})
    st.session_state.setdefault("recommendations", [])
    st.session_state.setdefault("last_error", "")
    st.session_state.setdefault("last_rank_by", "catboost")
    st.session_state.setdefault("gpt_summary", "")
    st.session_state.setdefault("gpt_intent", "")
    st.session_state.setdefault("gpt_seed_strategy", "")
    st.session_state.setdefault("gpt_profile_usage_reason", "")
    st.session_state.setdefault("gpt_candidate_matches", [])


def add_selected_anime(anime: dict[str, Any], score: int) -> None:
    st.session_state.profile[int(anime["anime_id"])] = {
        "title": anime["title"],
        "genres": anime.get("genres", ""),
        "type": anime.get("type", ""),
        "score": score,
    }
    st.session_state.recommendations = []


def sync_profile_from_editor(edited_df: pd.DataFrame) -> None:
    if edited_df.empty:
        st.session_state.profile = {}
        st.session_state.recommendations = []
        return

    next_profile: dict[int, dict[str, Any]] = {}
    for row in edited_df.to_dict("records"):
        if row.get("remove"):
            continue
        anime_id = int(row["anime_id"])
        next_profile[anime_id] = {
            "title": row["title"],
            "genres": row.get("genres", ""),
            "type": row.get("type", ""),
            "score": int(row["score"]),
        }

    if next_profile != st.session_state.profile:
        st.session_state.profile = next_profile
        st.session_state.recommendations = []


def profile_dataframe() -> pd.DataFrame:
    rows = [
        {
            "anime_id": anime_id,
            "title": item["title"],
            "score": item["score"],
            "type": item.get("type", ""),
            "genres": item.get("genres", ""),
            "remove": False,
        }
        for anime_id, item in st.session_state.profile.items()
    ]
    return pd.DataFrame(rows)


def render_recommendation_card(item: dict[str, Any], rank: int, score_label: str) -> None:
    with st.container(border=True):
        cols = st.columns([0.08, 0.72, 0.2])
        cols[0].metric("#", rank)
        cols[1].subheader(item["title"])
        cols[1].caption(item.get("genres") or "genres unavailable")
        if item.get("reason"):
            cols[1].write(item["reason"])
        cols[2].metric(score_label, f"{item['score']:.3f}")


st.set_page_config(
    page_title="Anime Recommender",
    page_icon="A",
    layout="wide",
)
ensure_state()

health = check_health()
models_loaded = bool(health.get("models_loaded"))

st.title("Anime Recommender")

top_bar = st.columns([0.25, 0.25, 0.5])
top_bar[0].metric("API", health.get("status", "unknown"))
top_bar[1].metric("catalog", f"{health.get('n_anime', 0):,}")
top_bar[2].caption(f"`{API_URL}`")

if not models_loaded:
    st.error("API models are not loaded yet.")
    st.stop()

left, right = st.columns([0.44, 0.56], gap="large")

with left:
    st.header("Profile")
    st.caption(f"{len(st.session_state.profile)} rated anime selected")

    query = st.text_input("Anime search", placeholder="Cowboy Bebop")
    options = search_anime(query)

    if options:
        labels = [
            f"{item['title']} · {item.get('type') or 'Unknown'} · #{item['anime_id']}"
            for item in options
        ]
        selected_label = st.selectbox("Search results", labels, index=0)
        selected = options[labels.index(selected_label)]

        cols = st.columns([0.55, 0.45])
        score = cols[0].slider("Rating", min_value=1, max_value=10, value=8)
        if cols[1].button("Add rating", use_container_width=True):
            add_selected_anime(selected, score)
            st.rerun()

    profile_df = profile_dataframe()
    if profile_df.empty:
        st.info("Add at least one rated anime.")
    else:
        edited = st.data_editor(
            profile_df,
            hide_index=True,
            use_container_width=True,
            column_order=["title", "score", "type", "genres", "remove", "anime_id"],
            disabled=["title", "type", "genres", "anime_id"],
            column_config={
                "title": st.column_config.TextColumn("Title", width="medium"),
                "score": st.column_config.NumberColumn("Rating", min_value=1, max_value=10, step=1),
                "type": st.column_config.TextColumn("Type", width="small"),
                "genres": st.column_config.TextColumn("Genres", width="large"),
                "remove": st.column_config.CheckboxColumn("Remove"),
                "anime_id": st.column_config.NumberColumn("MAL ID"),
            },
            key="profile_editor",
        )
        sync_profile_from_editor(edited)

        if st.button("Clear profile", use_container_width=True):
            st.session_state.profile = {}
            st.session_state.recommendations = []
            st.rerun()

with right:
    st.header("Recommendations")

    mode = st.radio(
        "Recommendation mode",
        ["Model ranking", "GPT request"],
        horizontal=True,
    )

    selected_rank_label = "GPT rerank" if mode == "GPT request" else "CatBoost final"
    if mode == "Model ranking":
        controls = st.columns([0.35, 0.35, 0.3])
        top_k = controls[0].slider("Top K", min_value=5, max_value=100, value=20, step=5)
        controls[0].caption("Final feed cutoff. Candidate retrieval is wider than this.")
        selected_rank_label = controls[1].selectbox(
            "Ranking signal",
            list(RANKING_OPTIONS),
            index=0,
        )
        rank_by = RANKING_OPTIONS[selected_rank_label]
        if rank_by != st.session_state.last_rank_by:
            st.session_state.last_rank_by = rank_by
            st.session_state.recommendations = []

        run_button = controls[2].button(
            "Get recommendations",
            disabled=not st.session_state.profile,
            use_container_width=True,
            type="primary",
        )

        if run_button:
            try:
                with st.spinner("Ranking candidates"):
                    st.session_state.recommendations = get_recommendations(
                        st.session_state.profile,
                        top_k=top_k,
                        rank_by=rank_by,
                    )
                    st.session_state.gpt_summary = ""
                    st.session_state.gpt_intent = ""
                    st.session_state.gpt_seed_strategy = ""
                    st.session_state.gpt_profile_usage_reason = ""
                    st.session_state.gpt_candidate_matches = []
                st.session_state.last_error = ""
            except requests.RequestException as exc:
                st.session_state.last_error = str(exc)
    else:
        query_text = st.text_area(
            "Request",
            placeholder=(
                "Хочу что-то мрачное и умное после Monster и Death Note, "
                "без сёнен-турниров"
            ),
            height=110,
        )
        controls = st.columns([0.22, 0.24, 0.24, 0.3])
        top_k = controls[0].slider("Top K", min_value=5, max_value=30, value=10, step=5)
        candidate_pool_size = controls[1].slider(
            "Local pool",
            min_value=20,
            max_value=120,
            value=60,
            step=10,
        )
        gpt_candidate_limit = controls[2].slider(
            "GPT candidates",
            min_value=0,
            max_value=40,
            value=24,
            step=4,
        )
        selected_seed_label = controls[3].selectbox(
            "Seed mode",
            list(SEED_STRATEGY_OPTIONS),
            index=0,
        )
        seed_strategy = SEED_STRATEGY_OPTIONS[selected_seed_label]
        run_button = st.button(
            "GPT rerank",
            disabled=len(query_text.strip()) < 3,
            use_container_width=True,
            type="primary",
        )

        if run_button:
            try:
                with st.spinner("Generating and reranking candidates"):
                    response = get_gpt_recommendations(
                        st.session_state.profile,
                        query=query_text,
                        top_k=top_k,
                        candidate_pool_size=candidate_pool_size,
                        gpt_candidate_limit=gpt_candidate_limit,
                        seed_strategy=seed_strategy,
                    )
                    st.session_state.recommendations = response["recommendations"]
                    st.session_state.gpt_summary = response.get("summary", "")
                    st.session_state.gpt_intent = response.get("intent", "")
                    st.session_state.gpt_seed_strategy = response.get("seed_strategy", "")
                    st.session_state.gpt_profile_usage_reason = response.get(
                        "profile_usage_reason", ""
                    )
                    st.session_state.gpt_candidate_matches = response.get(
                        "gpt_candidate_matches", []
                    )
                st.session_state.last_error = ""
            except requests.RequestException as exc:
                st.session_state.last_error = str(exc)

    if st.session_state.last_error:
        st.error(st.session_state.last_error)

    if st.session_state.recommendations:
        if st.session_state.gpt_summary:
            st.info(st.session_state.gpt_summary)
        if st.session_state.gpt_intent:
            st.caption(f"Intent: {st.session_state.gpt_intent}")
        if st.session_state.gpt_seed_strategy:
            st.caption(f"Seed strategy: {st.session_state.gpt_seed_strategy}")
        if st.session_state.gpt_profile_usage_reason:
            st.caption(f"Profile use: {st.session_state.gpt_profile_usage_reason}")
        if st.session_state.gpt_candidate_matches:
            with st.expander("GPT candidate matches", expanded=False):
                for item in st.session_state.gpt_candidate_matches:
                    st.write(f"{item['title']} · {item.get('why_candidate', '')}")
        for rank, item in enumerate(st.session_state.recommendations, start=1):
            render_recommendation_card(item, rank, selected_rank_label)
    else:
        st.info("Recommendation feed is empty.")
