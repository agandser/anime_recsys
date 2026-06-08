"""Inference pipeline used by the API."""

from __future__ import annotations

import pickle
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.data.features import build_feature_context, build_ranker_features, compact_feature_context
from src.models.als import ALSModel
from src.models.ranker import RankerModel
from src.retrieval import (
    CandidateGenerator,
    ImplicitALSRetriever,
    ItemSimilarityRetriever,
    NeuralEmbeddingRetriever,
    OnlineBERT4RecRetriever,
    OnlineMultiVAERetriever,
    PopularRetriever,
    PrecomputedScoreRetriever,
)
from src.utils.text import clean_display_text


class RecommendationPipeline:
    """Loads trained models and serves recommendations."""

    def __init__(
        self,
        artifacts_dir: str = "artifacts",
        device: str = "cpu",
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.device = device

        self.als_model: ALSModel | None = None
        self.ranker: RankerModel | None = None
        self.candidate_generator: CandidateGenerator | None = None
        self.mappings: dict | None = None
        self.anime_meta: pd.DataFrame | None = None
        self.train_df: pd.DataFrame | None = None
        self.user_items: dict[int, set[int]] = {}
        self.feature_context: dict[str, pd.DataFrame] | None = None
        self.als_item_embeddings: np.ndarray | None = None
        self.text_item_embeddings: np.ndarray | None = None
        self.online_multivae: OnlineMultiVAERetriever | None = None
        self.online_bert4rec: OnlineBERT4RecRetriever | None = None
        self.external_animerecbert: ExternalAnimeRecBERTRuntime | None = None

    def _expected_shape(self) -> tuple[int, int]:
        if self.mappings is None:
            raise RuntimeError("Mappings are not loaded")
        return int(self.mappings["n_users"]), int(self.mappings["n_anime"])

    def _check_user_item_shape(
        self,
        name: str,
        shape: tuple[int, int] | tuple[int, ...],
        *,
        check_users: bool = True,
        check_items: bool = True,
    ) -> None:
        expected_users, expected_items = self._expected_shape()
        errors = []
        if check_users and len(shape) >= 1 and int(shape[0]) != expected_users:
            errors.append(f"users={shape[0]} expected={expected_users}")
        if check_items and len(shape) >= 2 and int(shape[1]) != expected_items:
            errors.append(f"items={shape[1]} expected={expected_items}")
        if errors:
            detail = ", ".join(errors)
            raise RuntimeError(f"Incompatible artifact '{name}': {detail}")

    def _check_item_count(self, name: str, count: int) -> None:
        expected_items = self._expected_shape()[1]
        if int(count) != expected_items:
            raise RuntimeError(
                f"Incompatible artifact '{name}': items={count} expected={expected_items}"
            )

    def _check_item_item_shape(self, name: str, shape: tuple[int, int]) -> None:
        expected_items = self._expected_shape()[1]
        if int(shape[0]) != expected_items or int(shape[1]) != expected_items:
            raise RuntimeError(
                f"Incompatible artifact '{name}': shape={shape} "
                f"expected=({expected_items}, {expected_items})"
            )

    def load(self) -> None:
        """Load all models and data from artifacts."""
        p = self.artifacts_dir
        logger.info(f"Loading models from {p}...")

        with open(p / "mappings.pkl", "rb") as f:
            self.mappings = pickle.load(f)

        self.anime_meta = pd.read_parquet(p / "anime_meta.parquet")
        self.train_df = pd.read_parquet(p / "train.parquet")
        self._check_item_count("anime_meta", len(self.anime_meta))
        self.user_items = {
            int(uid): set(grp["anime_idx"].astype(int).tolist())
            for uid, grp in self.train_df.groupby("user_idx")
        }
        feature_context_path = p / "feature_context.pkl"
        if feature_context_path.exists():
            logger.info("Loading reusable ranker feature context...")
            with open(feature_context_path, "rb") as f:
                self.feature_context = pickle.load(f)
            if "user_feats" in self.feature_context:
                self._check_user_item_shape(
                    "feature_context.user_feats",
                    self.feature_context["user_feats"].shape,
                    check_items=False,
                )
            if "anime_feats" in self.feature_context:
                self._check_item_count(
                    "feature_context.anime_feats",
                    len(self.feature_context["anime_feats"]),
                )
        else:
            logger.info("Building reusable ranker feature context...")
            self.feature_context = compact_feature_context(
                build_feature_context(self.train_df, self.anime_meta)
            )

        self.als_model = ALSModel.load(str(p / "als"))
        self._check_user_item_shape("als.interaction_matrix", self.als_model.interaction_matrix.shape)
        self._check_user_item_shape("als.user_factors", self.als_model.model.user_factors.shape, check_items=False)
        self._check_item_count("als.item_factors", self.als_model.model.item_factors.shape[0])
        self.als_item_embeddings = np.vstack([
            self.als_model.get_item_embedding(item_idx)
            for item_idx in range(self.mappings["n_anime"])
        ]).astype(np.float32)
        retrieval_models = [ImplicitALSRetriever(self.als_model)]

        popular_path = p / "popular"
        if popular_path.exists():
            popular_model = PopularRetriever.load(str(popular_path))
            self._check_item_count("popular.item_scores", len(popular_model.item_scores))
            retrieval_models.append(popular_model)
        else:
            popular = PopularRetriever()
            popular.fit(self.train_df, n_items=self.mappings["n_anime"])
            retrieval_models.append(popular)

        ease_path = p / "ease"
        if ease_path.exists():
            ease_model = ItemSimilarityRetriever.load(str(ease_path), name="ease")
            self._check_user_item_shape("ease.interaction_matrix", ease_model.interaction_matrix.shape)
            self._check_item_item_shape("ease.item_similarity", ease_model.item_similarity.shape)
            retrieval_models.append(ease_model)

        for score_name in ["multivae", "bert4rec"]:
            score_path = p / score_name
            if (score_path / "score_matrix.npz").exists():
                score_model = PrecomputedScoreRetriever.load(str(score_path), name=score_name)
                self._check_user_item_shape(
                    f"{score_name}.score_matrix",
                    score_model.score_matrix.shape,
                )
                retrieval_models.append(score_model)

        multivae_online_path = p / "multivae_online"
        if (multivae_online_path / "online_multivae.npz").exists():
            self.online_multivae = OnlineMultiVAERetriever.load(str(multivae_online_path))
            self._check_item_count("multivae_online.project_to_rec_item", self.online_multivae.n_project_items)

        bert4rec_online_path = p / "bert4rec_online"
        if (bert4rec_online_path / "online_bert4rec.npz").exists():
            self.online_bert4rec = OnlineBERT4RecRetriever.load(str(bert4rec_online_path))
            self._check_item_count("bert4rec_online.project_to_rec_item", self.online_bert4rec.n_project_items)

        external_bert_path = p / "external_animerecbert"
        if (
            (external_bert_path / "pretrained_bert.pth").exists()
            and (external_bert_path / "dataset.pkl").exists()
        ):
            try:
                anime_id_by_idx = (
                    self.anime_meta.sort_values("anime_idx")["anime_id"]
                    .to_numpy(dtype=np.int64)
                )
                self.external_animerecbert = ExternalAnimeRecBERTRuntime.load(
                    external_bert_path,
                    anime_id_by_idx=anime_id_by_idx,
                    device=self.device,
                )
                logger.info("External AnimeRecBERT loaded for online demo ranking")
            except Exception as exc:  # pragma: no cover - optional demo artifact
                logger.warning(f"External AnimeRecBERT is unavailable: {exc}")

        for neural_name in ["content"]:
            neural_path = p / neural_name
            if neural_path.exists():
                neural_model = NeuralEmbeddingRetriever.load(str(neural_path), name=neural_name)
                self._check_user_item_shape(
                    f"{neural_name}.user_embeddings",
                    neural_model.user_embeddings.shape,
                    check_items=False,
                )
                self._check_item_count(
                    f"{neural_name}.item_embeddings",
                    neural_model.item_embeddings.shape[0],
                )
                retrieval_models.append(neural_model)

        self.candidate_generator = CandidateGenerator(retrieval_models)
        self.ranker = RankerModel.load(str(p / "ranker"))
        text_semantic_path = p / "text_semantic" / "semantic_embeddings.npz"
        if text_semantic_path.exists():
            text_data = np.load(text_semantic_path)
            self.text_item_embeddings = text_data["item_embeddings"].astype(np.float32)
            self._check_item_count("text_semantic.item_embeddings", self.text_item_embeddings.shape[0])

        logger.info("All models loaded successfully")

    def _get_user_seen(self, user_idx: int) -> set[int]:
        if self.train_df is None:
            return set()
        return self.user_items.get(user_idx, set())

    def _format_results(self, ranked_df: pd.DataFrame, top_k: int) -> list[dict]:
        if self.mappings is None or self.anime_meta is None:
            raise RuntimeError("Pipeline not loaded. Call load() first.")

        idx2anime = self.mappings["idx2anime"]
        anime_names = dict(zip(self.anime_meta["anime_idx"], self.anime_meta["name"]))
        anime_genres = dict(zip(self.anime_meta["anime_idx"], self.anime_meta["genre"]))
        adult_anime_idx = set(
            self.anime_meta.loc[
                self.anime_meta["genre"].fillna("").str.contains("Hentai", case=False),
                "anime_idx",
            ].astype(int)
        )

        results = []
        public_ranked_df = ranked_df.loc[~ranked_df["anime_idx"].isin(adult_anime_idx)]
        for _, row in public_ranked_df.nlargest(top_k, "rank_score").iterrows():
            aidx = int(row["anime_idx"])
            results.append({
                "anime_id": int(idx2anime.get(aidx, aidx)),
                "anime_idx": aidx,
                "title": clean_display_text(anime_names.get(aidx, f"Anime_{aidx}")),
                "genres": clean_display_text(anime_genres.get(aidx, "")),
                "score": round(float(row["rank_score"]), 4),
                "rank_by": str(row.get("rank_by", "catboost")),
                "reason": row.get("reason"),
            })
        return results

    def recommend_for_user(
        self,
        user_idx: int,
        top_k: int = 10,
        top_k_retrieval: int = 300,
    ) -> list[dict]:
        """Get recommendations for an existing user (by internal index).

        Returns list of dicts with anime_id, title, score.
        """
        if any(m is None for m in [self.candidate_generator, self.ranker, self.mappings]):
            raise RuntimeError("Pipeline not loaded. Call load() first.")

        seen = self._get_user_seen(user_idx)

        candidates_df = self.candidate_generator.recommend(
            user_idx=user_idx,
            top_k_per_model=top_k_retrieval,
            exclude_items=seen,
        )
        if candidates_df.empty:
            return []

        retrieval_scores = self.candidate_generator.score_candidates(candidates_df)

        features_df = build_ranker_features(
            candidates_df=candidates_df,
            train_df=self.train_df,
            anime_meta=self.anime_meta,
            retrieval_scores=retrieval_scores,
            feature_context=self.feature_context,
        )

        features_df["rank_score"] = self.ranker.predict(features_df)
        return self._format_results(features_df, top_k=top_k)

    def recommend_for_ratings(
        self,
        ratings: list[dict],
        top_k: int = 10,
        rank_by: str = "catboost",
    ) -> list[dict]:
        """Get recommendations from a small anonymous rating profile.

        Parameters
        ----------
        ratings : list of {"anime_id": int, "score": float}

        The anonymous profile is represented directly from the rated items.
        Signals that can be recomputed from item vectors are used online; models
        exported only as per-user score matrices are intentionally skipped.
        """
        if any(m is None for m in [self.als_model, self.ranker, self.mappings, self.train_df]):
            raise RuntimeError("Pipeline not loaded. Call load() first.")

        rank_by = _normalize_rank_by(rank_by)
        candidate_bundle = self._build_anonymous_candidate_features(ratings, top_k=top_k)
        if candidate_bundle is None:
            return []

        features_df = self._apply_ranking_signal(
            features_df=candidate_bundle["features_df"],
            base_rank_scores=candidate_bundle["base_rank_scores"],
            family_boosts=candidate_bundle["family_boosts"],
            rank_by=rank_by,
            available_score_columns=candidate_bundle.get("available_score_columns"),
        )
        return self._format_results(features_df, top_k=top_k)

    def build_gpt_rerank_context(
        self,
        query: str,
        ratings: list[dict],
        candidate_pool_size: int = 60,
        fallback_rank_by: str = "catboost",
        seed_plan: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a compact, explainable candidate context for an LLM reranker."""
        if self.mappings is None or self.anime_meta is None:
            raise RuntimeError("Pipeline not loaded. Call load() first.")

        fallback_rank_by = _normalize_rank_by(fallback_rank_by)
        matched_seeds = self.match_query_titles(query, limit=6)
        effective_ratings, seed_strategy = self._select_gpt_seed_ratings(
            ratings=ratings,
            matched_seeds=matched_seeds,
            seed_plan=seed_plan,
        )

        profile = self._format_profile(effective_ratings)
        if effective_ratings:
            bundle = self._build_anonymous_candidate_features(
                effective_ratings,
                top_k=max(candidate_pool_size, 20),
                candidate_count=max(candidate_pool_size * 5, 300),
            )
            if bundle is not None:
                features_df = self._apply_ranking_signal(
                    features_df=bundle["features_df"],
                    base_rank_scores=bundle["base_rank_scores"],
                    family_boosts=bundle["family_boosts"],
                    rank_by=fallback_rank_by,
                    available_score_columns=bundle.get("available_score_columns"),
                )
                candidates = self._format_gpt_candidates(
                    features_df,
                    top_k=candidate_pool_size,
                    rank_by=fallback_rank_by,
                    available_score_columns=bundle.get("available_score_columns"),
                )
                return {
                    "query": query,
                    "profile": profile,
                    "matched_seeds": matched_seeds,
                    "seed_strategy": seed_strategy,
                    "available_profile": self._format_profile(ratings),
                    "candidate_source": "personalized_retrieval_union",
                    "fallback_rank_by": fallback_rank_by,
                    "model_guide": _candidate_model_guide(),
                    "candidates": candidates,
                }

        return {
            "query": query,
            "profile": profile,
            "matched_seeds": matched_seeds,
            "seed_strategy": seed_strategy,
            "available_profile": self._format_profile(ratings),
            "candidate_source": "global_popular_catalog",
            "fallback_rank_by": "popular",
            "model_guide": _candidate_model_guide(),
            "candidates": self._format_global_gpt_candidates(candidate_pool_size),
        }

    def build_gpt_planning_context(
        self,
        query: str,
        ratings: list[dict],
    ) -> dict[str, Any]:
        """Build lightweight context for GPT to choose seed strategy before retrieval."""
        if self.mappings is None or self.anime_meta is None:
            raise RuntimeError("Pipeline not loaded. Call load() first.")
        matched_seeds = self.match_query_titles(query, limit=8)
        return {
            "query": query,
            "profile": self._format_profile(ratings),
            "matched_seeds": matched_seeds,
            "model_guide": _candidate_model_guide(),
            "seed_strategy_guide": _seed_strategy_guide(),
        }

    def format_gpt_reranked_results(
        self,
        candidates: list[dict[str, Any]],
        selected: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict]:
        """Map LLM-selected candidate ids back to API recommendation rows."""
        by_id = {int(c["anime_id"]): c for c in candidates}
        rows = []
        seen_ids = set()
        for item in selected:
            try:
                anime_id = int(item["anime_id"])
            except (KeyError, TypeError, ValueError):
                continue
            candidate = by_id.get(anime_id)
            if candidate is None or anime_id in seen_ids:
                continue
            seen_ids.add(anime_id)
            rows.append({
                "anime_id": anime_id,
                "anime_idx": candidate["anime_idx"],
                "title": candidate["title"],
                "genres": candidate.get("genres", ""),
                "score": float(item.get("score", candidate.get("score", 0.0))),
                "rank_by": "gpt_rerank",
                "reason": clean_display_text(str(item.get("reason", "")))[:500],
            })
            if len(rows) >= top_k:
                break

        if len(rows) < top_k:
            for candidate in candidates:
                anime_id = int(candidate["anime_id"])
                if anime_id in seen_ids:
                    continue
                rows.append({
                    "anime_id": anime_id,
                    "anime_idx": candidate["anime_idx"],
                    "title": candidate["title"],
                    "genres": candidate.get("genres", ""),
                    "score": float(candidate.get("score", 0.0)),
                    "rank_by": "gpt_rerank",
                    "reason": "Fallback from the strongest candidate baseline.",
                })
                if len(rows) >= top_k:
                    break
        return rows

    def merge_gpt_candidates(
        self,
        context: dict[str, Any],
        proposed_candidates: list[dict[str, Any]],
        limit: int = 24,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Match GPT-proposed titles into the catalog and merge them into candidates."""
        matched = self.match_gpt_candidates(proposed_candidates, limit=limit)
        if not matched:
            return context, []

        merged_context = dict(context)
        candidates = [dict(candidate) for candidate in context.get("candidates", [])]
        by_id = {int(candidate["anime_id"]): candidate for candidate in candidates}

        for rank, match in enumerate(matched, start=1):
            anime_id = int(match["anime_id"])
            signal = {"gpt_candidate": rank}
            if anime_id in by_id:
                by_id[anime_id].setdefault("signal_ranks", {}).update(signal)
                sources = set(by_id[anime_id].get("candidate_sources", ["local_models"]))
                sources.add("gpt_candidate")
                by_id[anime_id]["candidate_sources"] = sorted(sources)
                if match.get("why_candidate"):
                    by_id[anime_id]["gpt_candidate_reason"] = match["why_candidate"]
            else:
                item = {
                    "anime_id": anime_id,
                    "anime_idx": match["anime_idx"],
                    "title": match["title"],
                    "genres": match.get("genres", ""),
                    "type": match.get("type", ""),
                    "episodes": match.get("episodes", 0),
                    "year": match.get("year", 0),
                    "catalog_score": match.get("catalog_score", 0.0),
                    "score": 0.0,
                    "baseline_rank_by": "gpt_candidate",
                    "signal_ranks": signal,
                    "candidate_sources": ["gpt_candidate"],
                    "gpt_candidate_reason": match.get("why_candidate", ""),
                }
                candidates.append(item)
                by_id[anime_id] = item

        merged_context["candidates"] = candidates
        merged_context["gpt_candidate_matches"] = matched
        merged_context["candidate_source"] = (
            f"{context.get('candidate_source', 'local_models')}+gpt_candidate"
        )
        return merged_context, matched

    def match_gpt_candidates(
        self,
        proposed_candidates: list[dict[str, Any]],
        limit: int = 24,
    ) -> list[dict[str, Any]]:
        """Resolve GPT-proposed title strings to the trained catalog."""
        if self.mappings is None or self.anime_meta is None:
            return []

        anime2idx = self.mappings["anime2idx"]
        idx2anime = self.mappings["idx2anime"]
        meta = self.anime_meta.set_index("anime_idx")
        catalog = self._catalog_match_rows()
        matched = []
        seen_ids = set()

        for candidate in proposed_candidates:
            anime_id = candidate.get("anime_id")
            title = str(candidate.get("title", "")).strip()
            title_match = _best_catalog_title_match(title, catalog)
            id_match = None
            if isinstance(anime_id, int) and anime_id in anime2idx:
                anime_idx = int(anime2idx[anime_id])
                if anime_idx in meta.index:
                    row = meta.loc[anime_idx]
                    id_match = {
                        "anime_id": int(anime_id),
                        "anime_idx": anime_idx,
                        "title": clean_display_text(row.get("name", f"Anime_{anime_idx}")),
                        "genres": clean_display_text(row.get("genre", "")),
                        "type": clean_display_text(row.get("type", "")),
                        "episodes": _safe_int(row.get("episodes", 0)),
                        "year": _safe_int(row.get("aired_from_year", 0)),
                        "catalog_score": round(_safe_float(row.get("rating", 0)), 2),
                    }

            if title_match is not None and id_match is not None:
                match_row = id_match if _title_agrees(title, id_match["title"]) else title_match
            else:
                match_row = title_match or id_match

            if match_row is None:
                continue
            if int(match_row["anime_id"]) in seen_ids:
                continue
            seen_ids.add(int(match_row["anime_id"]))
            match_row = dict(match_row)
            match_row["anime_id"] = int(
                idx2anime.get(match_row["anime_idx"], match_row["anime_id"])
            )
            match_row["why_candidate"] = clean_display_text(
                str(candidate.get("why_candidate", ""))
            )[:300]
            matched.append(match_row)
            if len(matched) >= limit:
                break
        return matched

    def match_query_titles(self, query: str, limit: int = 6) -> list[dict[str, Any]]:
        """Find catalog titles explicitly mentioned in a free-form query."""
        if self.anime_meta is None:
            return []
        query_norm = _normalize_title_for_match(query)
        if len(query_norm) < 3:
            return []

        matches = []
        cols = ["anime_id", "anime_idx", "name", "genre", "type"]
        for _, row in self.anime_meta[cols].iterrows():
            title = clean_display_text(row["name"])
            title_norm = _normalize_title_for_match(title)
            if len(title_norm) < 4:
                continue
            title_key = _franchise_key(title)
            title_key_norm = _normalize_title_for_match(title_key)
            if title_norm in query_norm or (
                len(title_key_norm) >= 4 and title_key_norm in query_norm
            ):
                matches.append({
                    "anime_id": int(row["anime_id"]),
                    "anime_idx": int(row["anime_idx"]),
                    "title": title,
                    "genres": clean_display_text(row.get("genre", "")),
                    "type": clean_display_text(row.get("type", "")),
                })
        matches.sort(key=lambda item: len(item["title"]), reverse=True)
        return matches[:limit]

    def _select_gpt_seed_ratings(
        self,
        ratings: list[dict],
        matched_seeds: list[dict[str, Any]],
        seed_plan: dict[str, Any] | None,
    ) -> tuple[list[dict], str]:
        profile_ratings = list(ratings)
        prompt_ratings = [
            {"anime_id": int(seed["anime_id"]), "score": 9.0}
            for seed in matched_seeds[:6]
        ]
        plan = seed_plan or {}
        strategy = _normalize_seed_strategy(str(plan.get("seed_strategy", "auto")))
        strategy_source = (
            "manual_override" if plan.get("seed_strategy_override") else "selected_by_gpt"
        )
        selected_ids = _extract_selected_seed_ids(plan)

        id_to_rating: dict[int, dict[str, float | int]] = {}
        for rating in profile_ratings:
            id_to_rating[int(rating["anime_id"])] = {
                "anime_id": int(rating["anime_id"]),
                "score": float(rating["score"]),
            }
        for rating in prompt_ratings:
            id_to_rating.setdefault(
                int(rating["anime_id"]),
                {"anime_id": int(rating["anime_id"]), "score": float(rating["score"])},
            )

        if selected_ids:
            selected = [
                dict(id_to_rating[anime_id])
                for anime_id in selected_ids
                if anime_id in id_to_rating
            ]
            if selected:
                return selected, f"{strategy}:{strategy_source}"

        if strategy == "prompt_titles_only":
            return prompt_ratings, strategy
        if strategy == "profile_only":
            return profile_ratings, strategy
        if strategy == "profile_and_prompt":
            merged: dict[int, dict] = {}
            for rating in profile_ratings + prompt_ratings:
                merged[int(rating["anime_id"])] = dict(rating)
            return list(merged.values()), strategy
        if strategy == "gpt_candidates_only":
            return [], strategy

        if prompt_ratings and not profile_ratings:
            return prompt_ratings, "auto:prompt_titles_only"
        if profile_ratings and prompt_ratings:
            merged = {int(r["anime_id"]): dict(r) for r in profile_ratings}
            for rating in prompt_ratings:
                merged.setdefault(int(rating["anime_id"]), dict(rating))
            return list(merged.values()), "auto:profile_and_prompt"
        return profile_ratings, "auto:profile_only"

    def _build_anonymous_candidate_features(
        self,
        ratings: list[dict],
        top_k: int,
        candidate_count: int | None = None,
        serving_user_idx: int = -1,
        extra_candidate_items: set[int] | None = None,
    ) -> dict[str, Any] | None:
        if any(m is None for m in [self.als_model, self.ranker, self.mappings, self.train_df]):
            raise RuntimeError("Pipeline not loaded. Call load() first.")
        if self.als_item_embeddings is None:
            raise RuntimeError("ALS item embeddings are not loaded")

        anime2idx = self.mappings["anime2idx"]

        valid_ratings = []
        for r in ratings:
            aid = r["anime_id"]
            if aid in anime2idx:
                valid_ratings.append({"anime_idx": anime2idx[aid], "score": r["score"]})

        if not valid_ratings:
            return None

        rated_set = {int(vr["anime_idx"]) for vr in valid_ratings}
        profile_items = np.array([r["anime_idx"] for r in valid_ratings], dtype=np.int64)
        raw_profile_scores = np.array([r["score"] for r in valid_ratings], dtype=np.float32)
        profile_weights = raw_profile_scores - 5.0
        positive_mask = profile_weights > 0
        negative_mask = profile_weights < 0
        positive_profile_items = profile_items[positive_mask]
        positive_profile_weights = profile_weights[positive_mask]
        negative_profile_items = profile_items[negative_mask]
        negative_profile_weights = -profile_weights[negative_mask]

        profile_scores, profile_pos_scores, profile_neg_scores = _signed_embedding_scores(
            self.als_item_embeddings,
            positive_profile_items,
            positive_profile_weights,
            negative_profile_items,
            negative_profile_weights,
        )
        profile_scores[list(rated_set)] = -np.inf
        profile_pos_scores[list(rated_set)] = -np.inf
        profile_neg_scores[list(rated_set)] = -np.inf

        text_scores = None
        text_pos_scores = None
        text_neg_scores = None
        if self.text_item_embeddings is not None:
            text_scores, text_pos_scores, text_neg_scores = _signed_embedding_scores(
                self.text_item_embeddings,
                positive_profile_items,
                positive_profile_weights,
                negative_profile_items,
                negative_profile_weights,
            )
            text_scores[list(rated_set)] = -np.inf
            text_pos_scores[list(rated_set)] = -np.inf
            text_neg_scores[list(rated_set)] = -np.inf

        if candidate_count is None:
            candidate_count = max(top_k * 30, 300)
        candidate_count = min(candidate_count, self.mappings["n_anime"])
        candidate_items = set(np.argsort(profile_scores)[::-1][:candidate_count].astype(int))
        if text_scores is not None:
            candidate_items.update(np.argsort(text_scores)[::-1][:candidate_count].astype(int))

        multivae_scores = None
        if self.online_multivae is not None and len(positive_profile_items) > 0:
            multivae_scores = self.online_multivae.score_profile(
                profile_items=positive_profile_items,
                profile_weights=positive_profile_weights,
                rated_set=rated_set,
            )
            candidate_items.update(np.argsort(multivae_scores)[::-1][:candidate_count].astype(int))

        bert4rec_scores = None
        bert4rec_pos_scores = None
        bert4rec_neg_scores = None
        if self.online_bert4rec is not None:
            bert4rec_pos_scores = self.online_bert4rec.score_profile(
                profile_items=positive_profile_items,
                profile_weights=positive_profile_weights,
                rated_set=rated_set,
            )
            bert4rec_neg_scores = self.online_bert4rec.score_profile(
                profile_items=negative_profile_items,
                profile_weights=negative_profile_weights,
                rated_set=rated_set,
            )
            bert4rec_scores = _combine_pos_neg_scores(bert4rec_pos_scores, bert4rec_neg_scores)
            bert4rec_scores[list(rated_set)] = -np.inf
            candidate_items.update(np.argsort(bert4rec_scores)[::-1][:candidate_count].astype(int))

        external_animerecbert_scores = None
        if self.external_animerecbert is not None:
            external_animerecbert_scores = self.external_animerecbert.score_profile(
                profile_items=positive_profile_items,
                rated_set=rated_set,
            )
            candidate_items.update(
                np.argsort(external_animerecbert_scores)[::-1][:candidate_count].astype(int)
            )

        liked_set = {int(item_idx) for item_idx in positive_profile_items}
        family_boosts = self._find_family_boosts(liked_set)
        if family_boosts:
            candidate_items.update(family_boosts)

        direct_model_scores: dict[str, np.ndarray] = {}
        direct_model_pos_scores: dict[str, np.ndarray] = {}
        direct_model_neg_scores: dict[str, np.ndarray] = {}
        if self.candidate_generator is not None:
            for model in self.candidate_generator.models:
                if model.name in {"als", "multivae", "bert4rec"}:
                    continue
                pos_scores = _score_anonymous_model(
                    model,
                    positive_profile_items,
                    positive_profile_weights,
                    rated_set,
                )
                neg_scores = _score_anonymous_model(
                    model,
                    negative_profile_items,
                    negative_profile_weights,
                    rated_set,
                )
                scores = _combine_pos_neg_scores(pos_scores, neg_scores)
                if scores is None:
                    continue
                direct_model_scores[model.name] = scores
                if pos_scores is not None:
                    direct_model_pos_scores[model.name] = pos_scores
                if neg_scores is not None:
                    direct_model_neg_scores[model.name] = neg_scores
                ids = np.argsort(scores)[::-1][:candidate_count]
                candidate_items.update(int(item_idx) for item_idx in ids)

        if extra_candidate_items:
            candidate_items.update(int(item_idx) for item_idx in extra_candidate_items)

        candidate_items = np.array(sorted(candidate_items - rated_set), dtype=np.int64)
        candidates_df = pd.DataFrame({
            "user_idx": [serving_user_idx] * len(candidate_items),
            "anime_idx": candidate_items.astype(int),
        })

        retrieval_scores = {
            "als_score": profile_scores[candidate_items],
            "als_pos_score": profile_pos_scores[candidate_items],
            "als_neg_score": profile_neg_scores[candidate_items],
        }
        if text_scores is not None:
            retrieval_scores["text_description_score"] = text_scores[candidate_items]
            retrieval_scores["text_description_pos_score"] = text_pos_scores[candidate_items]
            retrieval_scores["text_description_neg_score"] = text_neg_scores[candidate_items]
        if multivae_scores is not None:
            retrieval_scores["multivae_score"] = multivae_scores[candidate_items]
        if bert4rec_scores is not None:
            retrieval_scores["bert4rec_score"] = bert4rec_scores[candidate_items]
            retrieval_scores["bert4rec_pos_score"] = bert4rec_pos_scores[candidate_items]
            retrieval_scores["bert4rec_neg_score"] = bert4rec_neg_scores[candidate_items]
        if external_animerecbert_scores is not None:
            retrieval_scores["external_animerecbert_score"] = external_animerecbert_scores[
                candidate_items
            ]
        for model_name, scores in direct_model_scores.items():
            if model_name == "multivae" and multivae_scores is not None:
                continue
            if model_name == "bert4rec" and bert4rec_scores is not None:
                continue
            retrieval_scores[f"{model_name}_score"] = scores[candidate_items]
            if model_name in direct_model_pos_scores:
                retrieval_scores[f"{model_name}_pos_score"] = direct_model_pos_scores[model_name][
                    candidate_items
                ]
            if model_name in direct_model_neg_scores:
                retrieval_scores[f"{model_name}_neg_score"] = direct_model_neg_scores[model_name][
                    candidate_items
                ]
        available_score_columns = set(retrieval_scores)

        features_df = build_ranker_features(
            candidates_df=candidates_df,
            train_df=self.train_df,
            anime_meta=self.anime_meta,
            retrieval_scores=retrieval_scores,
            text_semantic_embeddings_path=None,
            feature_context=self.feature_context,
        )
        missing_feature_names = [
            feature_name
            for feature_name in self.ranker.feature_columns
            if feature_name not in features_df.columns
        ]
        if missing_feature_names:
            features_df = pd.concat(
                [
                    features_df,
                    pd.DataFrame(0.0, index=features_df.index, columns=missing_feature_names),
                ],
                axis=1,
                copy=False,
            )
        base_rank_scores = self.ranker.predict(features_df)
        return {
            "features_df": features_df,
            "base_rank_scores": base_rank_scores,
            "family_boosts": family_boosts,
            "rated_set": rated_set,
            "available_score_columns": available_score_columns,
        }

    def _apply_ranking_signal(
        self,
        features_df: pd.DataFrame,
        base_rank_scores: np.ndarray,
        family_boosts: dict[int, float],
        rank_by: str,
        available_score_columns: set[str] | None = None,
    ) -> pd.DataFrame:
        features_df = features_df.copy()
        score_column = _rank_by_to_score_column(rank_by)
        if rank_by == "catboost":
            features_df["rank_score"] = base_rank_scores
        elif score_column in features_df and (
            available_score_columns is None or score_column in available_score_columns
        ):
            features_df["rank_score"] = features_df[score_column].to_numpy(dtype=np.float32)
        else:
            raise ValueError(
                f"Ranking signal '{rank_by}' is not available for this candidate pool. "
                "For anonymous profiles, use catboost, als, ease, content, "
                "text_description, popular, bert4rec, external_animerecbert, "
                "or multivae when their "
                "online inference artifacts are available."
            )

        if family_boosts:
            adjustments = features_df["anime_idx"].map(family_boosts).fillna(0.0).astype(float)
            if rank_by == "catboost":
                features_df["rank_score"] += adjustments
            strong_continuation = adjustments >= 1.25
            if rank_by == "catboost" and strong_continuation.any():
                continuation_floor = float(np.max(base_rank_scores)) + 0.25
                features_df.loc[strong_continuation, "rank_score"] = np.maximum(
                    features_df.loc[strong_continuation, "rank_score"],
                    continuation_floor,
                )

        features_df["rank_by"] = rank_by
        return features_df

    def _format_profile(self, ratings: list[dict]) -> list[dict[str, Any]]:
        if self.mappings is None or self.anime_meta is None:
            return []
        anime2idx = self.mappings["anime2idx"]
        meta = self.anime_meta.set_index("anime_idx")
        profile = []
        for rating in ratings:
            anime_id = int(rating["anime_id"])
            anime_idx = anime2idx.get(anime_id)
            if anime_idx is None or anime_idx not in meta.index:
                continue
            row = meta.loc[anime_idx]
            profile.append({
                "anime_id": anime_id,
                "title": clean_display_text(row.get("name", f"Anime_{anime_idx}")),
                "genres": clean_display_text(row.get("genre", "")),
                "type": clean_display_text(row.get("type", "")),
                "score": float(rating["score"]),
            })
        return profile

    def _format_gpt_candidates(
        self,
        features_df: pd.DataFrame,
        top_k: int,
        rank_by: str,
        available_score_columns: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        if self.mappings is None or self.anime_meta is None:
            raise RuntimeError("Pipeline not loaded. Call load() first.")

        idx2anime = self.mappings["idx2anime"]
        meta = self.anime_meta.set_index("anime_idx")
        adult_idx = set(
            self.anime_meta.loc[
                self.anime_meta["genre"].fillna("").str.contains("Hentai", case=False),
                "anime_idx",
            ].astype(int)
        )

        public_df = features_df.loc[~features_df["anime_idx"].isin(adult_idx)].copy()
        if public_df.empty:
            return []

        score_cols = [c for c in public_df.columns if c.endswith("_score")]
        if available_score_columns is not None:
            score_cols = [c for c in score_cols if c in available_score_columns]
        score_cols.append("rank_score")
        score_cols = sorted(set(c for c in score_cols if c in public_df.columns))
        rank_maps = {
            col: public_df[col].rank(method="min", ascending=False).astype(int)
            for col in score_cols
        }

        rows = []
        for _, row in public_df.nlargest(top_k, "rank_score").iterrows():
            anime_idx = int(row["anime_idx"])
            meta_row = meta.loc[anime_idx] if anime_idx in meta.index else {}
            signal_ranks = {}
            for col in score_cols:
                name = "catboost" if col == "rank_score" and rank_by == "catboost" else col
                name = name.removesuffix("_score")
                signal_ranks[name] = int(rank_maps[col].loc[row.name])

            rows.append({
                "anime_id": int(idx2anime.get(anime_idx, anime_idx)),
                "anime_idx": anime_idx,
                "title": clean_display_text(meta_row.get("name", f"Anime_{anime_idx}")),
                "genres": clean_display_text(meta_row.get("genre", "")),
                "type": clean_display_text(meta_row.get("type", "")),
                "episodes": _safe_int(meta_row.get("episodes", 0)),
                "year": _safe_int(meta_row.get("aired_from_year", 0)),
                "catalog_score": round(_safe_float(meta_row.get("rating", 0)), 2),
                "score": round(float(row["rank_score"]), 4),
                "baseline_rank_by": rank_by,
                "signal_ranks": signal_ranks,
                "candidate_sources": ["local_models"],
            })
        return rows

    def _format_global_gpt_candidates(self, top_k: int) -> list[dict[str, Any]]:
        if self.anime_meta is None or self.mappings is None:
            return []
        idx2anime = self.mappings["idx2anime"]
        df = self.anime_meta.copy()
        df = df.loc[~df["genre"].fillna("").str.contains("Hentai", case=False)]
        if "members" in df.columns:
            df["_global_score"] = np.log1p(pd.to_numeric(df["members"], errors="coerce").fillna(0))
        elif "rating" in df.columns:
            df["_global_score"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0)
        else:
            df["_global_score"] = 0.0
        rows = []
        for rank, (_, row) in enumerate(df.nlargest(top_k, "_global_score").iterrows(), start=1):
            anime_idx = int(row["anime_idx"])
            rows.append({
                "anime_id": int(idx2anime.get(anime_idx, anime_idx)),
                "anime_idx": anime_idx,
                "title": clean_display_text(row.get("name", f"Anime_{anime_idx}")),
                "genres": clean_display_text(row.get("genre", "")),
                "type": clean_display_text(row.get("type", "")),
                "episodes": _safe_int(row.get("episodes", 0)),
                "year": _safe_int(row.get("aired_from_year", 0)),
                "catalog_score": round(_safe_float(row.get("rating", 0)), 2),
                "score": round(float(row["_global_score"]), 4),
                "baseline_rank_by": "popular",
                "signal_ranks": {"popular": rank},
                "candidate_sources": ["global_popular"],
            })
        return rows

    def _catalog_match_rows(self) -> list[dict[str, Any]]:
        if self.anime_meta is None or self.mappings is None:
            return []
        idx2anime = self.mappings["idx2anime"]
        rows = []
        public_meta = self.anime_meta.loc[
            ~self.anime_meta["genre"].fillna("").str.contains("Hentai", case=False)
        ]
        for _, row in public_meta.iterrows():
            anime_idx = int(row["anime_idx"])
            title = clean_display_text(row.get("name", f"Anime_{anime_idx}"))
            rows.append({
                "anime_id": int(idx2anime.get(anime_idx, anime_idx)),
                "anime_idx": anime_idx,
                "title": title,
                "title_norm": _normalize_title_for_match(title),
                "franchise_norm": _normalize_title_for_match(_franchise_key(title)),
                "genres": clean_display_text(row.get("genre", "")),
                "type": clean_display_text(row.get("type", "")),
                "episodes": _safe_int(row.get("episodes", 0)),
                "year": _safe_int(row.get("aired_from_year", 0)),
                "catalog_score": round(_safe_float(row.get("rating", 0)), 2),
            })
        return rows

    def _find_family_boosts(self, rated_set: set[int]) -> dict[int, float]:
        if self.anime_meta is None:
            return {}
        names = dict(zip(self.anime_meta["anime_idx"], self.anime_meta["name"]))
        rated_keys = [
            _franchise_key(names[item_idx])
            for item_idx in rated_set
            if item_idx in names
        ]
        keys = {key for key in rated_keys if len(key) >= 4}
        if not keys:
            return {}

        key_counts = {key: rated_keys.count(key) for key in keys}
        family_boosts = {}
        meta_cols = ["anime_idx", "name"]
        if "type" in self.anime_meta.columns:
            meta_cols.append("type")
        for _, row in self.anime_meta[meta_cols].iterrows():
            title = str(row["name"])
            title_key = _franchise_key(title)
            title_lower = title.lower()
            matching_keys = [
                key for key in keys if title_key == key or title_lower.startswith(f"{key} ")
            ]
            if matching_keys:
                item_idx = int(row["anime_idx"])
                if item_idx not in rated_set:
                    strongest_key = max(matching_keys, key=lambda key: key_counts[key])
                    type_name = str(row.get("type", "")).upper()
                    type_boost = 0.95 if type_name in {"TV", "ONA"} else 0.65
                    multi_part_boost = 0.15 * min(key_counts[strongest_key], 3)
                    family_boosts[item_idx] = type_boost + multi_part_boost
        return family_boosts


def _franchise_key(title: str) -> str:
    value = title.lower()
    value = value.split(":", 1)[0]
    value = re.sub(r"\b(final )?season\s+\d+\b.*$", "", value)
    value = re.sub(r"\bpart\s+\d+\b.*$", "", value)
    value = re.sub(r"\b[ivxlcdm]{1,5}\b$", "", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip(" -")


def _weighted_profile_scores(
    item_embeddings: np.ndarray,
    profile_items: np.ndarray,
    profile_weights: np.ndarray,
) -> np.ndarray:
    norm = float(np.sum(np.abs(profile_weights)))
    if norm <= 1e-8:
        return np.zeros(item_embeddings.shape[0], dtype=np.float32)
    profile_vector = (
        item_embeddings[profile_items] * profile_weights[:, None]
    ).sum(axis=0) / norm
    norm = np.linalg.norm(profile_vector)
    if norm > 0:
        profile_vector = profile_vector / norm
    return (item_embeddings @ profile_vector).astype(np.float32)


def _signed_embedding_scores(
    item_embeddings: np.ndarray,
    positive_items: np.ndarray,
    positive_weights: np.ndarray,
    negative_items: np.ndarray,
    negative_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos_scores = _weighted_profile_scores(item_embeddings, positive_items, positive_weights)
    neg_scores = _weighted_profile_scores(item_embeddings, negative_items, negative_weights)
    return (pos_scores - neg_scores).astype(np.float32), pos_scores, neg_scores


def _combine_pos_neg_scores(
    positive_scores: np.ndarray | None,
    negative_scores: np.ndarray | None,
) -> np.ndarray | None:
    def finite(scores: np.ndarray) -> np.ndarray:
        clean = scores.astype(np.float32, copy=True)
        clean[~np.isfinite(clean)] = 0.0
        return clean

    if positive_scores is None and negative_scores is None:
        return None
    if positive_scores is None:
        return -finite(negative_scores)
    if negative_scores is None:
        return finite(positive_scores)
    return (finite(positive_scores) - finite(negative_scores)).astype(np.float32)


def _score_anonymous_model(
    model: Any,
    profile_items: np.ndarray,
    profile_weights: np.ndarray,
    rated_set: set[int],
) -> np.ndarray | None:
    """Score an anonymous profile only for models that support item-direct scoring."""
    if len(profile_items) == 0:
        return None
    if isinstance(model, PopularRetriever):
        if model.item_scores is None:
            return None
        scores = model.item_scores.copy().astype(np.float32)
    elif isinstance(model, ItemSimilarityRetriever):
        profile_vector = np.zeros(model.item_similarity.shape[0], dtype=np.float32)
        profile_vector[profile_items] = profile_weights
        scores = (profile_vector @ model.item_similarity).astype(np.float32)
    elif isinstance(model, NeuralEmbeddingRetriever):
        scores = _weighted_profile_scores(
            model.item_embeddings,
            profile_items,
            profile_weights,
        )
    else:
        return None

    if rated_set:
        valid_seen = [item_idx for item_idx in rated_set if 0 <= item_idx < len(scores)]
        scores[valid_seen] = -np.inf
    return scores


class ExternalAnimeRecBERTRuntime:
    """Small online wrapper around MRamazan/AnimeRecBERT-Hybrid checkpoint."""

    def __init__(
        self,
        model: Any,
        external_smap: dict[int, int],
        mask_token: int,
        anime_id_by_idx: np.ndarray,
        device: Any,
        max_len: int = 128,
    ) -> None:
        self.model = model
        self.external_smap = external_smap
        self.mask_token = int(mask_token)
        self.anime_id_by_idx = anime_id_by_idx.astype(np.int64)
        self.device = device
        self.max_len = int(max_len)

        self.token_by_anime_idx = np.array(
            [
                int(self.external_smap.get(int(anime_id), 0))
                for anime_id in self.anime_id_by_idx
            ],
            dtype=np.int64,
        )

    @classmethod
    def load(
        cls,
        path: Path,
        anime_id_by_idx: np.ndarray,
        device: str = "cpu",
    ) -> "ExternalAnimeRecBERTRuntime":
        import torch

        from scripts.evaluate_external_animerecbert import load_external_model

        with (path / "dataset.pkl").open("rb") as f:
            external_dataset = pickle.load(f)

        torch_device = torch.device(
            "cuda"
            if str(device).lower().startswith("cuda") and torch.cuda.is_available()
            else "cpu"
        )
        model, state = load_external_model(path / "pretrained_bert.pth", device=torch_device)
        mask_token = state["bert.embedding.token.weight"].shape[0] - 1
        external_smap = {int(k): int(v) for k, v in external_dataset["smap"].items()}
        return cls(
            model=model,
            external_smap=external_smap,
            mask_token=mask_token,
            anime_id_by_idx=anime_id_by_idx,
            device=torch_device,
        )

    def score_profile(
        self,
        profile_items: np.ndarray,
        rated_set: set[int],
    ) -> np.ndarray:
        import torch

        scores = np.full(len(self.anime_id_by_idx), -1e9, dtype=np.float32)
        tokens = [
            int(self.token_by_anime_idx[int(item_idx)])
            for item_idx in profile_items
            if 0 <= int(item_idx) < len(self.token_by_anime_idx)
            and int(self.token_by_anime_idx[int(item_idx)]) > 0
        ]
        if not tokens:
            return scores

        tokens = tokens[-(self.max_len - 1) :] + [self.mask_token]
        sequence = [0] * (self.max_len - len(tokens)) + tokens
        with torch.no_grad():
            tensor = torch.tensor([sequence], dtype=torch.long, device=self.device)
            logits = self.model.score_last(tensor).detach().cpu().numpy()[0]

        valid = self.token_by_anime_idx > 0
        scores[valid] = logits[self.token_by_anime_idx[valid]]
        if rated_set:
            valid_seen = [item_idx for item_idx in rated_set if 0 <= item_idx < len(scores)]
            scores[valid_seen] = -np.inf
        return scores


def _normalize_rank_by(rank_by: str) -> str:
    aliases = {
        "ranker": "catboost",
        "final": "catboost",
        "als_profile": "als",
        "description": "text_description",
        "text": "text_description",
        "semantic": "text_description",
        "text_semantic": "text_description",
        "anime_rec_bert": "external_animerecbert",
        "animerecbert": "external_animerecbert",
        "external_bert": "external_animerecbert",
    }
    normalized = aliases.get(rank_by.strip().lower(), rank_by.strip().lower())
    allowed = {
        "catboost",
        "als",
        "ease",
        "bert4rec",
        "multivae",
        "popular",
        "content",
        "text_description",
        "external_animerecbert",
    }
    if normalized not in allowed:
        raise ValueError(f"Unknown ranking signal '{rank_by}'. Allowed: {sorted(allowed)}")
    return normalized


def _normalize_seed_strategy(value: str) -> str:
    aliases = {
        "prompt": "prompt_titles_only",
        "prompt_only": "prompt_titles_only",
        "query": "prompt_titles_only",
        "query_titles": "prompt_titles_only",
        "query_titles_only": "prompt_titles_only",
        "profile": "profile_only",
        "ratings": "profile_only",
        "both": "profile_and_prompt",
        "mixed": "profile_and_prompt",
        "hybrid": "profile_and_prompt",
        "none": "gpt_candidates_only",
        "gpt_only": "gpt_candidates_only",
        "candidate_only": "gpt_candidates_only",
    }
    normalized = aliases.get(value.strip().lower(), value.strip().lower())
    allowed = {
        "auto",
        "profile_only",
        "prompt_titles_only",
        "profile_and_prompt",
        "gpt_candidates_only",
    }
    return normalized if normalized in allowed else "auto"


def _extract_selected_seed_ids(plan: dict[str, Any]) -> list[int]:
    values = plan.get("selected_seed_anime_ids", [])
    if not isinstance(values, list):
        return []
    result = []
    for value in values:
        try:
            anime_id = int(value)
        except (TypeError, ValueError):
            continue
        if anime_id not in result:
            result.append(anime_id)
    return result[:12]


def _rank_by_to_score_column(rank_by: str) -> str:
    if rank_by == "catboost":
        return "rank_score"
    if rank_by == "text_description":
        return "text_description_score"
    return f"{rank_by}_score"


def _normalize_title_for_match(text: str) -> str:
    value = clean_display_text(str(text)).lower()
    value = re.sub(r"[^a-z0-9а-яё]+", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _best_catalog_title_match(
    title: str,
    catalog: list[dict[str, Any]],
    min_score: float = 0.86,
) -> dict[str, Any] | None:
    title_norm = _normalize_title_for_match(title)
    if len(title_norm) < 3:
        return None

    best_row = None
    best_score = 0.0
    for row in catalog:
        row_title = row["title_norm"]
        row_franchise = row["franchise_norm"]
        if title_norm == row_title or title_norm == row_franchise:
            return {k: v for k, v in row.items() if not k.endswith("_norm")}
        if len(title_norm) >= 5 and (title_norm in row_title or row_title in title_norm):
            score = 0.94
        else:
            score = SequenceMatcher(None, title_norm, row_title).ratio()
            if row_franchise:
                score = max(score, SequenceMatcher(None, title_norm, row_franchise).ratio())
        if score > best_score:
            best_score = score
            best_row = row

    if best_row is None or best_score < min_score:
        return None
    return {k: v for k, v in best_row.items() if not k.endswith("_norm")}


def _title_agrees(source_title: str, catalog_title: str, min_score: float = 0.74) -> bool:
    source_norm = _normalize_title_for_match(source_title)
    catalog_norm = _normalize_title_for_match(catalog_title)
    if not source_norm or not catalog_norm:
        return False
    if source_norm in catalog_norm or catalog_norm in source_norm:
        return True
    return SequenceMatcher(None, source_norm, catalog_norm).ratio() >= min_score


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(result) or np.isinf(result):
        return default
    return result


def _safe_int(value: Any, default: int = 0) -> int:
    return int(_safe_float(value, float(default)))


def _candidate_model_guide() -> dict[str, str]:
    return {
        "catboost": (
            "Best general default. Combines all retrieval scores with user/item metadata; "
            "strong when the request is simply 'recommend for my taste'. In anonymous "
            "rating profiles some user aggregate features are unavailable, so do not let "
            "it override clear natural-language mood, trope, or exclusion constraints."
        ),
        "ease": (
            "Strong item-item collaborative signal. Good for sequels, franchises, and "
            "users who want titles watched by the same audience. In this catalog it can "
            "also jump to broad co-watch classics, so treat it as audience evidence, not "
            "as proof of semantic fit."
        ),
        "als": (
            "Latent collaborative taste profile. Useful for broad taste similarity from "
            "rated titles, especially in cold-start profiles. Manual audits showed it is "
            "one of the cleaner signals for franchise-adjacent and taste-adjacent picks "
            "from a small explicit profile."
        ),
        "bert4rec": (
            "Sequential/co-watch pattern signal from our RecBole BERT4Rec. It can be "
            "used for anonymous profiles through an online masked-sequence export, but "
            "offline anonymous tests showed it is weak on short profiles. Treat it as "
            "minor evidence unless its signal_ranks are clearly strong."
        ),
        "external_animerecbert": (
            "External MRamazan AnimeRecBERT-Hybrid signal. It uses a larger pretrained "
            "anime list model with genre-aware item embeddings and is much stronger than "
            "our BERT4Rec on short anonymous profiles. Good evidence for broad taste "
            "continuation, but still check synopsis/genre fit for precise mood requests."
        ),
        "multivae": (
            "Nonlinear collaborative pattern signal. Useful as a diversity source when "
            "the user wants adjacent taste rather than exact nearest neighbors. It is "
            "served online for anonymous profiles, but should not override clear text "
            "or genre constraints."
        ),
        "content": (
            "Metadata/content embedding signal. Useful for genre/theme/form requests "
            "where ratings alone may miss semantic similarity. Manual audits showed it "
            "is broader and noisier than text_description for mood/story matching."
        ),
        "text_description": (
            "Synopsis semantics from text embeddings. Useful for mood, plot, atmosphere, "
            "and natural-language constraints. Manual audits showed it is the best local "
            "signal for requests like dark/psychological, cozy/music/drama, or space "
            "sci-fi when the user describes what they want in words."
        ),
        "popular": (
            "Robust global prior. Useful as a safety net for mainstream, accessible, "
            "high-confidence recommendations. It ignores personalization and intent, so "
            "use it only as confidence/support, not as the main signal for specific asks."
        ),
        "gpt_candidate": (
            "Separate GPT-generated candidate source. Useful for niche natural-language "
            "requests, trope/theme/mood constraints, and titles local collaborative "
            "models may not surface. Trust only after server-side catalog title matching."
        ),
    }


def _seed_strategy_guide() -> dict[str, str]:
    return {
        "profile_only": (
            "Use only the user's rated profile as retrieval seeds. Best when the prompt "
            "asks for recommendations for the user's general taste."
        ),
        "prompt_titles_only": (
            "Ignore the broader profile for local retrieval and use only anime titles "
            "explicitly mentioned in the prompt. Best when the prompt says 'after X', "
            "'similar to X', or asks for a very targeted mood based on named titles."
        ),
        "profile_and_prompt": (
            "Use both rated profile and titles mentioned in the prompt. Best when the "
            "profile is relevant and the prompt adds constraints or fresh seed titles."
        ),
        "gpt_candidates_only": (
            "Do not build a local personalized retrieval profile. Use global/popular "
            "context plus GPT-generated catalog-matched candidates. Best when there are "
            "no reliable seeds or the prompt is purely exploratory."
        ),
    }
