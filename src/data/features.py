"""Feature engineering for the ranking stage.

Constructs user-level, anime-level, and cross features for each
(user, candidate) pair that the CatBoost ranker will use.
"""

from __future__ import annotations

import ast
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger


def load_processed(processed_dir: str = "data/processed") -> dict:
    """Load prepared data files."""
    p = Path(processed_dir)
    with open(p / "mappings.pkl", "rb") as f:
        mappings = pickle.load(f)
    return {
        "train": pd.read_parquet(p / "train.parquet"),
        "test": pd.read_parquet(p / "test.parquet"),
        "eval": pd.read_parquet(p / "eval.parquet"),
        "anime_meta": pd.read_parquet(p / "anime_meta.parquet"),
        **mappings,
    }


def build_user_features(train_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate user-level features from training interactions."""
    aggregations = {
        "user_n_rated": ("rating", "count"),
        "user_mean_rating": ("rating", "mean"),
        "user_std_rating": ("rating", "std"),
        "user_min_rating": ("rating", "min"),
        "user_max_rating": ("rating", "max"),
    }
    optional_mean_cols = {
        "my_status": "user_mean_status",
        "my_watched_episodes": "user_mean_watched_episodes",
        "has_timestamp": "user_timestamp_share",
        "user_watching": "profile_watching",
        "user_completed": "profile_completed",
        "user_onhold": "profile_onhold",
        "user_dropped": "profile_dropped",
        "user_plantowatch": "profile_plantowatch",
        "user_days_spent_watching": "profile_days_spent_watching",
        "stats_mean_score": "profile_mean_score",
        "stats_rewatched": "profile_rewatched",
        "stats_episodes": "profile_episodes",
    }
    for source_col, feature_col in optional_mean_cols.items():
        if source_col in train_df.columns:
            aggregations[feature_col] = (source_col, "mean")

    user_feats = train_df.groupby("user_idx").agg(**aggregations).reset_index()
    user_feats["user_std_rating"] = user_feats["user_std_rating"].fillna(0)

    if "last_updated_ts" in train_df.columns:
        recency = train_df.groupby("user_idx")["last_updated_ts"].agg(["min", "max"]).reset_index()
        recency["user_activity_span_days"] = (
            recency["max"] - recency["min"]
        ).fillna(0) / 86_400
        recency["user_last_update_ts"] = recency["max"].fillna(0)
        user_feats = user_feats.merge(
            recency[["user_idx", "user_activity_span_days", "user_last_update_ts"]],
            on="user_idx",
            how="left",
        )

    if "gender" in train_df.columns:
        gender_map = {"Male": 1, "Female": 2, "Non-Binary": 3}
        gender = (
            train_df[["user_idx", "gender"]]
            .drop_duplicates("user_idx")
            .assign(profile_gender_code=lambda df: df["gender"].map(gender_map).fillna(0))
        )
        user_feats = user_feats.merge(
            gender[["user_idx", "profile_gender_code"]],
            on="user_idx",
            how="left",
        )
    return user_feats


def parse_genres(genre_str: str | float) -> list[str]:
    """Parse comma-separated genres or Python-list strings from anime metadata."""
    if pd.isna(genre_str):
        return []
    text = str(genre_str).strip()
    if not text or text.lower() in {"nan", "none", "unknown"}:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            value = ast.literal_eval(text)
            if isinstance(value, list):
                return [str(g).strip() for g in value if str(g).strip()]
        except (SyntaxError, ValueError):
            pass
    return [g.strip(" '\"") for g in re.split(r"[,|]", text) if g.strip(" '\"")]


def build_anime_features(anime_meta: pd.DataFrame) -> pd.DataFrame:
    """Extract anime-level features from metadata."""
    df = anime_meta.copy()
    if "genre" not in df.columns and "genres" in df.columns:
        df["genre"] = df["genres"]
    if "genre" not in df.columns:
        df["genre"] = ""

    # Genre one-hot encoding
    genre_lists = df["genre"].apply(parse_genres)
    genre_sets = genre_lists.apply(set)
    all_genres: set[str] = set()
    for genres in genre_lists:
        all_genres.update(genres)
    if "genres_detailed" in df.columns:
        detailed_lists = df["genres_detailed"].apply(parse_genres)
        detailed_sets = detailed_lists.apply(set)
        detailed_counts: dict[str, int] = {}
        for tags in detailed_lists:
            for tag in tags:
                detailed_counts[tag] = detailed_counts.get(tag, 0) + 1
        top_detailed = {
            tag
            for tag, _ in sorted(
                detailed_counts.items(),
                key=lambda item: item[1],
                reverse=True,
            )[:80]
        }
    else:
        detailed_sets = pd.Series([set()] * len(df), index=df.index)
        top_detailed = set()
    all_genres_sorted = sorted(all_genres)

    indicator_columns = {}
    for genre in all_genres_sorted:
        col = f"genre_{genre.lower().replace(' ', '_')}"
        indicator_columns[col] = genre_sets.apply(lambda values: int(genre in values))
    for tag in sorted(top_detailed):
        safe_tag = re.sub(r"\W+", "_", tag.lower()).strip("_")
        col = f"dtag_{safe_tag}"
        indicator_columns[col] = detailed_sets.apply(lambda values: int(tag in values))
    if indicator_columns:
        df = pd.concat([df, pd.DataFrame(indicator_columns, index=df.index)], axis=1)

    # Type encoding
    type_map = {"TV": 0, "MOVIE": 1, "OVA": 2, "ONA": 3, "SPECIAL": 4, "Movie": 1, "Special": 4}
    type_series = df["type"] if "type" in df.columns else pd.Series("Unknown", index=df.index)
    df["type_encoded"] = type_series.map(type_map).fillna(-1).astype(int)
    type_counts = type_series.fillna("Unknown").value_counts(normalize=True)
    df["source_frequency"] = (
        type_series.fillna("Unknown").map(type_counts)
    ).astype(float)

    # Numeric features
    df["episodes"] = pd.to_numeric(df["episodes"], errors="coerce").fillna(0).astype(int)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0).astype(float)
    df["members"] = pd.to_numeric(df["members"], errors="coerce").fillna(0).astype(int)
    df["favorites"] = pd.to_numeric(df["favorites"], errors="coerce").fillna(0).astype(int)
    df["scored_by"] = pd.to_numeric(df["scored_by"], errors="coerce").fillna(0).astype(int)
    df["rank"] = pd.to_numeric(df["rank"], errors="coerce").fillna(df["rank"].max()).astype(float)
    df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0).astype(float)
    df["duration_min"] = pd.to_numeric(df["duration_min"], errors="coerce").fillna(0).astype(float)
    if "aired_from_year" not in df.columns and "year" in df.columns:
        df["aired_from_year"] = df["year"]
    df["aired_from_year"] = pd.to_numeric(
        df["aired_from_year"], errors="coerce"
    ).fillna(0).astype(float)
    df["log_members"] = np.log1p(df["members"])
    df["log_favorites"] = np.log1p(df["favorites"])
    df["log_scored_by"] = np.log1p(df["scored_by"])
    if "score" in df.columns:
        df["anime_score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0).astype(float)
    else:
        df["anime_score"] = df["rating"]
    if "sequel" in df.columns:
        df["is_sequel"] = (
            df["sequel"].astype(str).str.lower().isin({"true", "1", "yes"}).astype(int)
        )
    else:
        df["is_sequel"] = 0

    return df


def build_item_interaction_features(train_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate item popularity and rating quality from train only."""
    item = train_df.groupby("anime_idx").agg(
        item_train_count=("rating", "count"),
        item_train_mean_rating=("rating", "mean"),
        item_train_std_rating=("rating", "std"),
        item_high_rating_share=("rating", lambda s: float((s >= 8).mean())),
    ).reset_index()
    item["item_train_std_rating"] = item["item_train_std_rating"].fillna(0)
    item["item_log_train_count"] = np.log1p(item["item_train_count"])
    return item


def build_feature_context(
    train_df: pd.DataFrame,
    anime_meta: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Precompute reusable feature tables for serving or repeated ranker builds."""
    anime_feats = build_anime_features(anime_meta)
    return {
        "user_feats": compact_feature_frame(build_user_features(train_df)),
        "anime_feats": compact_feature_frame(anime_feats),
        "item_interaction_feats": compact_feature_frame(
            build_item_interaction_features(train_df)
        ),
        "user_genre_prefs": compact_feature_frame(
            build_user_genre_preferences(train_df, anime_meta)
        ),
        "user_item_prefs": compact_feature_frame(
            build_user_item_preferences(train_df, anime_feats)
        ),
    }


def compact_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast a feature table without changing feature names."""
    compacted = df.copy()
    for col in compacted.columns:
        if pd.api.types.is_float_dtype(compacted[col]):
            compacted[col] = compacted[col].astype(np.float32)
        elif pd.api.types.is_integer_dtype(compacted[col]):
            compacted[col] = pd.to_numeric(compacted[col], downcast="integer")
    return compacted


def compact_feature_context(
    feature_context: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Downcast reusable serving feature tables to reduce Docker startup memory."""
    return {name: compact_feature_frame(df) for name, df in feature_context.items()}


def build_user_item_preferences(train_df: pd.DataFrame, anime_feats: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "anime_idx",
        "anime_score",
        "log_members",
        "log_favorites",
        "episodes",
        "duration_min",
        "aired_from_year",
        "type_encoded",
        "source_frequency",
    ]
    available_cols = [c for c in cols if c in anime_feats.columns]
    joined = train_df.merge(anime_feats[available_cols], on="anime_idx", how="left")
    prefs = joined.groupby("user_idx").agg(
        user_mean_anime_score=("anime_score", "mean"),
        user_mean_log_members=("log_members", "mean"),
        user_mean_log_favorites=("log_favorites", "mean"),
        user_mean_episodes=("episodes", "mean"),
        user_mean_duration_min=("duration_min", "mean"),
        user_mean_aired_year=("aired_from_year", "mean"),
        user_mean_source_frequency=("source_frequency", "mean"),
        user_fav_type=("type_encoded", lambda x: x.value_counts().index[0] if len(x) else -1),
    ).reset_index()
    return prefs


def build_user_genre_preferences(
    train_df: pd.DataFrame,
    anime_meta: pd.DataFrame,
) -> pd.DataFrame:
    """Compute genre and detailed-tag preference vectors for each user."""
    meta = anime_meta.copy()
    if "genre" not in meta.columns and "genres" in meta.columns:
        meta["genre"] = meta["genres"]
    if "genre" not in meta.columns:
        meta["genre"] = ""

    all_genres: set[str] = set()
    for g in meta["genre"].dropna():
        all_genres.update(parse_genres(g))
    all_genres_sorted = sorted(all_genres)

    tag_counts: dict[str, int] = {}
    if "genres_detailed" in meta.columns:
        for value in meta["genres_detailed"].dropna():
            for tag in parse_genres(value):
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
    top_tags = [
        tag for tag, _ in sorted(tag_counts.items(), key=lambda item: item[1], reverse=True)[:80]
    ]

    genre_rows = []
    for _, row in meta[["anime_idx", "genre"]].iterrows():
        for genre in parse_genres(row["genre"]):
            genre_rows.append({"anime_idx": row["anime_idx"], "genre": genre})

    if not genre_rows:
        return pd.DataFrame({"user_idx": train_df["user_idx"].unique()})

    anime_genres = pd.DataFrame(genre_rows)
    joined = train_df[["user_idx", "anime_idx", "rating"]].merge(
        anime_genres, on="anime_idx", how="inner"
    )
    scores = (
        joined.groupby(["user_idx", "genre"])["rating"]
        .sum()
        .unstack(fill_value=0.0)
        .reindex(columns=all_genres_sorted, fill_value=0.0)
    )
    totals = scores.sum(axis=1).replace(0, 1.0)
    prefs = scores.div(totals, axis=0)
    prefs.columns = [f"user_pref_{g.lower().replace(' ', '_')}" for g in prefs.columns]
    result = prefs.reset_index()

    if top_tags and "genres_detailed" in meta.columns:
        tag_rows = []
        for _, row in meta[["anime_idx", "genres_detailed"]].iterrows():
            for tag in parse_genres(row["genres_detailed"]):
                if tag in top_tags:
                    safe_tag = re.sub(r"\W+", "_", tag.lower()).strip("_")
                    tag_rows.append({"anime_idx": row["anime_idx"], "tag": safe_tag})
        if tag_rows:
            anime_tags = pd.DataFrame(tag_rows)
            joined_tags = train_df[["user_idx", "anime_idx", "rating"]].merge(
                anime_tags, on="anime_idx", how="inner"
            )
            tag_scores = (
                joined_tags.groupby(["user_idx", "tag"])["rating"]
                .sum()
                .unstack(fill_value=0.0)
            )
            tag_totals = tag_scores.sum(axis=1).replace(0, 1.0)
            tag_prefs = tag_scores.div(tag_totals, axis=0)
            tag_prefs.columns = [f"user_pref_dtag_{c}" for c in tag_prefs.columns]
            result = result.merge(tag_prefs.reset_index(), on="user_idx", how="left")

    return result


def build_cross_features(
    candidates_df: pd.DataFrame,
    user_genre_prefs: pd.DataFrame,
    anime_features: pd.DataFrame,
) -> pd.DataFrame:
    """Build cross-features between user preferences and anime genres."""
    genre_cols = [
        c for c in anime_features.columns if c.startswith("genre_") or c.startswith("dtag_")
    ]
    pref_cols = [c for c in user_genre_prefs.columns if c.startswith("user_pref_")]

    df = candidates_df.merge(user_genre_prefs, on="user_idx", how="left")
    df = df.merge(
        anime_features[["anime_idx"] + genre_cols],
        on="anime_idx",
        how="left",
    )

    # Cosine-like similarity between user genre prefs and anime genres
    pref_genres = sorted(set(c.replace("user_pref_", "") for c in pref_cols))
    matching_pairs = []
    for g in pref_genres:
        pref_col = f"user_pref_{g}"
        genre_col = f"genre_{g}"
        dtag_col = f"dtag_{g.removeprefix('dtag_')}" if g.startswith("dtag_") else None
        if pref_col in df.columns and genre_col in df.columns:
            matching_pairs.append((pref_col, genre_col))
        elif dtag_col and pref_col in df.columns and dtag_col in df.columns:
            matching_pairs.append((pref_col, dtag_col))

    if matching_pairs:
        taxonomy_match_score = sum(
            df[pc].fillna(0) * df[gc].fillna(0)
            for pc, gc in matching_pairs
        )
    else:
        taxonomy_match_score = pd.Series(0.0, index=df.index)

    # Drop intermediate genre/pref columns and defragment before adding final features.
    drop_cols = [c for c in df.columns if c.startswith("genre_") or c.startswith("user_pref_")]
    df = df.drop(columns=drop_cols).copy()
    df["taxonomy_match_score"] = taxonomy_match_score.to_numpy(dtype=np.float32)

    return df


def add_text_semantic_features(
    df: pd.DataFrame,
    embeddings_path: str | Path | None = "artifacts/text_semantic/semantic_embeddings.npz",
) -> pd.DataFrame:
    """Add compact pretrained-text user/item/cross embedding features."""
    if embeddings_path is None:
        return df

    path = Path(embeddings_path)
    if not path.exists():
        return df

    data = np.load(path)
    user_embeddings = data["user_ranker_embeddings"]
    item_embeddings = data["item_ranker_embeddings"]
    if (
        df["user_idx"].max() >= user_embeddings.shape[0]
        or df["anime_idx"].max() >= item_embeddings.shape[0]
    ):
        logger.warning("Text semantic embeddings skipped: artifact shape does not match data")
        return df

    user_vectors = user_embeddings[df["user_idx"].to_numpy(dtype=np.int64)]
    item_vectors = item_embeddings[df["anime_idx"].to_numpy(dtype=np.int64)]
    cross_vectors = user_vectors * item_vectors

    semantic_features = {
        "text_semantic_dot": np.sum(cross_vectors, axis=1).astype(np.float32),
        "text_semantic_l2": np.linalg.norm(user_vectors - item_vectors, axis=1).astype(np.float32),
    }
    for idx in range(user_vectors.shape[1]):
        suffix = f"{idx:02d}"
        semantic_features[f"text_user_emb_{suffix}"] = user_vectors[:, idx].astype(np.float32)
        semantic_features[f"text_item_emb_{suffix}"] = item_vectors[:, idx].astype(np.float32)
        semantic_features[f"text_cross_emb_{suffix}"] = cross_vectors[:, idx].astype(np.float32)

    return pd.concat(
        [df, pd.DataFrame(semantic_features, index=df.index)],
        axis=1,
        copy=False,
    )


def build_ranker_features(
    candidates_df: pd.DataFrame,
    train_df: pd.DataFrame,
    anime_meta: pd.DataFrame,
    als_scores: np.ndarray | None = None,
    retrieval_scores: dict[str, np.ndarray] | None = None,
    text_semantic_embeddings_path: str | Path | None = (
        "artifacts/text_semantic/semantic_embeddings.npz"
    ),
    feature_context: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Assemble the full feature matrix for the ranking model.

    Parameters
    ----------
    candidates_df : DataFrame with columns [user_idx, anime_idx, label]
    train_df : training interactions
    anime_meta : anime metadata
    als_scores : optional ALS scores aligned with candidates_df rows
    retrieval_scores : mapping of feature name to scores aligned with candidates_df rows
    """
    if feature_context is None:
        feature_context = build_feature_context(train_df, anime_meta)
    user_feats = feature_context["user_feats"]
    anime_feats = feature_context["anime_feats"]
    item_interaction_feats = feature_context["item_interaction_feats"]
    user_genre_prefs = feature_context["user_genre_prefs"]
    user_item_prefs = feature_context["user_item_prefs"]

    df = candidates_df.copy()

    # Library retrieval scores as ranker features.
    if retrieval_scores is not None:
        for name, scores in retrieval_scores.items():
            df[name] = scores

    # New code should usually pass retrieval_scores from CandidateGenerator.
    # The direct ALS argument is still handy for quick notebook experiments.
    if als_scores is not None:
        df["als_score"] = als_scores

    # Merge user features
    df = df.merge(user_feats, on="user_idx", how="left")
    df = df.merge(user_item_prefs, on="user_idx", how="left")

    # Merge anime features
    anime_feature_cols = [
        "anime_idx", "type_encoded", "source_frequency", "episodes", "duration_min",
        "aired_from_year", "rating", "anime_score", "rank", "popularity", "members",
        "favorites", "scored_by", "log_members", "log_favorites", "log_scored_by",
        "is_sequel",
    ]
    available_cols = [c for c in anime_feature_cols if c in anime_feats.columns]
    df = df.merge(anime_feats[available_cols], on="anime_idx", how="left")
    df = df.merge(item_interaction_feats, on="anime_idx", how="left")

    df["score_vs_user_pref"] = df["anime_score"] - df["user_mean_anime_score"]
    df["popularity_vs_user_pref"] = df["log_members"] - df["user_mean_log_members"]
    df["favorites_vs_user_pref"] = df["log_favorites"] - df["user_mean_log_favorites"]
    df["episodes_vs_user_pref"] = df["episodes"] - df["user_mean_episodes"]
    df["duration_vs_user_pref"] = df["duration_min"] - df["user_mean_duration_min"]
    df["year_vs_user_pref"] = df["aired_from_year"] - df["user_mean_aired_year"]
    df["source_frequency_vs_user_pref"] = (
        df["source_frequency"] - df["user_mean_source_frequency"]
    )
    df["same_fav_type"] = (df["type_encoded"] == df["user_fav_type"]).astype(int)
    df["item_mean_vs_user_mean_rating"] = (
        df["item_train_mean_rating"] - df["user_mean_rating"]
    )
    score_cols = [c for c in df.columns if c.endswith("_score")]
    if "als_score" in score_cols and len(score_cols) > 1:
        other_score_cols = [c for c in score_cols if c != "als_score"]
        df["als_best_other_score_gap"] = df["als_score"] - df[other_score_cols].max(axis=1)
    else:
        df["als_best_other_score_gap"] = 0.0

    # Cross features
    df = build_cross_features(df, user_genre_prefs, anime_feats)
    df = add_text_semantic_features(df, text_semantic_embeddings_path)

    df = df.fillna(0)
    logger.info(f"Ranker features built: {df.shape[0]} rows, {df.shape[1]} columns")
    return df
