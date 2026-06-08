"""Data preprocessing and train/test splitting.

The primary dataset is now MRamazan/User-Animelist-Dataset:
https://huggingface.co/datasets/mramazan/User-Animelist-Dataset

It has no timestamps, so the split is an honest random leave-k-out per user
rather than a sequential/temporal protocol.
"""

import ast
import pickle
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from scipy.sparse import csr_matrix

HF_DATASET_REPO = "mramazan/User-Animelist-Dataset"


def _download_hf_file(raw_dir: Path, filename: str) -> Path:
    """Download a dataset file into raw_dir if it is missing."""
    target = raw_dir / filename
    if target.exists():
        return target

    from huggingface_hub import hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    cached = Path(hf_hub_download(HF_DATASET_REPO, filename, repo_type="dataset"))
    shutil.copy2(cached, target)
    return target


def _normalise_mramazan_anime(anime_df: pd.DataFrame) -> pd.DataFrame:
    df = anime_df.copy()
    df = df.rename(
        columns={
            "animeID": "anime_id",
            "title": "name",
            "alternative_title": "title_synonyms",
            "genres": "genre",
        }
    )
    if "mal_url" in df.columns:
        extracted = df["mal_url"].astype(str).str.extract(r"/anime/(\d+)", expand=False)
        df["mal_anime_id"] = pd.to_numeric(extracted, errors="coerce")
    if "rating" not in df.columns:
        df["rating"] = pd.to_numeric(df.get("score", 0), errors="coerce")
    if "aired_from_year" not in df.columns:
        df["aired_from_year"] = pd.to_numeric(df.get("year", 0), errors="coerce")
    if "source" not in df.columns:
        df["source"] = "Unknown"
    if "duration_min" not in df.columns:
        df["duration_min"] = 0.0
    if "rank" not in df.columns:
        df["rank"] = 0.0
    if "popularity" not in df.columns:
        df["popularity"] = 0.0
    if "members" not in df.columns:
        df["members"] = 0
    if "favorites" not in df.columns:
        df["favorites"] = 0
    if "scored_by" not in df.columns:
        df["scored_by"] = 0
    return df


def _load_mramazan_dataset(
    raw_dir: Path,
    sample_n_users: int | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    anime_path = _download_hf_file(raw_dir, "animes.csv")
    ratings_path = _download_hf_file(raw_dir, "ratings.csv")

    anime_df = _normalise_mramazan_anime(pd.read_csv(anime_path))

    rng = np.random.default_rng(seed)
    sampled_users: set[int] | None = None
    if sample_n_users is not None:
        logger.info("Scanning ratings once to sample users")
        unique_users: set[int] = set()
        for chunk in pd.read_csv(ratings_path, usecols=["userID"], chunksize=5_000_000):
            unique_users.update(chunk["userID"].astype(int).unique().tolist())
        all_users = np.array(sorted(unique_users), dtype=np.int64)
        if len(all_users) > sample_n_users:
            sampled_users = set(
                rng.choice(all_users, size=sample_n_users, replace=False).astype(int).tolist()
            )
        else:
            sampled_users = set(all_users.astype(int).tolist())

    chunks = []
    for chunk in pd.read_csv(ratings_path, chunksize=5_000_000):
        chunk = chunk.rename(
            columns={"userID": "user_id", "animeID": "anime_id"}
        )[["user_id", "anime_id", "rating"]]
        if sampled_users is not None:
            chunk = chunk[chunk["user_id"].isin(sampled_users)]
        if not chunk.empty:
            chunks.append(chunk)

    if not chunks:
        raise ValueError("No ratings found after sampling/filtering")

    rating_df = pd.concat(chunks, ignore_index=True)
    rating_df["user_id"] = rating_df["user_id"].astype(int)
    rating_df["anime_id"] = rating_df["anime_id"].astype(int)
    rating_df["rating"] = rating_df["rating"].astype(float)
    return anime_df, rating_df


def load_raw(
    raw_dir: str = "data/raw",
    sample_n_users: int | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = Path(raw_dir)
    anime_df, rating_df = _load_mramazan_dataset(
        p,
        sample_n_users=sample_n_users,
        seed=seed,
    )

    # Some public anime rating dumps use -1 for "watched but not rated".
    rating_df = rating_df[rating_df["rating"] != -1].copy()
    rating_df.dropna(subset=["user_id", "anime_id", "rating"], inplace=True)
    rating_df["user_id"] = rating_df["user_id"].astype(int)
    rating_df["anime_id"] = rating_df["anime_id"].astype(int)
    rating_df["rating"] = rating_df["rating"].astype(float)

    logger.info(
        f"Loaded raw: {len(anime_df)} anime, "
        f"{len(rating_df)} ratings from {rating_df['user_id'].nunique()} users"
    )
    return anime_df, rating_df


def filter_sparse(
    rating_df: pd.DataFrame,
    min_ratings_per_user: int = 20,
    min_ratings_per_anime: int = 5,
) -> pd.DataFrame:
    """Iteratively filter users and anime with too few ratings."""
    prev_len = 0
    while len(rating_df) != prev_len:
        prev_len = len(rating_df)
        user_counts = rating_df["user_id"].value_counts()
        valid_users = user_counts[user_counts >= min_ratings_per_user].index
        rating_df = rating_df[rating_df["user_id"].isin(valid_users)]

        anime_counts = rating_df["anime_id"].value_counts()
        valid_anime = anime_counts[anime_counts >= min_ratings_per_anime].index
        rating_df = rating_df[rating_df["anime_id"].isin(valid_anime)]

    logger.info(
        f"After filtering: {len(rating_df)} ratings, "
        f"{rating_df['user_id'].nunique()} users, "
        f"{rating_df['anime_id'].nunique()} anime"
    )
    return rating_df.reset_index(drop=True)


NOISY_TITLE_PATTERN = re.compile(
    r"(?:"
    r"manner movie|chibi|petit|ple ple|break time|recap|pv\b|commercial|"
    r"special edition|collaboration|snickers|music video|pilot|trailer"
    r")",
    flags=re.IGNORECASE,
)


def filter_catalog(
    anime_df: pd.DataFrame,
    rating_df: pd.DataFrame,
    allowed_types: tuple[str, ...] = ("TV", "MOVIE", "ONA"),
    min_score: float = 6.5,
    keep_special_sequel_score: float = 7.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep a recommendation-friendly catalog and remove obvious side-content noise.

    The goal is not to say that OVA/SPECIAL entries are bad. For the portfolio
    demo, we want recommendations to surface main seasons, movies and substantial
    ONAs instead of recaps, PVs, chibi shorts and manner movies.
    """
    df = anime_df.copy()
    df["score_numeric"] = pd.to_numeric(df.get("score", df.get("rating", 0)), errors="coerce")
    df["episodes_numeric"] = pd.to_numeric(df.get("episodes", 0), errors="coerce").fillna(0)
    type_upper = df.get("type", "").astype(str).str.upper()
    title = (
        df.get("name", "").astype(str)
        + " "
        + df.get("title_synonyms", "").fillna("").astype(str)
    )
    genre_text = df.get("genre", "").fillna("").astype(str)
    noisy_title = title.str.contains(NOISY_TITLE_PATTERN)
    comedy_only = genre_text.apply(lambda value: set(parse_list_like(value)) <= {"Comedy"})

    keep_main_type = type_upper.isin(allowed_types)
    keep_substantial_ona = (type_upper == "ONA") & (df["episodes_numeric"] >= 6)
    keep_special_sequel = (
        type_upper.isin({"SPECIAL", "OVA"})
        & df.get("sequel", False).astype(str).str.lower().isin({"true", "1", "yes"})
        & (df["score_numeric"] >= keep_special_sequel_score)
    )
    keep_good_movie = (type_upper == "MOVIE") & (df["score_numeric"] >= min_score)

    keep = (keep_main_type | keep_substantial_ona | keep_special_sequel | keep_good_movie)
    keep &= df["score_numeric"].fillna(0) >= min_score
    keep &= ~noisy_title
    keep &= ~(comedy_only & type_upper.isin({"SPECIAL", "OVA", "ONA", "MOVIE"}))

    filtered_anime = df.loc[keep].drop(columns=["score_numeric", "episodes_numeric"])
    filtered_ratings = rating_df.loc[rating_df["anime_id"].isin(filtered_anime["anime_id"])]

    logger.info(
        "Catalog policy kept "
        f"{len(filtered_anime):,}/{len(anime_df):,} anime and "
        f"{len(filtered_ratings):,}/{len(rating_df):,} ratings"
    )
    return filtered_anime.reset_index(drop=True), filtered_ratings.reset_index(drop=True)


def parse_list_like(value: str | float) -> list[str]:
    if pd.isna(value):
        return []
    text = str(value).strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except (SyntaxError, ValueError):
            pass
    return [item.strip(" '\"") for item in text.split(",") if item.strip(" '\"")]


def sample_users(
    rating_df: pd.DataFrame,
    n_users: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Optionally subsample users for faster development."""
    if n_users is None:
        return rating_df
    rng = np.random.default_rng(seed)
    all_users = rating_df["user_id"].unique()
    if len(all_users) <= n_users:
        return rating_df
    sampled = rng.choice(all_users, size=n_users, replace=False)
    result = rating_df[rating_df["user_id"].isin(sampled)].reset_index(drop=True)
    logger.info(f"Sampled {n_users} users → {len(result)} ratings")
    return result


def encode_ids(
    rating_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[int, int], dict[int, int]]:
    """Map original user/anime IDs to contiguous 0-indexed integers."""
    user_ids = sorted(rating_df["user_id"].unique())
    anime_ids = sorted(rating_df["anime_id"].unique())

    user2idx = {uid: idx for idx, uid in enumerate(user_ids)}
    anime2idx = {aid: idx for idx, aid in enumerate(anime_ids)}

    rating_df = rating_df.copy()
    rating_df["user_idx"] = rating_df["user_id"].map(user2idx)
    rating_df["anime_idx"] = rating_df["anime_id"].map(anime2idx)

    logger.info(f"Encoded {len(user2idx)} users, {len(anime2idx)} anime to contiguous IDs")
    return rating_df, user2idx, anime2idx


def leave_k_out_split(
    rating_df: pd.DataFrame,
    k: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out k interactions per user.

    The new dataset has no reliable timestamps, so this is a random leave-k-out
    protocol unless a future dataset provides `last_updated_ts`.
    """
    rng = np.random.default_rng(seed)
    test_indices: list[int] = []

    for _, group in rating_df.groupby("user_idx"):
        if "last_updated_ts" in group.columns and group["last_updated_ts"].notna().any():
            group = group.sort_values(["last_updated_ts", "anime_idx"])
            indices = group.index.tolist()
            chosen = indices[-min(k, len(indices) - 1):]
            test_indices.extend(chosen)
            continue

        indices = group.index.tolist()
        n_test = min(k, len(indices) - 1)  # keep at least 1 in train
        if n_test <= 0:
            continue
        chosen = rng.choice(indices, size=n_test, replace=False)
        test_indices.extend(chosen.tolist())

    test_set = set(test_indices)
    train_df = rating_df.loc[~rating_df.index.isin(test_set)].reset_index(drop=True)
    test_df = rating_df.loc[rating_df.index.isin(test_set)].reset_index(drop=True)

    logger.info(f"Train: {len(train_df)} ratings, Test: {len(test_df)} ratings")
    return train_df, test_df


def build_interaction_matrix(
    df: pd.DataFrame,
    n_users: int,
    n_anime: int,
) -> csr_matrix:
    """Build a sparse user-item interaction matrix (ratings as values)."""
    return csr_matrix(
        (df["rating"].values, (df["user_idx"].values, df["anime_idx"].values)),
        shape=(n_users, n_anime),
    )


def sample_negatives(
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    n_anime: int,
    n_negatives: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """For each test interaction, sample n_negatives unseen anime.

    Returns a DataFrame with columns: user_idx, anime_idx, label (1=positive, 0=negative).
    Used for ranking evaluation: rank the positive among the negatives.
    """
    rng = np.random.default_rng(seed)

    # Build set of seen anime per user (train + test)
    all_df = pd.concat([train_df, test_df], ignore_index=True)
    user_seen: dict[int, set[int]] = {}
    for uid, grp in all_df.groupby("user_idx"):
        user_seen[uid] = set(grp["anime_idx"].tolist())

    rows: list[dict[str, int]] = []
    all_anime = set(range(n_anime))

    for _, row in test_df.iterrows():
        uid = int(row["user_idx"])
        pos_aid = int(row["anime_idx"])
        rows.append({"user_idx": uid, "anime_idx": pos_aid, "label": 1})

        unseen = list(all_anime - user_seen.get(uid, set()))
        n_neg = min(n_negatives, len(unseen))
        neg_anime = rng.choice(unseen, size=n_neg, replace=False)
        for nid in neg_anime:
            rows.append({"user_idx": uid, "anime_idx": int(nid), "label": 0})

    return pd.DataFrame(rows)


def preprocess_and_save(
    raw_dir: str = "data/raw",
    processed_dir: str = "data/processed",
    sample_n_users: int | None = 200000,
    min_ratings_per_user: int = 20,
    min_ratings_per_anime: int = 10,
    test_size: int = 5,
    negative_samples: int = 50,
    filter_recommendation_catalog: bool = True,
    catalog_min_score: float = 6.5,
    seed: int = 42,
) -> None:
    """Full preprocessing pipeline: load → filter → encode → split → save."""
    out = Path(processed_dir)
    out.mkdir(parents=True, exist_ok=True)

    anime_df, rating_df = load_raw(raw_dir, sample_n_users=sample_n_users, seed=seed)
    if filter_recommendation_catalog:
        anime_df, rating_df = filter_catalog(
            anime_df,
            rating_df,
            min_score=catalog_min_score,
        )
    rating_df = filter_sparse(rating_df, min_ratings_per_user, min_ratings_per_anime)
    rating_df = sample_users(rating_df, sample_n_users, seed)
    rating_df, user2idx, anime2idx = encode_ids(rating_df)

    n_users = len(user2idx)
    n_anime = len(anime2idx)

    train_df, test_df = leave_k_out_split(rating_df, k=test_size, seed=seed)
    eval_df = sample_negatives(test_df, train_df, n_anime, negative_samples, seed)

    # Filter anime metadata to only include anime present in our data.
    idx2anime = {v: k for k, v in anime2idx.items()}
    anime_in_data = set(anime2idx.keys())
    anime_meta = anime_df[anime_df["anime_id"].isin(anime_in_data)].copy()
    anime_meta["anime_idx"] = anime_meta["anime_id"].map(anime2idx)
    anime_meta = anime_meta.sort_values("anime_idx")

    # Save everything
    train_df.to_parquet(out / "train.parquet", index=False)
    test_df.to_parquet(out / "test.parquet", index=False)
    eval_df.to_parquet(out / "eval.parquet", index=False)
    anime_meta.to_parquet(out / "anime_meta.parquet", index=False)

    mappings = {
        "user2idx": user2idx,
        "anime2idx": anime2idx,
        "idx2user": {v: k for k, v in user2idx.items()},
        "idx2anime": idx2anime,
        "n_users": n_users,
        "n_anime": n_anime,
    }
    with open(out / "mappings.pkl", "wb") as f:
        pickle.dump(mappings, f)

    interaction_matrix = build_interaction_matrix(train_df, n_users, n_anime)
    from scipy.sparse import save_npz
    save_npz(out / "train_interactions.npz", interaction_matrix)

    logger.info(
        f"Preprocessing complete. Saved to {out}:\n"
        f"  {n_users} users, {n_anime} anime\n"
        f"  train: {len(train_df)}, test: {len(test_df)}, eval: {len(eval_df)}"
    )


if __name__ == "__main__":
    preprocess_and_save()
