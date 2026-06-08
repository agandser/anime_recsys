"""Build lightweight content embeddings from anime metadata."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

TEXT_COLUMNS = [
    "title",
    "name",
    "alternative_title",
    "title_english",
    "title_synonyms",
    "synopsis",
    "anilist_title_romaji",
    "anilist_title_english",
    "type",
    "year",
    "score",
    "genre",
    "genres",
    "genres_detailed",
    "anilist_genres",
    "anilist_tags",
    "source",
    "studio",
    "producer",
    "licensor",
    "background",
    "related",
]


def build_item_documents(anime_meta: pd.DataFrame) -> pd.Series:
    """Create one text document per anime from available MAL metadata."""
    docs = []
    for _, row in anime_meta.iterrows():
        parts = []
        for col in TEXT_COLUMNS:
            if col not in row or pd.isna(row[col]):
                continue
            value = str(row[col])
            if value.lower() in {"none", "nan", "unknown"}:
                continue
            parts.append(value)
        text = " ".join(parts)
        text = re.sub(r"https?://\S+", " ", text)
        text = re.sub(r"[^\w\s,.-]", " ", text, flags=re.UNICODE)
        docs.append(re.sub(r"\s+", " ", text).strip())
    return pd.Series(docs, index=anime_meta["anime_idx"].astype(int))


def fit_item_content_embeddings(
    anime_meta: pd.DataFrame,
    n_items: int,
    n_components: int = 128,
    min_df: int = 2,
) -> np.ndarray:
    """Fit TF-IDF + SVD item embeddings in internal anime_idx order."""
    docs = build_item_documents(anime_meta).reindex(range(n_items), fill_value="")
    vectorizer = TfidfVectorizer(
        min_df=min_df,
        max_df=0.8,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b\w[\w.-]+\b",
        strip_accents="unicode",
    )
    tfidf = vectorizer.fit_transform(docs)
    n_components = min(n_components, max(2, min(tfidf.shape) - 1))
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    item_embeddings = svd.fit_transform(tfidf).astype(np.float32)
    return normalize(item_embeddings).astype(np.float32)


def fit_item_sentence_embeddings(
    anime_meta: pd.DataFrame,
    n_items: int,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 128,
    device: str | None = None,
) -> np.ndarray:
    """Encode anime documents with a pretrained SentenceTransformer model."""
    from sentence_transformers import SentenceTransformer

    docs = build_item_documents(anime_meta).reindex(range(n_items), fill_value="")
    model = SentenceTransformer(model_name, device=device)
    item_embeddings = model.encode(
        docs.tolist(),
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return item_embeddings.astype(np.float32)


def build_user_content_embeddings(
    train_df: pd.DataFrame,
    item_embeddings: np.ndarray,
    n_users: int,
) -> np.ndarray:
    """Represent each user by a rating-weighted average of content item embeddings."""
    dim = item_embeddings.shape[1]
    user_embeddings = np.zeros((n_users, dim), dtype=np.float32)
    weights_sum = np.zeros(n_users, dtype=np.float32)

    item_idx = train_df["anime_idx"].to_numpy(dtype=np.int64)
    user_idx = train_df["user_idx"].to_numpy(dtype=np.int64)
    weights = np.maximum(train_df["rating"].to_numpy(dtype=np.float32) - 5.0, 0.5)

    np.add.at(user_embeddings, user_idx, item_embeddings[item_idx] * weights[:, None])
    np.add.at(weights_sum, user_idx, weights)
    nonzero = weights_sum > 0
    user_embeddings[nonzero] /= weights_sum[nonzero, None]
    return normalize(user_embeddings).astype(np.float32)


def reduce_text_embeddings(
    item_embeddings: np.ndarray,
    user_embeddings: np.ndarray,
    n_components: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Project text embeddings to compact ranker features."""
    n_components = min(n_components, item_embeddings.shape[1], item_embeddings.shape[0] - 1)
    reducer = TruncatedSVD(n_components=n_components, random_state=42)
    item_reduced = reducer.fit_transform(item_embeddings).astype(np.float32)
    user_reduced = reducer.transform(user_embeddings).astype(np.float32)
    return (
        normalize(item_reduced).astype(np.float32),
        normalize(user_reduced).astype(np.float32),
    )


def save_content_retriever(
    output_dir: str | Path,
    user_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "embeddings.npz",
        name=np.array("content"),
        user_embeddings=user_embeddings,
        item_embeddings=item_embeddings,
    )


def save_text_semantic_features(
    output_dir: str | Path,
    user_embeddings: np.ndarray,
    item_embeddings: np.ndarray,
    user_ranker_embeddings: np.ndarray,
    item_ranker_embeddings: np.ndarray,
    model_name: str,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "semantic_embeddings.npz",
        name=np.array("text_semantic"),
        model_name=np.array(model_name),
        user_embeddings=user_embeddings.astype(np.float32),
        item_embeddings=item_embeddings.astype(np.float32),
        user_ranker_embeddings=user_ranker_embeddings.astype(np.float32),
        item_ranker_embeddings=item_ranker_embeddings.astype(np.float32),
    )


def save_content_matrix(output_dir: str | Path, anime_meta: pd.DataFrame) -> None:
    """Save raw TF-IDF matrix for later interpretation/debug if needed."""
    output = Path(output_dir)
    docs = build_item_documents(anime_meta).sort_index()
    vectorizer = TfidfVectorizer(
        min_df=2,
        max_df=0.8,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b\w[\w.-]+\b",
        strip_accents="unicode",
    )
    save_npz(output / "tfidf_matrix.npz", vectorizer.fit_transform(docs))
