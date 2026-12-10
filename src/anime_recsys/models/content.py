"""Content signals: what a title *is*, independent of who watched it.

Two embeddings per title:

* text   multilingual-e5 over "title + genres + synopsis". Multilingual on purpose: users
         type queries in Russian, synopses are in English; e5 maps both into one space.
* tags   TF-IDF over the clean weighted taxonomy -> truncated SVD. Captures "dark
         psychological seinen with unreliable narrator" style similarity.

Roles in the system (and why their offline profile-NDCG is not the whole story):

1. profile retrieval  score(profile) = cosine(item, rating-weighted profile centroid),
                      a weak but *orthogonal* candidate source and ranker feature;
2. query retrieval    free-text plot request -> nearest titles (FAISS), evaluated
                      separately on a query benchmark, not on held-out ratings;
3. cold start         titles nobody rated yet still have text and tags.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger
from scipy.sparse import csr_matrix

E5_MODEL = "intfloat/multilingual-e5-base"


def _l2norm(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.maximum(n, 1e-12)).astype(np.float32)


def title_documents(catalog: pd.DataFrame) -> list[str]:
    docs = []
    for row in catalog.itertuples():
        genres = ", ".join(row.genres) if len(row.genres) else ""
        title = row.title_english if isinstance(row.title_english, str) else row.title
        docs.append(f"passage: {title}. Genres: {genres}. {row.synopsis}".strip())
    return docs


def search_documents(catalog: pd.DataFrame, anilist_tags: pd.DataFrame | None = None,
                     passage_prefix: str = "", min_rank: int | None = 60,
                     max_themes: int = 8) -> list[str]:
    """Documents for plot search: title + genres + synopsis, optionally followed by the
    title's strongest AniList themes ("Themes: revenge, time travel"). Themes put the
    words people actually use in queries into short or vague synopses."""
    docs = [d.removeprefix("passage: ") for d in title_documents(catalog)]
    if anilist_tags is not None and min_rank is not None:
        top = (anilist_tags.loc[anilist_tags["rank"] >= min_rank]
               .sort_values("rank", ascending=False)
               .groupby("anime_id")["tag"].apply(lambda s: ", ".join(s.head(max_themes))))
        themes = catalog["anime_id"].map(top).fillna("")
        docs = [f"{d} Themes: {t}." if t else d for d, t in zip(docs, themes, strict=True)]
    return [passage_prefix + d for d in docs]


def popularity_stats(catalog: pd.DataFrame) -> tuple[float, float]:
    """Mean / std of log AniList popularity over searchable titles (search score prior)."""
    searchable = catalog.loc[has_synopsis_mask(catalog) & ~catalog["is_adult"].astype(bool)]
    pop = np.log1p(searchable["anilist_popularity"].fillna(0).to_numpy(np.float64))
    return float(pop.mean()), float(pop.std())


def has_synopsis_mask(catalog: pd.DataFrame, min_synopsis_chars: int = 80) -> np.ndarray:
    """Titles whose text embedding actually describes the plot.

    Without a synopsis the embedding is just "title + genres", and such obscure entries
    win plot queries on spurious title-word overlap (measured: they filled the top of
    most Russian queries). Plot search requires a synopsis; other paths do not.
    """
    return (catalog["synopsis"].fillna("").str.len() >= min_synopsis_chars).to_numpy()


def encode_texts(texts: list[str], model_name: str = E5_MODEL, batch_size: int = 64,
                 device: str | None = None, max_seq_length: int | None = None,
                 fp16: bool = False) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    if max_seq_length:
        model.max_seq_length = min(model.max_seq_length, max_seq_length)
    if fp16 and model.device.type == "cuda":
        model.half()
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                       show_progress_bar=True, convert_to_numpy=True)
    return emb.astype(np.float32)


def tag_embeddings(tags: pd.DataFrame, anime_ids: np.ndarray, dim: int = 128,
                   seed: int = 42) -> np.ndarray:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfTransformer

    pos = {int(a): i for i, a in enumerate(anime_ids)}
    t = tags.loc[tags["anime_id"].isin(pos)]
    vocab = {tag: j for j, tag in enumerate(sorted(t["tag"].unique()))}
    m = csr_matrix(
        (t["weight"].to_numpy(np.float32),
         (t["anime_id"].map(pos).to_numpy(), t["tag"].map(vocab).to_numpy())),
        shape=(len(anime_ids), len(vocab)),
    )
    tfidf = TfidfTransformer(sublinear_tf=False).fit_transform(m)
    svd = TruncatedSVD(n_components=min(dim, len(vocab) - 1), random_state=seed)
    emb = svd.fit_transform(tfidf)
    logger.info(f"tag SVD: {len(vocab)} tags -> {emb.shape[1]} dims, "
                f"explained var={svd.explained_variance_ratio_.sum():.2f}")
    return _l2norm(emb)


class ContentProfileModel:
    """Score items by cosine to a rating-weighted centroid of the profile.

    Weights come from the user's z-normalised feeling about each title: liked titles
    pull the centroid towards them, disliked ones push it away.
    """

    def __init__(self, name: str, item_emb: np.ndarray) -> None:
        self.name = name
        self.item_emb = _l2norm(item_emb)

    def fit(self, train: csr_matrix) -> ContentProfileModel:  # nothing to learn
        return self

    def score(self, profiles: csr_matrix) -> np.ndarray:
        """`profiles` holds signed weights (e.g. z-scores or rating - 5.5)."""
        centroid = profiles @ self.item_emb
        return (_l2norm(np.asarray(centroid)) @ self.item_emb.T).astype(np.float32)
