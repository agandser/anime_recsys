"""Tests for recommendation models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from src.models.als import ALSModel
from src.retrieval import (
    CandidateGenerator,
    ImplicitALSRetriever,
    NeuralEmbeddingRetriever,
    PopularRetriever,
)


@pytest.fixture
def small_data() -> dict:
    """Create minimal synthetic data for testing."""
    n_users, n_items = 50, 30
    rng = np.random.default_rng(42)

    # Random interactions
    rows, cols, vals = [], [], []
    for u in range(n_users):
        n_rated = rng.integers(5, 15)
        items = rng.choice(n_items, size=n_rated, replace=False)
        for item in items:
            rows.append(u)
            cols.append(item)
            vals.append(float(rng.integers(1, 11)))

    matrix = csr_matrix(
        (vals, (rows, cols)), shape=(n_users, n_items)
    )

    train_df = pd.DataFrame({
        "user_idx": rows,
        "anime_idx": cols,
        "rating": vals,
    })

    return {
        "matrix": matrix,
        "train_df": train_df,
        "n_users": n_users,
        "n_items": n_items,
    }


class TestALS:
    def test_fit_and_recommend(self, small_data: dict) -> None:
        model = ALSModel(factors=16, iterations=5)
        model.fit(small_data["matrix"])

        ids, scores = model.recommend(0, top_k=5)
        assert len(ids) == 5
        assert len(scores) == 5
        assert all(s >= scores[i + 1] for i, s in enumerate(scores[:-1]))

    def test_score_pairs(self, small_data: dict) -> None:
        model = ALSModel(factors=16, iterations=5)
        model.fit(small_data["matrix"])

        users = np.array([0, 1, 2])
        items = np.array([5, 10, 15])
        scores = model.score_pairs(users, items)
        assert scores.shape == (3,)

    def test_embeddings(self, small_data: dict) -> None:
        model = ALSModel(factors=16, iterations=5)
        model.fit(small_data["matrix"])

        user_emb = model.get_user_embedding(0)
        item_emb = model.get_item_embedding(0)
        assert user_emb.shape == (16,)
        assert item_emb.shape == (16,)


class TestLibraryRetrieval:
    def test_popular_retriever(self, small_data: dict) -> None:
        model = PopularRetriever()
        model.fit(small_data["train_df"], n_items=small_data["n_items"])

        ids, scores = model.recommend(0, top_k=5)
        assert len(ids) == 5
        assert len(scores) == 5
        assert all(s >= scores[i + 1] for i, s in enumerate(scores[:-1]))

    def test_candidate_generator(self, small_data: dict) -> None:
        als = ALSModel(factors=16, iterations=5)
        als.fit(small_data["matrix"])

        popular = PopularRetriever()
        popular.fit(small_data["train_df"], n_items=small_data["n_items"])

        generator = CandidateGenerator([
            ImplicitALSRetriever(als),
            popular,
        ])
        candidates = generator.recommend(0, top_k_per_model=5)
        scores = generator.score_candidates(candidates)

        assert set(scores) == {"als_score", "popular_score"}
        assert len(candidates) >= 5
        assert all(len(v) == len(candidates) for v in scores.values())

    def test_neural_embedding_retriever_roundtrip(self, small_data: dict, tmp_path) -> None:
        rng = np.random.default_rng(42)
        user_embeddings = rng.normal(size=(small_data["n_users"], 8)).astype(np.float32)
        item_embeddings = rng.normal(size=(small_data["n_items"], 8)).astype(np.float32)

        model = NeuralEmbeddingRetriever("content", user_embeddings, item_embeddings)
        ids, scores = model.recommend(0, top_k=5)

        assert len(ids) == 5
        assert len(scores) == 5
        assert all(s >= scores[i + 1] for i, s in enumerate(scores[:-1]))

        model.save(str(tmp_path))
        loaded = NeuralEmbeddingRetriever.load(str(tmp_path))
        pair_scores = loaded.score_pairs(np.array([0, 1]), np.array([2, 3]))

        assert loaded.name == "content"
        assert pair_scores.shape == (2,)
