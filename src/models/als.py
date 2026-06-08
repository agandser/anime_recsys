"""ALS (Alternating Least Squares) model for candidate retrieval.

Uses the `implicit` library to learn user/item embeddings via
matrix factorization on the user-item interaction matrix.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from implicit.als import AlternatingLeastSquares
from loguru import logger
from scipy.sparse import csr_matrix


class ALSModel:
    """Wrapper around implicit.ALS for the candidate retrieval stage."""

    def __init__(
        self,
        factors: int = 128,
        regularization: float = 0.01,
        iterations: int = 15,
        use_gpu: bool = False,
        random_state: int = 42,
    ) -> None:
        self.model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            use_gpu=use_gpu,
            random_state=random_state,
        )
        self.interaction_matrix: csr_matrix | None = None

    def fit(self, interaction_matrix: csr_matrix) -> None:
        """Train ALS on a user-item interaction matrix.

        Parameters
        ----------
        interaction_matrix : sparse matrix of shape (n_users, n_items)
            Values can be ratings (will be used as confidence weights).
        """
        self.interaction_matrix = interaction_matrix
        logger.info(
            f"Training ALS: {interaction_matrix.shape[0]} users, "
            f"{interaction_matrix.shape[1]} items, "
            f"{interaction_matrix.nnz} interactions"
        )
        self.model.fit(interaction_matrix)
        logger.info("ALS training complete")

    def recommend(
        self,
        user_idx: int,
        top_k: int = 100,
        filter_already_liked: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Get top-K recommendations for a single user.

        Returns
        -------
        (anime_indices, scores) — both arrays of length top_k
        """
        if self.interaction_matrix is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        ids, scores = self.model.recommend(
            user_idx,
            self.interaction_matrix[user_idx],
            N=top_k,
            filter_already_liked_items=filter_already_liked,
        )
        return ids, scores

    def recommend_batch(
        self,
        user_indices: np.ndarray,
        top_k: int = 100,
        filter_already_liked: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batch recommendations for multiple users.

        Returns
        -------
        (ids_matrix, scores_matrix) — both of shape (n_users, top_k)
        """
        if self.interaction_matrix is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        ids, scores = self.model.recommend(
            user_indices,
            self.interaction_matrix[user_indices],
            N=top_k,
            filter_already_liked_items=filter_already_liked,
        )
        return ids, scores

    def score_pairs(
        self,
        user_indices: np.ndarray,
        anime_indices: np.ndarray,
    ) -> np.ndarray:
        """Score specific (user, anime) pairs. Used for ranker features."""
        scores = np.zeros(len(user_indices), dtype=np.float32)
        valid_mask = (
            (user_indices >= 0)
            & (user_indices < self.model.user_factors.shape[0])
            & (anime_indices >= 0)
            & (anime_indices < self.model.item_factors.shape[0])
        )
        if np.any(valid_mask):
            user_factors = self.model.user_factors[user_indices[valid_mask]]
            item_factors = self.model.item_factors[anime_indices[valid_mask]]
            scores[valid_mask] = np.sum(user_factors * item_factors, axis=1)
        return scores

    def get_user_embedding(self, user_idx: int) -> np.ndarray:
        return self.model.user_factors[user_idx]

    def get_item_embedding(self, item_idx: int) -> np.ndarray:
        return self.model.item_factors[item_idx]

    def save(self, path: str) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        with open(p / "als_model.pkl", "wb") as f:
            pickle.dump({"model": self.model, "interaction_matrix": self.interaction_matrix}, f)
        logger.info(f"ALS model saved to {p}")

    @classmethod
    def load(cls, path: str) -> ALSModel:
        p = Path(path)
        with open(p / "als_model.pkl", "rb") as f:
            data = pickle.load(f)
        instance = cls()
        instance.model = data["model"]
        instance.interaction_matrix = data["interaction_matrix"]
        logger.info(f"ALS model loaded from {p}")
        return instance
