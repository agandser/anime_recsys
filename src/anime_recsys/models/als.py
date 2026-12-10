"""Implicit ALS (Hu, Koren, Volinsky 2008) with exact fold-in for unseen profiles.

Training uses the `implicit` library. Confidence c_ui = 1 + alpha * w_ui, where w is the
graded positive signal, preference p_ui = 1 for observed items.

Fold-in: item factors Y are frozen and the user vector is the closed-form solution of
the same weighted least squares the trainer solves:

    (YᵀY + Yᵀ(C_u - I)Y + λI) x_u = Yᵀ C_u p_u

so a test user or an anonymous visitor gets exactly the vector training would give them.
"""

from __future__ import annotations

import numpy as np
from loguru import logger
from scipy.sparse import csr_matrix


class ALS:
    name = "als"

    def __init__(
        self,
        factors: int = 128,
        regularization: float = 0.05,
        iterations: int = 15,
        alpha: float = 10.0,
        seed: int = 42,
    ) -> None:
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.alpha = alpha
        self.seed = seed
        self.item_factors: np.ndarray | None = None
        self._yty: np.ndarray | None = None

    def _confidence(self, m: csr_matrix) -> csr_matrix:
        c = m.copy().astype(np.float32)
        c.data = 1.0 + self.alpha * c.data
        return c

    def fit(self, train: csr_matrix) -> ALS:
        from implicit.cpu.als import AlternatingLeastSquares

        model = AlternatingLeastSquares(
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            random_state=self.seed,
            calculate_training_loss=False,
        )
        from threadpoolctl import threadpool_limits

        logger.info(f"ALS: {train.shape}, nnz={train.nnz:,}, factors={self.factors}")
        # implicit parallelises over users itself; a multi-threaded BLAS underneath
        # oversubscribes the CPU and makes training several times slower.
        with threadpool_limits(1, "blas"):
            model.fit(self._confidence(train), show_progress=True)
        self.item_factors = np.asarray(model.item_factors, dtype=np.float32)
        self._yty = self.item_factors.T @ self.item_factors
        return self

    def user_vectors(self, profiles: csr_matrix) -> np.ndarray:
        assert self.item_factors is not None and self._yty is not None, "fit first"
        Y = self.item_factors
        C = self._confidence(profiles)
        k = Y.shape[1]
        reg = self.regularization * np.eye(k, dtype=np.float32)
        out = np.zeros((profiles.shape[0], k), dtype=np.float32)
        for u in range(profiles.shape[0]):
            start, end = C.indptr[u], C.indptr[u + 1]
            if start == end:
                continue
            idx = C.indices[start:end]
            c = C.data[start:end]
            Yu = Y[idx]
            A = self._yty + (Yu.T * (c - 1.0)) @ Yu + reg
            b = Yu.T @ c
            out[u] = np.linalg.solve(A, b)
        return out

    def score(self, profiles: csr_matrix) -> np.ndarray:
        assert self.item_factors is not None
        return self.user_vectors(profiles) @ self.item_factors.T
