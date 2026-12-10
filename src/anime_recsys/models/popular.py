"""Popularity baseline: the floor every personalised model must beat; cold-start fallback."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix


class Popular:
    name = "popular"

    def __init__(self) -> None:
        self.item_score: np.ndarray | None = None

    def fit(self, train: csr_matrix) -> Popular:
        # number of users who liked the item (not the sum of grades: one fan of 3 != 3 fans)
        self.item_score = np.asarray((train > 0).sum(axis=0), dtype=np.float32).ravel()
        return self

    def score(self, profiles: csr_matrix) -> np.ndarray:
        assert self.item_score is not None, "fit first"
        return np.broadcast_to(self.item_score, (profiles.shape[0], self.item_score.size)).copy()
