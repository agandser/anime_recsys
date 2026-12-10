"""Common contract for every candidate model.

    fit(train)            learn from train users' visible interactions
    score(profiles)       relevance of every item for arbitrary profiles (fold-in)

`score` takes a user x item matrix, not user ids. This is what makes the same model
usable for test users it never saw, for anonymous visitors in the API and for the
ranker's candidate features — no retraining, no per-user embeddings table.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from scipy.sparse import csr_matrix


@runtime_checkable
class CandidateModel(Protocol):
    name: str

    def fit(self, train: csr_matrix) -> CandidateModel: ...

    def score(self, profiles: csr_matrix) -> np.ndarray:
        """Dense (n_profiles, n_items) float32 scores, higher = more relevant."""
        ...


def save_pickle(model: object, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: str | Path) -> object:
    with open(path, "rb") as f:
        return pickle.load(f)
