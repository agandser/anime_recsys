"""Evaluation protocol shared by every model and by the final ranker.

For each val/test user: score the visible fold-in profile, remove everything the user
has already rated, take top-K over the *whole catalog*, compare with hidden positives.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
from scipy.sparse import csr_matrix

from anime_recsys.data.matrices import SplitData
from anime_recsys.evaluation.metrics import catalog_coverage, evaluate, novelty_at_k

ScoreFn = Callable[[csr_matrix], np.ndarray]


def top_k_unseen(scores: np.ndarray, seen: csr_matrix, k: int) -> np.ndarray:
    """Row-wise top-k item indices after masking seen items with -inf."""
    scores = scores.astype(np.float32, copy=True)
    rows = np.repeat(np.arange(seen.shape[0]), np.diff(seen.indptr))
    scores[rows, seen.indices] = -np.inf
    part = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    order = np.take_along_axis(scores, part, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(part, order, axis=1)


def rank_split(
    score_fn: ScoreFn,
    data: SplitData,
    model_input: csr_matrix,
    k: int = 100,
    batch_size: int = 2048,
) -> dict[int, list[int]]:
    rankings: dict[int, list[int]] = {}
    for start in range(0, data.n_users, batch_size):
        end = min(start + batch_size, data.n_users)
        scores = score_fn(model_input[start:end])
        top = top_k_unseen(scores, data.exclude[start:end], k)
        for offset, row in enumerate(top):
            rankings[start + offset] = row.tolist()
    return rankings


def evaluate_model(
    score_fn: ScoreFn,
    data: SplitData,
    model_input: csr_matrix,
    item_popularity: np.ndarray,
    ks: Iterable[int] = (10, 20, 100),
) -> dict[str, float]:
    ks = tuple(ks)
    rankings = rank_split(score_fn, data, model_input, k=max(ks))
    result = evaluate(rankings, data.holdout, ks=ks)
    result["coverage@10"] = catalog_coverage(rankings, data.n_items, 10)
    result["novelty@10"] = novelty_at_k(rankings, item_popularity, 10)
    return result
