"""Full-catalog ranking metrics.

The v1 project computed NDCG inside the retrieved candidate pool: a relevant title the
retrieval stage missed simply disappeared from the denominator, which inflated every
number. Here the ideal ranking is always built from *all* holdout positives of the user,
so a miss anywhere in the pipeline costs the score it should.

Inputs are per-user:
    ranked     item ids in the order the system shows them (already excludes seen items)
    relevant   {item_id: grade} for holdout positives (grade >= 1)
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np


def _dcg(gains: np.ndarray) -> float:
    if gains.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, gains.size + 2))
    return float(np.sum((2.0**gains - 1.0) * discounts))


def ndcg_at_k(ranked: Sequence[int], relevant: Mapping[int, int], k: int) -> float:
    """Graded NDCG@k; IDCG uses every relevant item, not only the retrieved ones."""
    if not relevant:
        return 0.0
    gains = np.array([relevant.get(i, 0) for i in ranked[:k]], dtype=float)
    ideal = np.sort(np.fromiter(relevant.values(), dtype=float))[::-1][:k]
    idcg = _dcg(ideal)
    return _dcg(gains) / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: Sequence[int], relevant: Mapping[int, int] | set[int], k: int) -> float:
    """Share of relevant items found in top-k, capped by k so a perfect list scores 1."""
    if not relevant:
        return 0.0
    hits = sum(1 for i in ranked[:k] if i in relevant)
    return hits / min(len(relevant), k)


def hitrate_at_k(ranked: Sequence[int], relevant: Mapping[int, int] | set[int], k: int) -> float:
    return float(any(i in relevant for i in ranked[:k]))


def mrr_at_k(ranked: Sequence[int], relevant: Mapping[int, int] | set[int], k: int) -> float:
    for pos, i in enumerate(ranked[:k], start=1):
        if i in relevant:
            return 1.0 / pos
    return 0.0


def evaluate(
    rankings: Mapping[int, Sequence[int]],
    relevance: Mapping[int, Mapping[int, int]],
    ks: Iterable[int] = (10, 20, 100),
) -> dict[str, float]:
    """Mean metrics over users that have at least one relevant holdout item.

    Users without a ranking are counted with zero (a crash or empty output is a miss).
    """
    users = [u for u, rel in relevance.items() if rel]
    out: dict[str, float] = {"n_users": float(len(users))}
    for k in ks:
        nd, rc, hr, mr = [], [], [], []
        for u in users:
            ranked = rankings.get(u, [])
            rel = relevance[u]
            nd.append(ndcg_at_k(ranked, rel, k))
            rc.append(recall_at_k(ranked, rel, k))
            hr.append(hitrate_at_k(ranked, rel, k))
            mr.append(mrr_at_k(ranked, rel, k))
        out[f"ndcg@{k}"] = float(np.mean(nd)) if nd else 0.0
        out[f"recall@{k}"] = float(np.mean(rc)) if rc else 0.0
        out[f"hitrate@{k}"] = float(np.mean(hr)) if hr else 0.0
        out[f"mrr@{k}"] = float(np.mean(mr)) if mr else 0.0
    return out


def catalog_coverage(rankings: Mapping[int, Sequence[int]], n_items: int, k: int) -> float:
    """Share of the catalog that appears in at least one user's top-k."""
    shown = {i for ranked in rankings.values() for i in ranked[:k]}
    return len(shown) / n_items if n_items else 0.0


def novelty_at_k(
    rankings: Mapping[int, Sequence[int]], item_popularity: np.ndarray, k: int
) -> float:
    """Mean self-information -log2(p(item)) of recommended items; higher = less mainstream."""
    p = item_popularity / item_popularity.sum()
    vals = [
        -np.log2(max(p[i], 1e-12)) for ranked in rankings.values() for i in ranked[:k]
    ]
    return float(np.mean(vals)) if vals else 0.0
