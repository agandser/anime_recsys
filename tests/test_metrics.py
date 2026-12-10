import numpy as np
import pytest

from anime_recsys.evaluation.metrics import (
    catalog_coverage,
    evaluate,
    ndcg_at_k,
    recall_at_k,
)


def test_ndcg_perfect_and_order():
    rel = {1: 3, 2: 1}
    assert ndcg_at_k([1, 2, 9], rel, 10) == pytest.approx(1.0)
    assert ndcg_at_k([2, 1, 9], rel, 10) < 1.0


def test_ndcg_penalises_items_missed_by_retrieval():
    # v1 bug: computing IDCG from retrieved items only would give 1.0 here.
    rel = {1: 1, 2: 1, 3: 1}
    retrieved_only_one = [1, 50, 51]
    assert ndcg_at_k(retrieved_only_one, rel, 10) < 0.5


def test_recall_is_capped_by_k():
    rel = {i: 1 for i in range(50)}
    assert recall_at_k(list(range(10)), rel, 10) == 1.0


def test_users_without_ranking_count_as_zero():
    res = evaluate({1: [5]}, {1: {5: 1}, 2: {7: 1}}, ks=(10,))
    assert res["n_users"] == 2
    assert res["hitrate@10"] == 0.5


def test_coverage():
    assert catalog_coverage({1: [0, 1], 2: [1, 2]}, n_items=10, k=2) == 0.3
    assert catalog_coverage({}, n_items=0, k=2) == 0.0
    assert np.isfinite(catalog_coverage({1: [0]}, 4, 1))
