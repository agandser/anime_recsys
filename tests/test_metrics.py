"""Tests for evaluation metrics."""

from __future__ import annotations

import numpy as np

from src.evaluation.metrics import ap_at_k, hitrate_at_k, mrr_at_k, ndcg_at_k


class TestNDCG:
    def test_perfect_ranking(self) -> None:
        relevances = np.array([1, 1, 1, 0, 0])
        assert ndcg_at_k(relevances, 5) == 1.0

    def test_worst_ranking(self) -> None:
        relevances = np.array([0, 0, 1, 1, 1])
        score = ndcg_at_k(relevances, 5)
        assert 0 < score < 1

    def test_empty(self) -> None:
        assert ndcg_at_k(np.array([]), 5) == 0.0

    def test_no_relevant(self) -> None:
        assert ndcg_at_k(np.array([0, 0, 0]), 5) == 0.0


class TestMAP:
    def test_perfect(self) -> None:
        relevances = np.array([1, 1, 0, 0])
        assert ap_at_k(relevances, 4) == 1.0

    def test_no_relevant(self) -> None:
        assert ap_at_k(np.array([0, 0, 0]), 3) == 0.0


class TestHitRate:
    def test_hit(self) -> None:
        assert hitrate_at_k(np.array([0, 0, 1]), 3) == 1.0

    def test_miss(self) -> None:
        assert hitrate_at_k(np.array([0, 0, 1]), 2) == 0.0


class TestMRR:
    def test_first_position(self) -> None:
        assert mrr_at_k(np.array([1, 0, 0]), 3) == 1.0

    def test_second_position(self) -> None:
        assert mrr_at_k(np.array([0, 1, 0]), 3) == 0.5

    def test_no_relevant(self) -> None:
        assert mrr_at_k(np.array([0, 0, 0]), 3) == 0.0
