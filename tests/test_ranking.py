from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from anime_recsys.data.matrices import SplitData
from anime_recsys.models.popular import Popular
from anime_recsys.ranking.context import ItemContext
from anime_recsys.ranking.features import Source, build_frame, drop_source_cols
from anime_recsys.ranking.train import drop_source, rank_frame

N_ITEMS = 6


class FixedScores:
    """Model stub that prefers a fixed item order regardless of profile."""

    def __init__(self, prefs):
        self.prefs = np.asarray(prefs, np.float32)

    def score(self, profiles):
        return np.tile(self.prefs, (profiles.shape[0], 1))


def _ctx() -> ItemContext:
    feats = pd.DataFrame({"item_log_n_ratings": np.arange(N_ITEMS, dtype=float)},
                         index=np.arange(N_ITEMS))
    one = lambda rows, cols, shape: csr_matrix(  # noqa: E731
        (np.ones(len(rows), np.float32), (rows, cols)), shape=shape)
    return ItemContext(
        anime_ids=np.arange(100, 100 + N_ITEMS),
        item_features=feats,
        studio=one([0, 1, 2, 3, 4, 5], [0, 0, 1, 1, 2, 2], (N_ITEMS, 3)),
        director=one([0, 3], [0, 0], (N_ITEMS, 1)),
        franchise=one([0, 1, 2, 3, 4, 5], [0, 0, 1, 2, 3, 4], (N_ITEMS, 5)),
        prequel=one([1], [0], (N_ITEMS, N_ITEMS)),     # item 0 is the prequel of item 1
    )


def _split() -> SplitData:
    rating = csr_matrix(np.array([[9, 0, 0, 0, 0, 0], [0, 0, 0, 8, 2, 0]], np.float32))
    grade = csr_matrix(np.array([[3, 0, 0, 0, 0, 0], [0, 0, 0, 2, 0, 0]], np.float32))
    z = rating.copy()
    z.data = np.array([1.5, 1.0, -1.0], np.float32)
    return SplitData("val", N_ITEMS, np.array([0, 1]), rating, grade, z,
                     holdout={0: {1: 2}, 1: {5: 1}})


def test_pool_is_union_of_source_tops_with_all_scores_and_labels():
    data = _split()
    sources = [Source("a", FixedScores([0, 5, 4, 3, 2, 1]), "graded", 1),
               Source("b", FixedScores([0, 1, 2, 3, 4, 5]), "graded", 1)]
    f = build_frame(data, sources, _ctx())
    u0 = f[f.user == 0].set_index("anime_idx")
    assert set(u0.index) == {1, 5}               # a's top-1 = 1, b's top-1 = 5
    assert u0.loc[1, "b_score"] == 1.0           # b scored item 1 although a nominated it
    assert u0.loc[1, "label"] == 2 and u0.loc[5, "label"] == 0
    assert u0.loc[1, "n_sources"] == 1
    # user 0 rated item 0 (z=1.5), item 0 is the prequel of item 1 and in the same franchise
    assert u0.loc[1, "prequel_n_rated"] == 1 and u0.loc[1, "prequel_mean_z"] == 1.5
    assert u0.loc[1, "franchise_mean_z"] == 1.5 and u0.loc[1, "studio_n_rated"] == 1
    # seen items never enter the pool
    u1 = f[f.user == 1]
    assert not set(u1.anime_idx) & {3, 4}


def test_drop_source_removes_features_and_sole_nominations():
    data = _split()
    sources = [Source("a", FixedScores([0, 5, 4, 3, 2, 1]), "graded", 1),
               Source("b", FixedScores([0, 1, 2, 3, 4, 5]), "graded", 1)]
    f = build_frame(data, sources, _ctx())
    g = drop_source(f, "a")
    assert not any(c.startswith("a_") for c in g.columns)
    assert set(g[g.user == 0].anime_idx) == {5}
    assert drop_source_cols(list(f.columns), "a") == [c for c in f.columns
                                                     if not c.startswith("a_")]


def test_ranker_learns_on_synthetic_pool():
    pytest.importorskip("catboost")
    from anime_recsys.ranking.train import fit_ranker

    rng = np.random.default_rng(0)
    rows = []
    for u in range(200):
        for i in range(10):
            x = rng.normal()
            rows.append({"user": u, "anime_idx": i, "signal": x, "noise": rng.normal(),
                         "label": int(x + 0.7 * rng.normal() > 1.0)})
    df = pd.DataFrame(rows)
    params = {"loss_function": "YetiRank", "iterations": 50, "depth": 3, "task_type": "CPU",
              "random_seed": 0}
    from anime_recsys.ranking.train import feature_importance

    model = fit_ranker(df, ["signal", "noise"], params, share=0.2, seed=0)
    imp = feature_importance(model, df, ["signal", "noise"], seed=0)
    assert imp["signal"] > imp["noise"]
    ranked = rank_frame(df, df["signal"].to_numpy(), k=3)
    assert len(ranked[0]) == 3


def test_popular_source_works_in_frame():
    data = _split()
    pop = Popular().fit(csr_matrix(np.eye(N_ITEMS, dtype=np.float32)))
    f = build_frame(data, [Source("popular", pop, "graded", 2)], _ctx())
    assert {"popular_score", "popular_rank", "user_n_rated", "item_log_n_ratings"} <= set(f.columns)
