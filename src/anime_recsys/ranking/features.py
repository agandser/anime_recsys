"""Candidate pool + ranker features, built batch-by-batch over users.

For each user in a split:
  1. every source scores the whole catalog (seen titles masked);
  2. the pool is the union of each source's top-N;
  3. every candidate gets every source's score and rank (a title retrieved by EASE still
     has a MultiVAE opinion), plus user, item and user x item cross features.

Cross features use membership matrices: profile (users x items) @ studio (items x studios)
gives per-user studio sums; multiplying back by studioᵀ spreads them to every item. One
matmul per batch instead of a Python loop over (user, item) pairs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from anime_recsys.data.matrices import SplitData
from anime_recsys.ranking.context import ItemContext

INPUTS: dict[str, Callable[[SplitData], csr_matrix]] = {
    "graded": lambda d: d.model_input("positives_graded"),
    "positives": lambda d: d.model_input("positives"),
    "rating": lambda d: d.rating,
    "z": lambda d: d.z,
}


@dataclass
class Source:
    name: str
    model: object            # anything with .score(csr) -> (n, n_items)
    input: str               # key of INPUTS
    top_n: int


def _ranks(scores: np.ndarray) -> np.ndarray:
    """1-based descending rank of every item in every row."""
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty_like(order)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, scores.shape[1] + 1)
    return ranks.astype(np.float32)


def _affinity(z: csr_matrix, binary: csr_matrix, groups: csr_matrix
              ) -> tuple[np.ndarray, np.ndarray]:
    """Mean user z and count of rated titles sharing a group with each item.

    (users x items) @ (items x groups) @ (groups x items): all sparse, one dense result
    of batch x n_items at the end.
    """
    s = np.asarray((z @ groups @ groups.T).todense(), dtype=np.float32)
    c = np.asarray((binary @ groups @ groups.T).todense(), dtype=np.float32)
    mean = np.divide(s, c, out=np.zeros_like(s), where=c > 0)
    return mean, c


def _user_features(d: SplitData) -> pd.DataFrame:
    r = d.rating
    n = np.diff(r.indptr).astype(np.float32)
    sums = np.asarray(r.sum(axis=1)).ravel()
    sq = np.asarray(r.multiply(r).sum(axis=1)).ravel()
    mean = np.divide(sums, n, out=np.zeros_like(sums), where=n > 0)
    var = np.divide(sq, n, out=np.zeros_like(sq), where=n > 0) - mean**2
    pos = np.diff(d.grade.indptr).astype(np.float32)
    return pd.DataFrame({
        "user_n_rated": n,
        "user_log_n_rated": np.log1p(n),
        "user_mean_rating": mean,
        "user_std_rating": np.sqrt(np.clip(var, 0, None)),
        "user_positive_share": np.divide(pos, n, out=np.zeros_like(pos), where=n > 0),
    })


def build_frame(
    data: SplitData,
    sources: list[Source],
    ctx: ItemContext,
    with_labels: bool = True,
    batch_size: int = 1024,
    user_offset: int = 0,
    allowed: np.ndarray | None = None,
) -> pd.DataFrame:
    """Candidate rows for every user of `data` with features (and graded labels).

    `user` in the output is `user_offset + row index in data`, so frames from several
    variants of a split (full / truncated profiles) can be concatenated without clashes.
    `allowed` (bool over anime_idx) is the serving-time filter: disallowed titles are
    treated like seen ones, so every source's top-N is filled with allowed titles only.
    """
    inputs = {s.input: INPUTS[s.input](data) for s in sources}
    holdout = data.holdout_matrix() if with_labels else None
    users_df = _user_features(data)
    item_df = ctx.item_features
    frames = []
    for start in range(0, data.n_users, batch_size):
        end = min(start + batch_size, data.n_users)
        seen = data.exclude[start:end]
        seen_rows = np.repeat(np.arange(end - start), np.diff(seen.indptr))

        scores, ranks, in_top = {}, {}, {}
        pool = np.zeros((end - start, data.n_items), dtype=bool)
        for s in sources:
            sc = np.asarray(s.model.score(inputs[s.input][start:end]), dtype=np.float32)
            sc[seen_rows, seen.indices] = -np.inf
            if allowed is not None:
                sc[:, ~allowed] = -np.inf
            rk = _ranks(sc)
            top = (rk <= s.top_n) & np.isfinite(sc)
            pool |= top
            scores[s.name], ranks[s.name], in_top[s.name] = sc, rk, top

        u, i = np.nonzero(pool)
        cols: dict[str, np.ndarray] = {"user": (u + start + user_offset).astype(np.int64),
                                       "anime_idx": i.astype(np.int32)}
        for s in sources:
            sc = scores[s.name][u, i]
            cols[f"{s.name}_score"] = np.where(np.isfinite(sc), sc, np.nan)
            cols[f"{s.name}_rank"] = ranks[s.name][u, i]
            cols[f"{s.name}_in_top"] = in_top[s.name][u, i].astype(np.int8)
        cols["n_sources"] = sum(cols[f"{s.name}_in_top"] for s in sources).astype(np.int8)

        # user x item cross features from the visible profile
        z = data.z[start:end]
        binary = data.rating[start:end].copy()
        binary.data[:] = 1.0
        for name, groups in (("studio", ctx.studio), ("director", ctx.director),
                             ("franchise", ctx.franchise)):
            mean, cnt = _affinity(z, binary, groups)
            cols[f"{name}_mean_z"] = mean[u, i]
            cols[f"{name}_n_rated"] = cnt[u, i]
        pre_cnt = np.asarray((binary @ ctx.prequel.T).toarray(), dtype=np.float32)
        pre_z = np.asarray((z @ ctx.prequel.T).toarray(), dtype=np.float32)
        cols["prequel_n_rated"] = pre_cnt[u, i]
        cols["prequel_mean_z"] = np.divide(pre_z[u, i], pre_cnt[u, i],
                                           out=np.zeros(len(u), np.float32),
                                           where=pre_cnt[u, i] > 0)

        frame = pd.DataFrame(cols)
        frame = frame.join(users_df.iloc[u + start].reset_index(drop=True))
        frame = frame.join(item_df.iloc[i].reset_index(drop=True))
        if with_labels:
            frame["label"] = np.asarray(holdout[start:end][u, i], dtype=np.int8).ravel()
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in ("user", "anime_idx", "label")]


def drop_source_cols(columns: list[str], name: str) -> list[str]:
    return [c for c in columns if not c.startswith(f"{name}_")]
