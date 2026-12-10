"""Load the parquet lake into sparse user x item matrices.

Every split gets its own matrix (user_idx is contiguous inside a split):
    visible    ratings the model may use (all of train; fold-in part of val/test)
    holdout    {user_idx: {anime_idx: grade}} hidden positives we try to recover

Models never see holdout rows; the evaluation never sees anything else.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

COLUMNS = ["user_idx", "anime_idx", "rating", "label", "grade", "z", "is_holdout"]


@dataclass
class SplitData:
    split: str
    n_items: int
    users: np.ndarray            # user_idx present in this split, sorted
    rating: csr_matrix           # visible raw ratings 1..10
    grade: csr_matrix            # visible graded relevance 1..3 (disliked titles absent)
    z: csr_matrix                # visible user-normalised scores
    holdout: dict[int, dict[int, int]]
    seen: csr_matrix | None = None   # what to exclude from output; defaults to `rating`

    @property
    def n_users(self) -> int:
        return self.rating.shape[0]

    def holdout_matrix(self) -> csr_matrix:
        """Hidden positives as a sparse users x items matrix of grades."""
        rows, cols, vals = [], [], []
        for u, rel in self.holdout.items():
            rows.extend([u] * len(rel))
            cols.extend(rel.keys())
            vals.extend(rel.values())
        return csr_matrix((np.array(vals, np.float32), (rows, cols)),
                          shape=(self.n_users, self.n_items))

    def subset(self, rows: np.ndarray, name: str | None = None) -> SplitData:
        """Keep only the given user rows (re-indexed 0..len(rows)-1)."""
        rows = np.asarray(rows)
        remap = {int(r): k for k, r in enumerate(rows)}
        return SplitData(
            split=name or self.split, n_items=self.n_items, users=self.users[rows],
            rating=self.rating[rows], grade=self.grade[rows], z=self.z[rows],
            holdout={remap[u]: g for u, g in self.holdout.items() if u in remap},
            seen=None if self.seen is None else self.seen[rows],
        )

    @property
    def exclude(self) -> csr_matrix:
        return self.seen if self.seen is not None else self.rating

    def truncated(self, n: int, seed: int = 0) -> SplitData:
        """Simulate an anonymous visitor who told us only `n` random ratings.

        The model input keeps n visible ratings per user; everything else the user has
        seen is still excluded from the output (it is neither a hit nor a miss), and the
        hidden holdout positives stay the target.
        """
        rng = np.random.default_rng(seed)
        r = self.rating
        keep_rows, keep_cols = [], []
        for u in range(r.shape[0]):
            idx = r.indices[r.indptr[u] : r.indptr[u + 1]]
            if len(idx) > n:
                idx = rng.choice(idx, size=n, replace=False)
            keep_rows.extend([u] * len(idx))
            keep_cols.extend(idx.tolist())
        mask = csr_matrix(
            (np.ones(len(keep_rows), np.float32), (keep_rows, keep_cols)), shape=r.shape
        )

        def cut(m: csr_matrix) -> csr_matrix:
            out = csr_matrix(m.multiply(mask), dtype=np.float32)
            out.eliminate_zeros()
            out.sort_indices()
            return out

        # z can be exactly 0 for a kept item; carry it as a tiny value so it is not dropped
        z = self.z.copy()
        z.data[z.data == 0] = 1e-6
        return SplitData(
            split=f"{self.split}_short{n}", n_items=self.n_items, users=self.users,
            rating=cut(self.rating), grade=cut(self.grade), z=cut(z),
            holdout=self.holdout, seen=self.exclude,
        )

    def model_input(self, kind: str = "positives_graded") -> csr_matrix:
        """The interaction signal collaborative models are trained on.

        positives_graded  1..3 for positives, nothing for disliked titles (default)
        positives         binary positives
        watched           every rated title = 1 (exposure, incl. disliked)
        """
        if kind == "positives_graded":
            m = self.grade.copy()
        elif kind == "positives":
            m = self.grade.copy()
            m.data = (m.data > 0).astype(np.float32)
        elif kind == "watched":
            m = self.rating.copy()
            m.data = np.ones_like(m.data, dtype=np.float32)
        else:
            raise ValueError(f"unknown model input kind: {kind}")
        m.data = m.data.astype(np.float32)
        m.eliminate_zeros()
        return m


def _csr(df: pd.DataFrame, values: str, n_users: int, n_items: int, dtype) -> csr_matrix:
    m = csr_matrix(
        (df[values].to_numpy(dtype), (df["user_idx"].to_numpy(), df["anime_idx"].to_numpy())),
        shape=(n_users, n_items),
    )
    m.sort_indices()
    return m


def n_items_in_lake(lake: str | Path) -> int:
    items = pd.read_parquet(Path(lake) / "items", columns=["anime_idx"])
    return int(items["anime_idx"].max()) + 1


def load_split(
    lake: str | Path,
    split: str,
    max_users: int | None = None,
    seed: int = 42,
) -> SplitData:
    lake = Path(lake)
    n_items = n_items_in_lake(lake)
    df = pd.read_parquet(lake / "interactions" / f"split={split}", columns=COLUMNS)

    if max_users is not None:
        all_users = np.unique(df["user_idx"].to_numpy())
        if len(all_users) > max_users:
            rng = np.random.default_rng(seed)
            keep = np.sort(rng.choice(all_users, size=max_users, replace=False))
            df = df.loc[df["user_idx"].isin(keep)]

    # re-index users densely so matrices have no empty rows
    users, inv = np.unique(df["user_idx"].to_numpy(), return_inverse=True)
    df = df.assign(user_idx=inv.astype(np.int32))
    n_users = len(users)

    vis = df.loc[~df["is_holdout"]]
    hold = df.loc[df["is_holdout"] & (df["label"] == 1)]
    holdout: dict[int, dict[int, int]] = {}
    for u, a, g in zip(hold["user_idx"].to_numpy(), hold["anime_idx"].to_numpy(),
                       hold["grade"].to_numpy(), strict=True):
        holdout.setdefault(int(u), {})[int(a)] = int(g)

    # `grade` drops disliked titles (grade 0); use `rating` to mask everything already seen
    grade = vis.assign(grade=vis["grade"].astype(np.float32))
    return SplitData(
        split=split,
        n_items=n_items,
        users=users,
        rating=_csr(vis, "rating", n_users, n_items, np.float32),
        grade=_csr(grade, "grade", n_users, n_items, np.float32),
        z=_csr(vis, "z", n_users, n_items, np.float32),
        holdout=holdout,
    )
