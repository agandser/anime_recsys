"""Turn the ratings a visitor typed in into the same matrices the models were trained on.

The ETL defines labels on the *visible* part of a profile (data/etl.py::add_labels);
an anonymous visitor's whole input is visible, so the same formula applies:

    z      = (rating - user mean) / user std   (population std, 0 if std == 0)
    label  = rating >= positive_threshold
    grade  = label * (1 + [z > c1] + [z > c2])        cutoffs from configs: c = (0, 1)

Training/serving skew is the classic way to lose offline quality in production, so this
is a pure function with a test that pins it to the ETL definition.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from anime_recsys.config import LabelConfig
from anime_recsys.data.matrices import SplitData


def profile_split(
    ratings: dict[int, float],
    vocab_pos: dict[int, int],
    n_items: int,
    labels: LabelConfig,
) -> SplitData:
    """One-user SplitData from {anime_id: rating 1..10}; ids outside the vocabulary are
    dropped here (collaborative models cannot read them) but stay in the caller's
    exclusion list."""
    known = [(vocab_pos[a], float(r)) for a, r in ratings.items() if a in vocab_pos]
    cols = np.array([c for c, _ in known], dtype=np.int64)
    r = np.array([v for _, v in known], dtype=np.float32)

    if len(r):
        mean, std = float(r.mean()), float(r.std())
        z = (r - mean) / std if std > 0 else np.zeros_like(r)
    else:
        z = np.zeros(0, np.float32)
    label = (r >= labels.positive_threshold).astype(np.float32)
    grade = label.copy()
    for cutoff in labels.grade_z_cutoffs:
        grade += label * (z > cutoff)

    def row(values: np.ndarray, keep: np.ndarray | None = None) -> csr_matrix:
        sel = np.ones(len(values), bool) if keep is None else keep
        m = csr_matrix((values[sel].astype(np.float32), (np.zeros(sel.sum(), np.int64),
                                                           cols[sel])), shape=(1, n_items))
        m.sort_indices()
        return m

    # z == 0 is a real value (an average rating), keep it as a tiny non-zero entry
    z_store = np.where(z == 0, 1e-6, z).astype(np.float32)
    return SplitData(
        split="request", n_items=n_items, users=np.array([0]),
        rating=row(r), grade=row(grade, keep=grade > 0), z=row(z_store), holdout={},
    )
