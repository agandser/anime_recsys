import numpy as np
from scipy.sparse import csr_matrix

from anime_recsys.data.matrices import SplitData


def _split() -> SplitData:
    rating = csr_matrix(np.array([[9, 8, 3, 7, 0, 0], [6, 0, 0, 0, 0, 0]], dtype=np.float32))
    grade = csr_matrix(np.array([[3, 2, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=np.float32))
    # same sparsity as `rating`, with explicit zeros (z = 0 means "exactly the user's mean"),
    # as the lake loader builds it
    z = rating.copy()
    z.data = np.array([1.2, 0.5, -1.6, 0.0, 0.0], dtype=np.float32)
    return SplitData("test", 6, np.array([0, 1]), rating, grade, z, {0: {5: 2}, 1: {4: 1}})


def test_truncated_keeps_n_ratings_but_excludes_everything_seen():
    data = _split()
    short = data.truncated(4, seed=3)
    assert short.z.getnnz() == 5
    short = data.truncated(2, seed=3)
    assert short.rating.getnnz(axis=1).tolist() == [2, 1]
    # what the model sees is a subset of the original profile
    assert set(short.rating[0].indices) <= {0, 1, 2, 3}
    # but every originally seen title is still excluded from recommendations
    assert short.exclude[0].indices.tolist() == [0, 1, 2, 3]
    assert short.holdout == data.holdout
    # z = 0 entries survive truncation (they are information: "exactly average")
    assert short.z.getnnz() == short.rating.getnnz()
