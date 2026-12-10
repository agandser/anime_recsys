"""Neighbourhood baselines: ItemKNN and RP3beta.

Why they are here: Dacrema et al. (RecSys 2019, "Are we really making much progress?")
showed that tuned ItemKNN and the graph random walk RP3beta beat most neural recommenders
of their time. A neural model that does not beat them is not worth its complexity.

ItemKNN   cosine similarity of item columns with shrinkage, top-k neighbours per item:
              S_ij = <x_i, x_j> / (|x_i| |x_j| + shrink)
RP3beta   (Paudel et al., 2017) a 3-step random walk item -> user -> item, divided by the
          target's popularity^beta (a popularity penalty), top-k per row:
              W_ij = sum_u P(u | i)^a * P(j | u)^a / deg_j^beta
          P(u | i) = 1 / deg_i (binary), P(j | u) = x_uj / sum_j x_uj (the user's weights).

Both score a profile as x_u @ W, so fold-in for anonymous visitors is free, like EASE.
The dense item x item product is built on GPU in user chunks; W is kept sparse (top-k),
so scoring is a cheap sparse product on CPU in the API.
"""

from __future__ import annotations

import numpy as np
from loguru import logger
from scipy.sparse import csr_matrix


def _device(device: str | None) -> str:
    import torch

    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def cross_gram(a: csr_matrix, b: csr_matrix, row_weights: np.ndarray | None = None,
               device: str | None = None, chunk: int = 8192) -> np.ndarray:
    """Aᵀ · diag(w) · B over users, dense items x items, accumulated on GPU in chunks."""
    import torch

    dev = _device(device)
    n = a.shape[1]
    out = torch.zeros((n, n), dtype=torch.float32, device=dev)

    def dense(m: csr_matrix) -> torch.Tensor:
        m = m.tocoo()
        idx = torch.from_numpy(np.vstack([m.row, m.col]).astype(np.int64))
        val = torch.from_numpy(m.data.astype(np.float32))
        return torch.sparse_coo_tensor(idx, val, m.shape).to(dev).to_dense()

    for start in range(0, a.shape[0], chunk):
        end = min(start + chunk, a.shape[0])
        bc = b[start:end]
        if row_weights is not None:
            bc = csr_matrix(bc.multiply(row_weights[start:end, None]))
        out += dense(a[start:end]).T @ dense(bc)
    return out.cpu().numpy()


def _top_k_rows(m, k: int) -> csr_matrix:
    """Keep the k largest positive entries of every row of a dense torch matrix."""
    import torch

    k = min(k, m.shape[1] - 1)
    vals, cols = torch.topk(m, k, dim=1)
    vals, cols = vals.cpu().numpy().ravel(), cols.cpu().numpy().ravel()
    rows = np.repeat(np.arange(m.shape[0]), k)
    keep = vals > 0
    return csr_matrix((vals[keep], (rows[keep], cols[keep])), shape=tuple(m.shape),
                      dtype=np.float32)


class _ItemItem:
    W: csr_matrix | None = None

    def score(self, profiles: csr_matrix) -> np.ndarray:
        assert self.W is not None, "fit first"
        return (profiles @ self.W).toarray().astype(np.float32)

    def similar_items(self, item: int, k: int = 20) -> np.ndarray:
        assert self.W is not None
        row = self.W[item].toarray().ravel()
        row[item] = -np.inf
        top = np.argpartition(-row, k)[:k]
        return top[np.argsort(-row[top])]


class ItemKNN(_ItemItem):
    name = "itemknn"

    def __init__(self, k: int = 100, shrink: float = 10.0, device: str | None = None) -> None:
        self.k, self.shrink, self.device = k, shrink, device

    def fit(self, train: csr_matrix) -> ItemKNN:
        logger.info(f"ItemKNN: gram over {train.shape[0]:,} users, k={self.k}, "
                    f"shrink={self.shrink}")
        return self.from_gram(cross_gram(train, train, device=self.device))

    def from_gram(self, gram: np.ndarray) -> ItemKNN:
        import torch

        g = torch.from_numpy(gram).to(_device(self.device))
        norm = g.diagonal().clamp_min(0).sqrt()
        s = g / (norm[:, None] * norm[None, :] + self.shrink + 1e-9)
        s.fill_diagonal_(0)
        # neighbours of the *target* item j are the items i most similar to it:
        # prune columns, i.e. rows of the transposed (symmetric anyway) matrix
        self.W = _top_k_rows(s.T, self.k).T.tocsr()
        del g, s
        return self


class RP3beta(_ItemItem):
    name = "rp3beta"

    def __init__(self, alpha: float = 1.0, beta: float = 0.5, k: int = 200,
                 device: str | None = None) -> None:
        self.alpha, self.beta, self.k, self.device = alpha, beta, k, device

    @staticmethod
    def walk_gram(train: csr_matrix, alpha: float, device: str | None = None) -> np.ndarray:
        """sum_u [x_ui > 0] * (x_uj / deg_u)^alpha, before the item-side factors."""
        binary = train.copy()
        binary.data = np.ones_like(binary.data, dtype=np.float32)
        weights = train.copy().astype(np.float32)
        deg_u = np.asarray(weights.sum(axis=1), np.float64).ravel()
        weights = csr_matrix(weights.multiply(1.0 / np.maximum(deg_u, 1e-9)[:, None]))
        weights.data = np.power(weights.data, alpha, dtype=np.float32)
        return cross_gram(binary, weights, device=device)

    def fit(self, train: csr_matrix) -> RP3beta:
        logger.info(f"RP3beta: alpha={self.alpha} beta={self.beta} k={self.k}")
        deg_i = np.asarray((train > 0).sum(axis=0), np.float64).ravel()
        return self.from_gram(self.walk_gram(train, self.alpha, self.device), deg_i)

    def from_gram(self, gram: np.ndarray, deg_i: np.ndarray) -> RP3beta:
        import torch

        dev = _device(self.device)
        deg = torch.from_numpy(np.maximum(deg_i, 1.0).astype(np.float32)).to(dev)
        w = torch.from_numpy(gram).to(dev)
        w *= deg.pow(-self.alpha)[:, None]          # P(u | i)^alpha = deg_i^-alpha
        w /= deg.pow(self.beta)[None, :]            # popularity penalty on the target
        w.fill_diagonal_(0)
        self.W = _top_k_rows(w, self.k)
        del w
        return self
