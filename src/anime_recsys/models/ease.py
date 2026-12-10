"""EASE: Embarrassingly Shallow Autoencoder (Steck, WWW 2019).

Learns an item-item weight matrix B with zero diagonal in closed form:

    P = (XᵀX + λI)⁻¹,   B = I - P · diag(1 / diag(P)),   diag(B) = 0

score(u) = x_u · B. The zero diagonal forbids "predict an item from itself", so B
captures how strongly item j is implied by the rest of the profile. There is no user
embedding at all, which is why fold-in for unseen / anonymous profiles is free.

Cost is one inversion of an n_items x n_items matrix (~15k -> ~1 GB float32), done on
GPU when available.
"""

from __future__ import annotations

import numpy as np
from loguru import logger
from scipy.sparse import csr_matrix


class EASE:
    name = "ease"

    def __init__(self, l2: float = 500.0, device: str | None = None) -> None:
        self.l2 = l2
        self.device = device
        self.B: np.ndarray | None = None

    def fit(self, train: csr_matrix) -> EASE:
        import torch

        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        gram = (train.T @ train).toarray().astype(np.float32)
        logger.info(f"EASE: gram {gram.shape}, l2={self.l2}, device={device}")
        G = torch.from_numpy(gram).to(device)
        del gram
        G.diagonal().add_(self.l2)
        P = torch.linalg.inv(G)
        del G
        B = -P / P.diagonal().unsqueeze(0)
        B.diagonal().zero_()
        # C order matters: torch returns the inverse in Fortran order, and scipy's
        # sparse @ dense then copies the whole n x n matrix on every call (measured:
        # 2.1 s per request for 16k items vs ~10 ms with row-major B)
        self.B = np.ascontiguousarray(B.cpu().numpy())
        return self

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        if self.B is not None:
            self.B = np.ascontiguousarray(self.B)

    def score(self, profiles: csr_matrix) -> np.ndarray:
        assert self.B is not None, "fit first"
        return np.asarray(profiles @ self.B, dtype=np.float32)

    def similar_items(self, item: int, k: int = 20) -> np.ndarray:
        """Items most implied by `item` alone (column of B); used by /similar."""
        assert self.B is not None
        col = self.B[item].copy()
        col[item] = -np.inf
        top = np.argpartition(-col, k)[:k]
        return top[np.argsort(-col[top])]
