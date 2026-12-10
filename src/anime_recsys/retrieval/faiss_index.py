"""FAISS indexes over item embeddings with query-time filters.

The index always holds the *whole* catalog; what a user is allowed to see is decided per
request (adult content toggle, "only titles with a real synopsis" for plot search, an
explicit allow-list). Filtering happens inside FAISS via an ID selector, so top-k is
exact among allowed items — no "search 3k and hope enough survive the filter".

The catalog is ~20k titles, so exact inner-product search (IndexFlatIP) answers in well
under a millisecond and is the default: an approximate index would only add recall loss.
HNSW is kept behind the same interface for the size where the trade-off flips
(millions of items, e.g. episode-level or user-vector indexes).
"""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


class ItemIndex:
    def __init__(
        self,
        embeddings: np.ndarray,
        ids: np.ndarray,
        is_adult: np.ndarray | None = None,
        has_synopsis: np.ndarray | None = None,
        kind: str = "flat",
        hnsw_m: int = 32,
        ef_search: int = 64,
    ) -> None:
        emb = np.ascontiguousarray(embeddings, dtype=np.float32)
        faiss.normalize_L2(emb)
        dim = emb.shape[1]
        if kind == "flat":
            index = faiss.IndexFlatIP(dim)
        elif kind == "hnsw":
            index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efSearch = ef_search
        else:
            raise ValueError(kind)
        index.add(emb)
        n = len(ids)
        self.index = index
        self.ids = np.asarray(ids)
        self.is_adult = np.zeros(n, bool) if is_adult is None else np.asarray(is_adult, bool)
        self.has_synopsis = (
            np.ones(n, bool) if has_synopsis is None else np.asarray(has_synopsis, bool)
        )
        self._pos = {int(a): i for i, a in enumerate(self.ids)}

    def allowed_mask(
        self,
        include_adult: bool = False,
        require_synopsis: bool = False,
        allowed_ids: np.ndarray | None = None,
    ) -> np.ndarray:
        mask = np.ones(len(self.ids), bool)
        if not include_adult:
            mask &= ~self.is_adult
        if require_synopsis:
            mask &= self.has_synopsis
        if allowed_ids is not None:
            allow = np.zeros(len(self.ids), bool)
            pos = [self._pos[int(a)] for a in allowed_ids if int(a) in self._pos]
            allow[pos] = True
            mask &= allow
        return mask

    def search(
        self,
        queries: np.ndarray,
        k: int = 20,
        include_adult: bool = False,
        require_synopsis: bool = False,
        allowed_ids: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Top-k ids and cosine scores among allowed items. Missing slots are -1 / -inf."""
        q = np.ascontiguousarray(np.atleast_2d(queries), dtype=np.float32)
        faiss.normalize_L2(q)
        mask = self.allowed_mask(include_adult, require_synopsis, allowed_ids)
        if mask.all():
            scores, pos = self.index.search(q, k)
        else:
            selector = faiss.IDSelectorBatch(np.flatnonzero(mask).astype(np.int64))
            params = (
                faiss.SearchParametersHNSW(sel=selector)
                if isinstance(self.index, faiss.IndexHNSWFlat)
                else faiss.SearchParameters(sel=selector)
            )
            scores, pos = self.index.search(q, k, params=params)
        found = pos >= 0
        out_ids = np.where(found, self.ids[np.clip(pos, 0, None)], -1)
        out_scores = np.where(found, scores, -np.inf)
        return out_ids, out_scores

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "index.faiss"))
        np.savez(path / "meta.npz", ids=self.ids, is_adult=self.is_adult,
                 has_synopsis=self.has_synopsis)

    @classmethod
    def load(cls, path: str | Path) -> ItemIndex:
        path = Path(path)
        obj = cls.__new__(cls)
        obj.index = faiss.read_index(str(path / "index.faiss"))
        meta = np.load(path / "meta.npz")
        obj.ids = meta["ids"]
        obj.is_adult = meta["is_adult"]
        obj.has_synopsis = meta["has_synopsis"]
        obj._pos = {int(a): i for i, a in enumerate(obj.ids)}
        return obj
