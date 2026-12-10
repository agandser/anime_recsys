"""Per-request content filters for score-based paths (feed, similar).

Collaborative models score the whole vocabulary at once, so filters are boolean masks
over anime_idx applied as -inf before top-k. FAISS-based paths (plot search) use the
same flags through ItemIndex.search.

Offline metrics are computed *without* filters: a held-out positive is a positive
whatever its rating; filters are a product decision applied at serving time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RequestFilters:
    include_adult: bool = False
    exclude_ids: frozenset[int] = frozenset()      # anime_id the user wants hidden
    allowed_ids: frozenset[int] | None = None       # e.g. an LLM-parsed genre whitelist
    # hide titles whose franchise the user rated low (mean z <= DISLIKE_Z). Off by default:
    # measured on test users it costs ~1 % NDCG@10, because such titles, when the ranker
    # puts them in the top-10, are held-out positives 41 % of the time (22 % for unrelated
    # titles). Watching one part of a franchise is interest, even when that part is disliked.
    hide_disliked_franchises: bool = False


DISLIKE_Z = -1.0   # user-normalised rating at or below which a title counts as disliked


class VocabularyFilter:
    """Maps request filters to an allow-mask over the collaborative vocabulary."""

    def __init__(self, vocab_anime_ids: np.ndarray, is_adult: np.ndarray) -> None:
        self.anime_ids = np.asarray(vocab_anime_ids)
        self.is_adult = np.asarray(is_adult, bool)
        self._pos = {int(a): i for i, a in enumerate(self.anime_ids)}

    def mask(self, f: RequestFilters) -> np.ndarray:
        m = np.ones(len(self.anime_ids), bool)
        if not f.include_adult:
            m &= ~self.is_adult
        if f.exclude_ids:
            m[[self._pos[a] for a in f.exclude_ids if a in self._pos]] = False
        if f.allowed_ids is not None:
            allow = np.zeros_like(m)
            allow[[self._pos[a] for a in f.allowed_ids if a in self._pos]] = True
            m &= allow
        return m

    def apply(self, scores: np.ndarray, f: RequestFilters) -> np.ndarray:
        out = np.array(scores, dtype=np.float32, copy=True)
        out[..., ~self.mask(f)] = -np.inf
        return out
