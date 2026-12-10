"""The online recommender: every user-facing mode on top of the offline artifacts.

Modes
  feed     ratings typed in by a visitor -> candidate pool from all sources (filters
           applied *before* top-N, so the pool is never eaten by them) -> CatBoost
           ranker -> discovery / diversity post-rules -> explanations
  similar  "more like this title": EASE item-item weights for titles in the
           collaborative vocabulary, text embeddings (FAISS) for the rest
  search   free-text plot / mood query -> bge-m3 embedding -> FAISS with query-time
           filters + popularity prior; with a profile, blended with a personal CF score
           ("plot like this, but in my taste")
  ask      natural-language request -> QueryPlan (LLM or rules: English search text,
           years, formats, taxonomy tags, reference titles) -> hard filters + search

Explanations are read from the models, not invented: EASE is linear, so a score
decomposes exactly into contributions of the titles the visitor liked; studio /
director / sequel reasons are the ranker's own cross features. An LLM (optional) only
turns these facts into a sentence.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger
from scipy.sparse import csr_matrix

from anime_recsys.config import PipelineConfig, load_config
from anime_recsys.models.base import load_pickle
from anime_recsys.ranking.context import ItemContext
from anime_recsys.ranking.features import INPUTS, Source, build_frame
from anime_recsys.retrieval.faiss_index import ItemIndex
from anime_recsys.retrieval.filters import DISLIKE_Z, RequestFilters, VocabularyFilter
from anime_recsys.serving.profile import profile_split
from anime_recsys.serving.settings import Settings

PERSONAL_SOURCE_PREFERENCE = ("bert", "multivae", "ease")
# runs built before the dedicated search index: e5 text index, no popularity prior
LEGACY_SEARCH_SPEC = {"encoder": "intfloat/multilingual-e5-base", "query_prefix": "query: ",
                      "popularity_weight": 0.0, "popularity_mean": 0.0, "popularity_std": 1.0}


def _py(v: Any) -> Any:
    """numpy / pandas scalars -> JSON-friendly python values."""
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
        return None
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def _zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.zeros_like(x)
    mu, sd = x[ok].mean(), x[ok].std()
    out = np.zeros_like(x)
    out[ok] = (x[ok] - mu) / (sd if sd > 0 else 1.0)
    return out


def diversify(order: np.ndarray, franchise: np.ndarray, k: int,
              max_per_franchise: int | None) -> np.ndarray:
    """Greedy: walk the ranked list, skip a title once its franchise is used up.

    Without it a fan of one long series gets ten entries of that series; that is
    accurate (NDCG likes it) and useless (they know the series exists).
    """
    if not max_per_franchise:
        return order[:k]
    used: dict[int, int] = {}
    out = []
    for i in order:
        f = int(franchise[i])
        if f >= 0 and used.get(f, 0) >= max_per_franchise:
            continue
        used[f] = used.get(f, 0) + 1
        out.append(i)
        if len(out) == k:
            break
    return np.asarray(out, dtype=np.int64)


FRANCHISE_ORDERS = ("model", "release", "grouped")
METRIC_VARIANTS = ("test", "test_short5", "test_short20")


def offline_metrics(run_dir: Path) -> dict[str, dict]:
    """Test NDCG@10 of every model and ranker of a run, shown next to the model selector."""
    def pick(block: dict) -> dict:
        return {v: round(block[v]["ndcg@10"], 4) for v in METRIC_VARIANTS if v in block}

    out: dict[str, dict] = {}
    path = Path(run_dir) / "metrics.json"
    if path.exists():
        for name, block in json.loads(path.read_text()).items():
            out[name] = pick(block)
    for report in Path(run_dir).glob("ranker*/report.json"):
        out[report.parent.name] = pick(json.loads(report.read_text()).get("ranker", {}))
    return out


def order_franchises(order: np.ndarray, franchise: np.ndarray, year: np.ndarray,
                     mode: str = "model") -> np.ndarray:
    """Post-ranking rule for titles of one franchise inside a list.

    model    keep the ranker's order
    release  the franchise keeps the slots it won, but its titles fill them in release
             order: season 1 is never shown below season 3
    grouped  as release, and the franchise's titles move up next to its best-ranked one
    Ties in year keep the model order. Titles without a franchise (-1) are untouched.
    """
    if mode == "model" or len(order) < 2:
        return order
    order = np.asarray(order)
    pos = {int(i): p for p, i in enumerate(order)}

    def key(i: int) -> tuple[float, int]:
        y = year[i]
        return (float(y) if np.isfinite(y) else np.inf, pos[int(i)])

    groups: dict[int, list[int]] = {}
    for i in order:
        f = int(franchise[i])
        if f >= 0:
            groups.setdefault(f, []).append(int(i))
    if mode == "release":
        out = order.copy()
        for members in groups.values():
            if len(members) > 1:
                slots = sorted(pos[i] for i in members)
                for s, i in zip(slots, sorted(members, key=key), strict=True):
                    out[s] = i
        return out
    if mode == "grouped":
        out, done = [], set()
        for i in order:
            f = int(franchise[i])
            if f < 0:
                out.append(int(i))
            elif f not in done:
                done.add(f)
                out.extend(sorted(groups[f], key=key))
        return np.asarray(out, dtype=order.dtype)
    raise ValueError(mode)


# Post-ranking discovery presets: (popularity penalty, already-rated-franchise penalty,
# reserved "find" slots). Picked on 5 k val users the ranker never saw; a "find" is a hidden
# positive from a new franchise outside the popularity head (experiments/rerank_eval.py).
#   full profile        ndcg@10   finds per 100 users
#   off                 0.5307    15.9
#   balanced            0.5312    20.6     free: same accuracy, +30 % finds
#   more                0.5270    27.0     -0.7 %, +70 %
#   surprise            0.5089    41.7     -4.1 %, x2.6
#   finds (whole list)  0.1057   107.9     a feed of finds only, x4: no sequels, no hits
# Who picks the slot titles was tested too (experiments/gems_eval.py): the ranker's score
# lands 18 % of slots; a single model's top pick 7 %, a "minority vote" (one model's top-10
# that the ranker keeps low) 2 %, deep-tail-only titles 9 %.
FINDS_ONLY = -1
DISCOVERY: dict[str, tuple[float, float, int]] = {
    "off": (0.0, 0.0, 0),
    "balanced": (0.1, 0.25, 0),
    "more": (0.25, 0.5, 0),
    "surprise": (0.25, 0.5, 2),
    "finds": (0.25, 0.5, FINDS_ONLY),
}
# How obscure a find must be: the popularity head it has to stay out of, as the share of all
# ratings held by the most-rated titles (experiments/depth_eval.py; finds-only, full profile):
#   known        1/3 -> 178 titles excluded, 108 finds per 100 users, median shown rank 362
#   deeper       1/2 -> 413 titles,           78 finds,                         rank 697
#   underground  2/3 -> 872 titles,           46 finds,                         rank 1620
# Deeper than that the candidate pool runs dry (16 % of lists short at 0.8).
FINDS_DEPTH: dict[str, float] = {"known": 1 / 3, "deeper": 1 / 2, "underground": 2 / 3}
FIND_SLOTS = (3, 6, 9)        # 0-based positions reserved for finds in the list
MMR_LAMBDA = 0.85             # genre/theme diversity: ILD +0.01 for ~0.1 % NDCG
MMR_POOL = 150


def head_mask(n_ratings: np.ndarray, share: float = 1 / 3) -> np.ndarray:
    """Titles that together hold the top `share` of all ratings (the popularity head)."""
    order = np.argsort(-n_ratings, kind="stable")
    cum = np.cumsum(n_ratings[order]) / max(n_ratings.sum(), 1e-9)
    head = np.zeros(len(n_ratings), bool)
    head[order[cum <= share]] = True
    return head


def discovery_scores(scores: np.ndarray, log_pop: np.ndarray, continuation: np.ndarray,
                     pop_penalty: float, franchise_penalty: float) -> np.ndarray:
    """ranker z-score - a * popularity z-score - b * [franchise already rated].

    z-scored over the user's own candidates, so the weights mean the same for every user
    and every ranker. -inf (filtered) stays -inf."""
    out = np.asarray(scores, np.float64).copy()
    if not pop_penalty and not franchise_penalty:
        return out
    ok = np.isfinite(out)
    if ok.sum() < 2:
        return out

    def z(x: np.ndarray) -> np.ndarray:
        return (x - x.mean()) / (x.std() + 1e-9)

    out[ok] = (z(out[ok]) - pop_penalty * z(np.asarray(log_pop, np.float64)[ok])
               - franchise_penalty * np.asarray(continuation, np.float64)[ok])
    return out


def mmr_order(order: np.ndarray, relevance: np.ndarray, vectors: csr_matrix, lam: float,
              n: int, pool: int = MMR_POOL) -> np.ndarray:
    """Maximal Marginal Relevance (Carbonell & Goldstein, 1998) over the head of `order`:
    each next pick maximises lam * relevance - (1 - lam) * max cosine to what is picked.
    `relevance` is aligned with `order`; `vectors` are L2-normalised item rows."""
    head, rest = order[:pool], order[pool:]
    rel = np.asarray(relevance[:pool], np.float64)
    rel = (rel - rel.min()) / (rel.max() - rel.min() + 1e-9)
    sim = (vectors[head] @ vectors[head].T).toarray()
    picked, maxsim = [], np.zeros(len(head))
    avail = np.ones(len(head), bool)
    for _ in range(min(n, len(head))):
        val = np.where(avail, lam * rel - (1 - lam) * maxsim, -np.inf)
        j = int(np.argmax(val))
        picked.append(j)
        avail[j] = False
        maxsim = np.maximum(maxsim, sim[j])
    return np.concatenate([head[picked], head[avail], rest]).astype(order.dtype)


def insert_finds(order: np.ndarray, is_find: np.ndarray, n_slots: int,
                 positions: tuple[int, ...] = FIND_SLOTS) -> tuple[np.ndarray, set[int]]:
    """Move the n best-ranked "finds" (is_find, indexed by item) to fixed list positions."""
    if n_slots <= 0:
        return order, set()
    finds = [int(i) for i in order if is_find[i]][:n_slots]
    chosen = set(finds)
    out = [int(i) for i in order if int(i) not in chosen]
    for pos, i in zip(sorted(positions[:n_slots]), finds, strict=False):
        out.insert(min(pos, len(out)), i)
    return np.asarray(out, dtype=order.dtype), chosen


def tag_vectors(tags: pd.DataFrame, vocab_ids: np.ndarray) -> csr_matrix:
    """AniList tags (rank weight) + MAL genres, idf-weighted, L2-normalised rows."""
    pos = pd.Series(np.arange(len(vocab_ids)), index=vocab_ids)
    t = tags.loc[tags["anime_id"].isin(pos.index)]
    if "source" in t.columns:
        t = t.loc[t["source"].isin(["anilist", "mal_genre"])]
    codes, col = np.unique(t["tag"].to_numpy(), return_inverse=True)
    n = len(vocab_ids)
    m = csr_matrix((t["weight"].to_numpy(np.float32), (t["anime_id"].map(pos).to_numpy(), col)),
                   shape=(n, len(codes)))
    df = np.asarray((m > 0).sum(axis=0)).ravel()
    m = csr_matrix(m.multiply(np.log(n / (1 + df))[None, :]))
    norm = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel()) + 1e-9
    return csr_matrix(m.multiply(1 / norm[:, None]), dtype=np.float32)


class Recommender:
    def __init__(
        self,
        cfg: PipelineConfig,
        catalog: pd.DataFrame,
        ctx: ItemContext,
        sources: list[Source],
        ranker: dict | None,
        text_index: ItemIndex | None,
        model_version: str,
        search_index: ItemIndex | None = None,
        search_spec: dict | None = None,
        tags: pd.DataFrame | None = None,
        tag_min_weight: float = 0.5,
        extra_rankers: dict[str, dict] | None = None,
        model_info: dict[str, dict] | None = None,
    ) -> None:
        self.cfg = cfg
        self.catalog = catalog.set_index("anime_id", drop=False)
        self.ctx = ctx
        self.sources = sources
        # every ranker's candidate pool is the source set it was trained on; every loaded
        # model can still be shown on its own (model selector in the UI)
        self.models = {s.name: s for s in sources}
        self.ranker = ranker
        self.rankers: dict[str, dict | None] = {"ranker": ranker, **(extra_rankers or {})}
        self.ranker_pools = {name: self._pool_of(r, sources) for name, r in self.rankers.items()}
        self.pool_sources = self.ranker_pools["ranker"]
        self.model_info = model_info or {}
        self.text_index = text_index
        self.model_version = model_version
        # plot search: its own index + the query-side spec it was built with; old runs
        # without one fall back to the e5 text index
        self.search_index = search_index if search_index is not None else text_index
        self.search_spec = dict(LEGACY_SEARCH_SPEC, **(search_spec or {}))
        self._encoder = None

        self.vocab_ids = ctx.anime_ids
        self.vocab_pos = {int(a): i for i, a in enumerate(self.vocab_ids)}
        self.n_items = len(self.vocab_ids)
        self.vfilter = VocabularyFilter(
            self.vocab_ids,
            self.catalog["is_adult"].reindex(self.vocab_ids).fillna(False).to_numpy(bool),
        )
        self.vocab_franchise = (self.catalog["franchise_id"].reindex(self.vocab_ids)
                                .fillna(-1).to_numpy(np.int64))
        self.vocab_year = (self.catalog["year"].reindex(self.vocab_ids).astype("float64")
                           .to_numpy())
        # discovery presets: popularity (same as the eval: number of ratings) and its head
        self.vocab_log_pop = (ctx.item_features["item_log_n_ratings"].reindex(
            np.arange(self.n_items)).fillna(0).to_numpy(np.float64))
        n_ratings = np.expm1(self.vocab_log_pop)
        self.vocab_heads = {d: head_mask(n_ratings, share) for d, share in FINDS_DEPTH.items()}
        self.tag_vectors = (tag_vectors(tags, self.vocab_ids) if tags is not None and len(tags)
                            else None)
        self._lookup_text = self._build_lookup_text()
        spec = self.search_spec
        pop = np.log1p(self.catalog["anilist_popularity"].fillna(0).to_numpy(np.float64))
        self._pop_z = pd.Series((pop - spec["popularity_mean"]) / spec["popularity_std"],
                                index=self.catalog.index)

        # taxonomy tag -> titles that clearly carry it (for hard tag filters in `ask`)
        self.tag_titles: dict[str, np.ndarray] = {}
        self.tag_vocabulary: list[str] = []
        if tags is not None and len(tags):
            strong = tags.loc[tags["weight"] >= tag_min_weight]
            groups = strong.groupby("tag")["anime_id"]
            self.tag_titles = {t: np.unique(g.to_numpy()) for t, g in groups}
            self.tag_vocabulary = groups.nunique().sort_values(ascending=False).index.tolist()

    # ------------------------------------------------------------------ loading

    @classmethod
    def load(cls, settings: Settings) -> Recommender:
        from anime_recsys.ranking.train import load_sources

        cfg = load_config(settings.config)
        catalog = pd.read_parquet(settings.lake / "catalog" / "anime.parquet")
        ctx = ItemContext.build(settings.lake)
        sources = load_sources(settings.run_dir, cfg)
        ranker_path = settings.run_dir / "ranker" / "ranker.pkl"
        ranker = load_pickle(ranker_path) if ranker_path.exists() else None
        if ranker is None:
            logger.warning("no ranker artifact: feed falls back to the best single source")
        idx_path = settings.run_dir / "content" / "faiss_text"
        text_index = ItemIndex.load(idx_path) if idx_path.exists() else None
        search_path = settings.run_dir / "content" / "faiss_search"
        search_index, search_spec = None, None
        if search_path.exists():
            search_index = ItemIndex.load(search_path)
            search_spec = json.loads((search_path.parent / "search.json").read_text())
        tags = pd.read_parquet(settings.lake / "catalog" / "tags.parquet")
        # candidate rankers trained next to the serving one (ranking.train --out ranker_x)
        extra = {p.parent.name: load_pickle(p)
                 for p in sorted(settings.run_dir.glob("ranker_*/ranker.pkl"))}
        return cls(cfg, catalog, ctx, sources, ranker, text_index,
                   model_version=Path(settings.run_dir).name, search_index=search_index,
                   search_spec=search_spec, tags=tags, extra_rankers=extra,
                   model_info=offline_metrics(settings.run_dir))

    @staticmethod
    def _pool_of(ranker: dict | None, sources: list[Source]) -> list[Source]:
        if ranker is None:
            return list(sources)
        names = ranker.get("sources") or [s.name for s in sources
                                          if f"{s.name}_score" in ranker["features"]]
        return [s for s in sources if s.name in names]

    def _build_lookup_text(self) -> pd.Series:
        c = self.catalog

        def join(row) -> str:
            parts = [row.title, row.title_english, row.title_romaji, row.alternative_title]
            syn = row.synonyms
            if isinstance(syn, (list, np.ndarray)):
                parts.extend(syn)
            return " | ".join(p for p in parts if isinstance(p, str)).lower()

        return pd.Series([join(r) for r in c.itertuples()], index=c.index)

    def warmup(self) -> None:
        """Load the query encoder and touch every model once at startup, so the first
        visitor does not pay ~10 s of lazy initialisation."""
        if self.search_index is not None:
            self.embed_query("warmup")
        if self.n_items:
            self.recommend({int(self.vocab_ids[0]): 8, int(self.vocab_ids[1]): 6}, k=5)

    def encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.search_spec["encoder"])
            self._encoder.max_seq_length = min(self._encoder.max_seq_length, 512)
        return self._encoder

    # ------------------------------------------------------------------ catalog

    def card(self, anime_id: int, synopsis_chars: int = 600) -> dict:
        r = self.catalog.loc[anime_id]
        title = r["title_english"] if isinstance(r["title_english"], str) else r["title"]
        syn = r["synopsis"] if isinstance(r["synopsis"], str) else None
        return {
            "anime_id": int(anime_id),
            "title": title,
            "title_original": r["title"],
            "year": _py(r["year"]),
            "format": _py(r["format"]) or _py(r["mal_type"]),
            "episodes": _py(r["episodes"]),
            "genres": [str(g) for g in r["genres"]] if r["genres"] is not None else [],
            "cover_url": _py(r["cover_url"]),
            "anilist_score": _py(r["anilist_score"]),
            "is_adult": bool(r["is_adult"]),
            "synopsis": syn[:synopsis_chars] if syn else None,
            "in_collaborative_vocab": int(anime_id) in self.vocab_pos,
        }

    def exists(self, anime_id: int) -> bool:
        return int(anime_id) in self.catalog.index

    def lookup(self, q: str, limit: int = 10, include_adult: bool = False) -> list[dict]:
        """Title autocomplete: prefix matches first, then substring, by popularity."""
        q = q.strip().lower()
        if not q:
            return []
        text = self._lookup_text
        hit = text.str.contains(q, regex=False)
        if not include_adult:
            hit &= ~self.catalog["is_adult"].astype(bool)
        found = self.catalog.loc[hit]
        prefix = text[hit].str.split(" | ", regex=False).map(
            lambda names: any(n.startswith(q) for n in names))
        found = found.assign(_prefix=prefix.to_numpy(),
                             _pop=found["anilist_popularity"].fillna(0))
        found = found.sort_values(["_prefix", "_pop"], ascending=False).head(limit)
        return [self.card(int(a), synopsis_chars=0) for a in found["anime_id"]]

    # ------------------------------------------------------------------ feed

    def _allowed(self, filters: RequestFilters, rated: set[int]) -> np.ndarray:
        f = RequestFilters(include_adult=filters.include_adult,
                           exclude_ids=frozenset(filters.exclude_ids) | frozenset(rated),
                           allowed_ids=filters.allowed_ids)
        return self.vfilter.mask(f)

    def recommend(
        self,
        ratings: dict[int, float],
        k: int = 20,
        filters: RequestFilters | None = None,
        max_per_franchise: int | None = 2,
        explain: bool = True,
        model: str = "ranker",
        franchise_order: str = "model",
        discovery: str = "off",
        genre_diversity: bool = False,
        finds_depth: str = "known",
    ) -> list[dict]:
        """`model`: a ranker of the run ("ranker" is the serving one, "ranker_*" are
        candidates trained next to it) over its own union pool, or any source name: that
        model alone over the whole catalog, to look at a baseline by eye.

        Post-ranking, in this order: hide disliked franchises -> discovery preset (re-weigh
        popularity and already-rated franchises) -> genre diversity (MMR) -> reserved find
        slots -> at most n per franchise -> franchise order. The discovery rules need the
        ranker's per-candidate franchise features, so single models skip them."""
        if model not in self.rankers and model not in self.models:
            raise KeyError(model)
        if discovery not in DISCOVERY:
            raise ValueError(discovery)
        if finds_depth not in FINDS_DEPTH:
            raise ValueError(finds_depth)
        filters = filters or RequestFilters()
        rated = {int(a): float(r) for a, r in ratings.items()}
        allowed = self._allowed(filters, set(rated))
        data = profile_split(rated, self.vocab_pos, self.n_items, self.cfg.labels)

        if data.rating.nnz == 0:
            return self._popular(k, allowed, max_per_franchise)
        if model not in self.rankers:
            return self._single_model(model, data, allowed, k, max_per_franchise, explain,
                                      franchise_order)

        ranker, pool = self.rankers[model], self.ranker_pools[model]
        frame = build_frame(data, pool, self.ctx, with_labels=False,
                            batch_size=1, allowed=allowed)
        if frame.empty:
            return self._popular(k, allowed, max_per_franchise)
        if ranker is not None:
            scores = ranker["model"].predict(frame[ranker["features"]].astype(np.float32))
        else:
            name = next(n for n in PERSONAL_SOURCE_PREFERENCE if n in self.models)
            scores = -frame[f"{name}_rank"].to_numpy()
        if filters.hide_disliked_franchises:
            disliked = ((frame["franchise_n_rated"] > 0)
                        & (frame["franchise_mean_z"] <= DISLIKE_Z)).to_numpy()
            scores = np.where(disliked, -np.inf, scores)
        idx = frame["anime_idx"].to_numpy()
        pop_w, fr_w, n_slots = DISCOVERY[discovery]
        continuation = (frame["franchise_n_rated"].to_numpy() > 0)
        scores = discovery_scores(scores, self.vocab_log_pop[idx], continuation, pop_w, fr_w)
        order = np.argsort(-scores, kind="stable")
        order = order[np.isfinite(scores[order])]
        ranked = idx[order]
        if genre_diversity and self.tag_vectors is not None:
            ranked = mmr_order(ranked, scores[order], self.tag_vectors, MMR_LAMBDA,
                               n=max(2 * k, 20))
        is_find = np.zeros(self.n_items, bool)
        is_find[idx[~continuation]] = True
        is_find &= ~self.vocab_heads[finds_depth]
        if n_slots == FINDS_ONLY:
            # the whole list is finds; if there are too few, the rest follows in order
            finds = {int(i) for i in ranked if is_find[i]}
            ranked = np.concatenate([ranked[is_find[ranked]], ranked[~is_find[ranked]]])
        else:
            ranked, finds = insert_finds(ranked, is_find, n_slots)
        # diversify over anime_idx in final order, then map back to frame rows
        chosen = diversify(ranked, self.vocab_franchise, k, max_per_franchise)
        chosen = order_franchises(chosen, self.vocab_franchise, self.vocab_year, franchise_order)
        row_of = {int(i): int(r) for r, i in zip(order, idx[order], strict=True)}

        out = []
        for i in chosen:
            row = frame.iloc[row_of[int(i)]]
            item = self.card(int(self.vocab_ids[i]))
            item["score"] = float(scores[row_of[int(i)]])
            if explain:
                item["reasons"] = self._reasons(int(i), row, data, pool)
                if int(i) in finds:
                    item["reasons"].insert(0, {"kind": "find"})
            out.append(item)
        return out

    def _single_model(self, name: str, data, allowed: np.ndarray, k: int,
                      max_per_franchise: int | None, explain: bool,
                      franchise_order: str = "model") -> list[dict]:
        src = self.models[name]
        x = INPUTS[src.input](data)
        scores = np.asarray(src.model.score(x), np.float64)[0]
        scores = np.where(allowed, scores, -np.inf)
        order = np.argsort(-scores, kind="stable")
        order = order[np.isfinite(scores[order])]
        out = []
        chosen = order_franchises(diversify(order, self.vocab_franchise, k, max_per_franchise),
                                  self.vocab_franchise, self.vocab_year, franchise_order)
        for i in chosen:
            item = self.card(int(self.vocab_ids[i]))
            item["score"] = float(scores[i])
            if explain:
                item["reasons"] = self._item_item_reasons(src.model, x, int(i)) + [
                    {"kind": "sources", "names": [name]}]
            out.append(item)
        return out

    def _item_item_reasons(self, model, x, i: int) -> list[dict]:
        """For linear item-item models (EASE, ItemKNN, RP3beta) the score is an exact sum
        over the profile, so "because you liked X" is the top terms of that sum."""
        if getattr(model, "B", None) is not None:
            col = model.B[x.indices, i]
        elif getattr(model, "W", None) is not None:
            col = model.W[x.indices][:, i].toarray().ravel()
        else:
            return []
        contrib = x.data * col
        return [{"kind": "because_you_liked", "anime_id": int(self.vocab_ids[x.indices[j]]),
                 "title": self._title(int(x.indices[j])),
                 "weight": round(float(contrib[j]), 4)}
                for j in np.argsort(-contrib)[:2] if contrib[j] > 0]

    def _popular(self, k: int, allowed: np.ndarray, max_per_franchise: int | None
                 ) -> list[dict]:
        pop = self.ctx.item_features["item_log_n_ratings"].reindex(
            np.arange(self.n_items)).to_numpy(np.float64)
        pop = np.where(allowed, pop, -np.inf)
        order = np.argsort(-pop, kind="stable")
        order = order[np.isfinite(pop[order])]
        out = []
        for i in diversify(order, self.vocab_franchise, k, max_per_franchise):
            item = self.card(int(self.vocab_ids[i]))
            item["score"] = float(pop[i])
            item["reasons"] = [{"kind": "popular"}]
            out.append(item)
        return out

    def _title(self, idx: int) -> str:
        aid = int(self.vocab_ids[idx])
        r = self.catalog.loc[aid]
        return r["title_english"] if isinstance(r["title_english"], str) else r["title"]

    def _reasons(self, i: int, row: pd.Series, data, pool: list[Source] | None = None
                 ) -> list[dict]:
        reasons: list[dict] = []
        ease = self.models.get("ease")
        if ease is not None and getattr(ease.model, "B", None) is not None:
            g = data.grade
            contrib = g.data * ease.model.B[g.indices, i]
            for j in np.argsort(-contrib)[:2]:
                if contrib[j] > 0:
                    src = int(g.indices[j])
                    reasons.append({"kind": "because_you_liked",
                                    "anime_id": int(self.vocab_ids[src]),
                                    "title": self._title(src),
                                    "weight": round(float(contrib[j]), 4)})
        if row.get("prequel_n_rated", 0) > 0:
            pre = self.ctx.prequel[i].indices
            rated = set(data.rating.indices.tolist())
            for j in pre:
                if int(j) in rated:
                    reasons.append({"kind": "continuation", "anime_id": int(self.vocab_ids[j]),
                                    "title": self._title(int(j)),
                                    "liked": bool(row["prequel_mean_z"] > 0)})
                    break
        if row.get("franchise_n_rated", 0) > 0 and row.get("franchise_mean_z", 0) <= DISLIKE_Z:
            # say it openly: the title is shown although its franchise was rated low
            same = [int(j) for j in data.rating.indices
                    if self.vocab_franchise[j] == self.vocab_franchise[i]]
            told = {r.get("anime_id") for r in reasons if r["kind"] == "continuation"}
            if same:
                ratings = dict(zip(data.rating.indices.tolist(), data.rating.data.tolist(),
                                   strict=True))
                j = min(same, key=lambda a: ratings[a])
                if int(self.vocab_ids[j]) not in told:
                    reasons.append({"kind": "franchise_rated_low",
                                    "anime_id": int(self.vocab_ids[j]),
                                    "title": self._title(j), "rating": _py(ratings[j])})
        for group in ("studio", "director"):
            if row.get(f"{group}_n_rated", 0) >= 2 and row.get(f"{group}_mean_z", 0) > 0.3:
                reasons.append({"kind": f"{group}_you_rate_high",
                                "n_rated": int(row[f"{group}_n_rated"]),
                                "mean_z": round(float(row[f"{group}_mean_z"]), 2)})
        reasons.append({"kind": "sources",
                        "names": [s.name for s in (pool or self.pool_sources)
                                  if row.get(f"{s.name}_in_top", 0) == 1]})
        return reasons

    # ------------------------------------------------------------------ similar

    def similar(self, anime_id: int, k: int = 20, include_adult: bool = False,
                exclude_franchise: bool = True, mode: str = "auto") -> list[dict]:
        anime_id = int(anime_id)
        own_franchise = _py(self.catalog.loc[anime_id, "franchise_id"])
        ease = self.models.get("ease")
        use_collab = mode == "collaborative" or (
            mode == "auto" and anime_id in self.vocab_pos and ease is not None)
        if use_collab and anime_id in self.vocab_pos and ease is not None:
            i = self.vocab_pos[anime_id]
            s = np.array(ease.model.B[i], dtype=np.float64)
            allowed = self.vfilter.mask(RequestFilters(include_adult=include_adult,
                                                       exclude_ids=frozenset({anime_id})))
            if exclude_franchise and own_franchise is not None:
                allowed &= self.vocab_franchise != own_franchise
            s[~allowed] = -np.inf
            order = np.argsort(-s)[:k]
            order = order[np.isfinite(s[order])]
            return [dict(self.card(int(self.vocab_ids[j])), score=float(s[j]),
                         reasons=[{"kind": "watched_together"}]) for j in order]
        return self._similar_content(anime_id, k, include_adult, exclude_franchise,
                                     own_franchise)

    def _similar_content(self, anime_id: int, k: int, include_adult: bool,
                         exclude_franchise: bool, own_franchise) -> list[dict]:
        if self.text_index is None:
            return []
        pos = self.text_index._pos[anime_id]
        q = self.text_index.index.reconstruct(pos)[None, :]
        ids, sims = self.text_index.search(q, k + 50, include_adult=include_adult,
                                           require_synopsis=True)
        fr = self.catalog["franchise_id"]
        out = []
        for a, s in zip(ids[0], sims[0], strict=True):
            if a < 0 or a == anime_id:
                continue
            if exclude_franchise and own_franchise is not None and fr.get(a) == own_franchise:
                continue
            out.append(dict(self.card(int(a)), score=float(s),
                            reasons=[{"kind": "similar_description"}]))
            if len(out) == k:
                break
        return out

    # ------------------------------------------------------------------ search

    def embed_query(self, query: str) -> np.ndarray:
        # the prefix must match how the index was built (e5: "query: ", bge-m3: none)
        prefix = self.search_spec["query_prefix"]
        return self.encoder().encode([prefix + query], normalize_embeddings=True)

    def search(
        self,
        query: str,
        k: int = 20,
        include_adult: bool = False,
        require_synopsis: bool = True,
        ratings: dict[int, float] | None = None,
        personalize: float = 0.5,
        query_vector: np.ndarray | None = None,
        allowed_ids: np.ndarray | None = None,
    ) -> list[dict]:
        if self.search_index is None:
            return []
        rated = {int(a): float(r) for a, r in (ratings or {}).items()}
        q = self.embed_query(query) if query_vector is None else query_vector
        personal = bool(rated) and personalize > 0
        w = self.search_spec["popularity_weight"]
        # the popularity prior re-orders the top-100 by cosine, as on the benchmark
        pool = (max(5 * k, 100) if personal or w else k) + len(rated)
        ids, sims = self.search_index.search(q, pool, include_adult=include_adult,
                                             require_synopsis=require_synopsis,
                                             allowed_ids=allowed_ids)
        keep = (ids[0] >= 0) & ~np.isin(ids[0], list(rated))
        ids, sims = ids[0][keep], sims[0][keep].astype(np.float64)
        final = sims + w * self._pop_z.reindex(ids).fillna(0).to_numpy() if w else sims
        pers = np.full(len(ids), np.nan)

        if personal:
            name = next((n for n in PERSONAL_SOURCE_PREFERENCE if n in self.models), None)
            data = profile_split(rated, self.vocab_pos, self.n_items, self.cfg.labels)
            if name is not None and data.rating.nnz:
                src = self.models[name]
                scores = src.model.score(INPUTS[src.input](data))[0]
                pers = np.array([scores[self.vocab_pos[a]] if a in self.vocab_pos else np.nan
                                 for a in ids])
                # a title outside the vocabulary gets an average personal score, not a penalty
                final = _zscore(final) + personalize * _zscore(pers)

        order = np.argsort(-final, kind="stable")[:k]
        out = []
        for j in order:
            item = self.card(int(ids[j]))
            item.update(score=float(final[j]), similarity=float(sims[j]),
                        personal=None if np.isnan(pers[j]) else float(pers[j]))
            item["reasons"] = [{"kind": "matches_query"}]
            out.append(item)
        return out

    # ------------------------------------------------------------------ ask

    def plan_filter(self, plan) -> np.ndarray | None:
        """Catalog allow-list from the *explicit* constraints of a QueryPlan: years,
        formats, excluded themes. Wanted tags are not a filter (see `ask`)."""
        c = self.catalog
        year = c["year"].astype("float")
        m = np.ones(len(c), bool)
        if plan.year_min is not None:
            m &= (year >= plan.year_min).fillna(False).to_numpy()
        if plan.year_max is not None:
            m &= (year <= plan.year_max).fillna(False).to_numpy()
        if plan.formats:
            fmt = c["format"].fillna(c["mal_type"]).fillna("").str.upper()
            m &= fmt.isin(plan.formats).to_numpy()
        ids = c["anime_id"].to_numpy()
        for t in plan.exclude_tags:
            m &= ~np.isin(ids, self.tag_titles.get(t, []))
        return None if m.all() else ids[m]

    def tag_match(self, anime_ids: np.ndarray, tags: list[str]) -> np.ndarray:
        """Share of the wanted tags each title carries (0..1)."""
        if not tags:
            return np.zeros(len(anime_ids))
        hits = sum(np.isin(anime_ids, self.tag_titles.get(t, [])).astype(float) for t in tags)
        return hits / len(tags)

    def ask(self, plan, k: int = 20, include_adult: bool = False,
            ratings: dict[int, float] | None = None, personalize: float = 0.5,
            tag_weight: float = 0.5) -> dict:
        """Wanted tags re-rank instead of filter: measured on live queries, the LLM adds
        plausible-but-unrequested tags ("psychological", "plot continuity" for a plain
        plot description), and as a hard AND-filter they silently remove good matches.
        Hard filters are kept for what the user said explicitly (years, format, "no X")."""
        allowed = self.plan_filter(plan)
        q = self.embed_query(plan.search_text)
        refs = []
        for title in plan.reference_titles[:3]:
            hit = self.lookup(title, limit=1, include_adult=include_adult)
            if hit:
                refs.append(dict(hit[0], _asked=title))
        if refs and self.search_index is not None:
            idx = self.search_index       # same space as the query vector
            vecs = [idx.index.reconstruct(idx._pos[r["anime_id"]])
                    for r in refs if r["anime_id"] in idx._pos]
            if vecs:
                # half "what you described", half "titles you named"
                q = q / np.linalg.norm(q) + np.mean(vecs, axis=0, keepdims=True)
        # hide strong references ("like Monster") together with their franchise
        strong = {t.lower() for t in plan.exclude_references}
        ref_franchises = {self.catalog.loc[r["anime_id"], "franchise_id"] for r in refs
                          if r["_asked"].lower() in strong}
        ref_ids = set(self.catalog.loc[self.catalog["franchise_id"].isin(ref_franchises),
                                       "anime_id"].astype(int))
        pool = max(5 * k, 100) if plan.tags else k + len(ref_ids)
        items = self.search(plan.search_text, pool, include_adult,
                            require_synopsis=True, ratings=ratings, personalize=personalize,
                            query_vector=q, allowed_ids=allowed)
        items = [it for it in items if it["anime_id"] not in ref_ids]
        if plan.tags and items:
            ids = np.array([it["anime_id"] for it in items])
            match = self.tag_match(ids, plan.tags)
            final = _zscore(np.array([it["score"] for it in items])) + tag_weight * match
            order = np.argsort(-final, kind="stable")
            items = [dict(items[j], score=float(final[j]), tag_match=float(match[j]))
                     for j in order]
        return {"items": items[:k],
                "meta": {"plan": plan.model_dump(),
                         "references": [{"anime_id": r["anime_id"], "title": r["title"]}
                                        for r in refs],
                         "n_allowed": None if allowed is None else int(len(allowed))}}
