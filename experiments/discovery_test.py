"""One-off: confirm the discovery presets on 5 k TEST users with the exact serving code
(serving.recommender: discovery_scores -> mmr_order -> insert_finds -> diversify)."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from anime_recsys.config import load_config
from anime_recsys.data.matrices import load_split
from anime_recsys.evaluation.metrics import ndcg_at_k
from anime_recsys.models.base import load_pickle
from anime_recsys.ranking.context import ItemContext
from anime_recsys.ranking.features import build_frame
from anime_recsys.ranking.train import load_sources
from anime_recsys.serving.recommender import (
    DISCOVERY,
    MMR_LAMBDA,
    discovery_scores,
    diversify,
    head_mask,
    insert_finds,
    mmr_order,
    tag_vectors,
)

pd.set_option("display.width", 250)
K = 10
cfg = load_config()
lake = Path(cfg.paths.lake)
run = Path(cfg.paths.artifacts) / "v2-baselines"
ctx = ItemContext.build(lake)
n = ctx.n_items
log_pop = ctx.item_features["item_log_n_ratings"].reindex(np.arange(n)).fillna(0).to_numpy()
head = head_mask(np.expm1(log_pop))
cat = pd.read_parquet(lake / "catalog" / "anime.parquet").set_index("anime_id").reindex(ctx.anime_ids)
fr = cat["franchise_id"].fillna(-1).to_numpy(np.int64)
genres = [set(g) if isinstance(g, np.ndarray) else set() for g in cat["genres"]]
T = tag_vectors(pd.read_parquet(lake / "catalog" / "tags.parquet"), ctx.anime_ids)

ranker = load_pickle(run / "ranker" / "ranker.pkl")
sources = load_sources(run, cfg)
pool = ranker.get("sources") or [s.name for s in sources if f"{s.name}_score" in ranker["features"]]
sources = [s for s in sources if s.name in pool]
test = load_split(lake, "test", max_users=5000, seed=cfg.seed)

CONFIGS = [(p, False) for p in DISCOVERY]

for vname, data in (("full", test), ("20", test.truncated(20, seed=cfg.seed)),
                    ("5", test.truncated(5, seed=cfg.seed))):
    f = build_frame(data, sources, ctx)
    f["s"] = ranker["model"].predict(f[ranker["features"]].astype(np.float32))
    r = data.rating
    prof_fr = [set(fr[r.indices[r.indptr[u]:r.indptr[u + 1]]].tolist()) for u in range(data.n_users)]
    groups = {u: (g["anime_idx"].to_numpy(), g["s"].to_numpy(),
                  g["franchise_n_rated"].to_numpy() > 0)
              for u, g in f.groupby("user", sort=False)}
    del f
    users = [u for u in groups if data.holdout.get(u)]
    rows = []
    for preset, mmr in CONFIGS:
        pw, fw, slots = DISCOVERY[preset]
        nd, finds, niche, ild, shown = [], [], [], [], set()
        for u in users:
            idx, s, cont = groups[u]
            sc = discovery_scores(s, log_pop[idx], cont, pw, fw)
            order = np.argsort(-sc, kind="stable")
            ranked = idx[order]
            if mmr:
                ranked = mmr_order(ranked, sc[order], T, MMR_LAMBDA, n=20)
            is_find = np.zeros(n, bool)
            is_find[idx[~cont]] = True
            is_find &= ~head
            if slots == -1:
                ranked = np.concatenate([ranked[is_find[ranked]], ranked[~is_find[ranked]]])
            else:
                ranked, _ = insert_finds(ranked, is_find, slots)
            top = diversify(ranked, fr, K, 2)
            rel = data.holdout[u]
            nd.append(ndcg_at_k(list(top), rel, K))
            nic = np.array([fr[i] not in prof_fr[u] and not head[i] for i in top])
            hit = np.array([int(i) in rel for i in top])
            finds.append((hit & nic).sum())
            niche.append(nic.mean())
            ild.append(1 - np.mean([len(genres[a] & genres[b]) / max(len(genres[a] | genres[b]), 1)
                                    for a, b in combinations(top, 2)]))
            shown.update(int(i) for i in top)
        rows.append({"preset": preset + (" + MMR" if mmr else ""), "ndcg@10": np.mean(nd),
                     "finds/100u": 100 * np.mean(finds), "niche%": np.mean(niche),
                     "ild": np.mean(ild), "cov": len(shown) / n})
    t = pd.DataFrame(rows).set_index("preset")
    t["Δndcg%"] = 100 * (t["ndcg@10"] / t.loc["off", "ndcg@10"] - 1)
    t["Δfinds%"] = 100 * (t["finds/100u"] / t.loc["off", "finds/100u"] - 1)
    print(f"\n######## test, {vname} ratings, {len(users)} users ########")
    print(t.round(4).to_string(), flush=True)
