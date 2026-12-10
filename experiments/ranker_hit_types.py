"""One-off: does the CatBoost ranker keep the niche hits that only ALS / tags find?
Recall@20 by type of hidden positive, ranker vs single sources, on 5 k TEST users
(the ranker is trained on val users, so val would flatter it)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from anime_recsys.config import load_config
from anime_recsys.data.matrices import load_split
from anime_recsys.evaluation.metrics import ndcg_at_k
from anime_recsys.evaluation.protocol import rank_split
from anime_recsys.models.base import load_pickle
from anime_recsys.ranking.context import ItemContext
from anime_recsys.ranking.features import INPUTS, build_frame
from anime_recsys.ranking.train import load_sources, rank_frame

pd.set_option("display.width", 250)
cfg = load_config()
lake = Path(cfg.paths.lake)
run = Path(cfg.paths.artifacts) / "v2-baselines"
items = pd.read_parquet(lake / "items").sort_values("anime_idx").reset_index(drop=True)
cat = pd.read_parquet(lake / "catalog" / "anime.parquet").set_index("anime_id").reindex(
    items["anime_id"])
n = items["n_ratings"].to_numpy(np.float64)
order = np.argsort(-n)
cum = np.cumsum(n[order]) / n.sum()
band = np.empty(len(n), dtype=object)
band[order] = np.where(cum <= 1 / 3, "head", np.where(cum <= 2 / 3, "mid", "tail"))
pop_rank = np.empty(len(n))
pop_rank[order] = np.arange(len(n))
fr = cat["franchise_id"].to_numpy(np.int64)
fr_codes, fr_idx = np.unique(fr, return_inverse=True)
F = csr_matrix((np.ones(len(n), np.float32), (np.arange(len(n)), fr_idx)),
               shape=(len(n), len(fr_codes)))

ranker = load_pickle(run / "ranker" / "ranker.pkl")
ctx = ItemContext.build(lake)
sources = load_sources(run, cfg)
pool = ranker.get("sources") or [s.name for s in sources if f"{s.name}_score" in ranker["features"]]
print("ranker pool:", pool)
test = load_split(lake, "test", max_users=5000, seed=cfg.seed)

for vname, data in (("full", test), ("5", test.truncated(5, seed=cfg.seed))):
    prof = (csr_matrix((np.ones_like(data.rating.data), data.rating.indices, data.rating.indptr),
                       shape=data.rating.shape) @ F).tocsr()
    prof_fr = [set(fr_codes[prof.indices[prof.indptr[u]:prof.indptr[u + 1]]])
               for u in range(data.n_users)]
    ranks = {}
    f = build_frame(data, [s for s in sources if s.name in pool], ctx)
    s = ranker["model"].predict(f[ranker["features"]].astype(np.float32))
    ranks["RANKER"] = rank_frame(f, s, k=100)
    del f
    for src in sources:
        if src.name in ("ease", "multivae", "bert", "als", "rp3beta", "tags", "popular"):
            ranks[src.name] = rank_split(src.model.score, data, INPUTS[src.input](data), k=100)
    rows = []
    for u, rel in data.holdout.items():
        for i in rel:
            rows.append((u, i, "continuation" if fr[i] in prof_fr[u] else f"new-{band[i]}"))
    pos = pd.DataFrame(rows, columns=["u", "i", "kind"])
    summary = {}
    for m, r in ranks.items():
        top = {u: set(r.get(u, [])[:20]) for u in data.holdout}
        pos[m] = [i in top[u] for u, i in zip(pos["u"], pos["i"], strict=True)]
        users = [u for u, rel in data.holdout.items() if rel]
        t10 = np.array([list(r[u][:10]) for u in users])
        cont = np.mean([[fr[i] in prof_fr[u] for i in r[u][:10]] for u in users])
        summary[m] = {"ndcg@10": np.mean([ndcg_at_k(r.get(u, []), data.holdout[u], 10)
                                          for u in users]),
                      "head%@10": np.mean(band[t10] == "head"), "cont%@10": cont,
                      "pop_rank@10": np.median(pop_rank[t10])}
    print(f"\n######## test, {vname} ratings ########")
    print(pd.DataFrame(summary).T.round(3).to_string())
    k = pos.groupby("kind")[list(ranks)].mean().T
    k.loc["positives share"] = pos["kind"].value_counts(normalize=True)
    print("\n-- recall@20 by type of hidden positive")
    print(k.round(3).to_string())
    niche = pos["kind"].isin(["new-mid", "new-tail"])
    for m in ("als", "tags", "multivae", "bert"):
        mine = pos[m] & niche & ~pos["RANKER"]
        print(f"niche hits of {m} in its top-20 that the ranker drops from its top-20: "
              f"{int(mine.sum())} of {int((pos[m] & niche).sum())}")
