"""One-off: NDCG of the post-ranking franchise order rules on test users.

Applied the way the API does it: franchise cap first (2 per franchise, the UI default),
then the order rule, on the ranker's list."""
from pathlib import Path

import numpy as np
import pandas as pd

from anime_recsys.config import load_config
from anime_recsys.data.matrices import load_split
from anime_recsys.evaluation.metrics import evaluate
from anime_recsys.models.base import load_pickle
from anime_recsys.ranking.context import ItemContext
from anime_recsys.ranking.features import build_frame
from anime_recsys.ranking.train import load_sources, rank_frame
from anime_recsys.serving.recommender import diversify, order_franchises

cfg = load_config()
run = Path(cfg.paths.artifacts) / "v2-baselines"
ranker = load_pickle(run / "ranker" / "ranker.pkl")
ctx = ItemContext.build(cfg.paths.lake)
names = ranker.get("sources") or [n for n in cfg.ranker.sources
                                  if f"{n}_score" in ranker["features"]]
sources = load_sources(run, cfg, names)
cat = pd.read_parquet(Path(cfg.paths.lake) / "catalog" / "anime.parquet").set_index("anime_id")
franchise = cat["franchise_id"].reindex(ctx.anime_ids).fillna(-1).to_numpy(np.int64)
year = cat["year"].reindex(ctx.anime_ids).astype("float64").to_numpy()
test = load_split(cfg.paths.lake, "test", max_users=5000, seed=cfg.seed)

for name, data in (("full", test), ("20 ratings", test.truncated(20, seed=cfg.seed)),
                   ("5 ratings", test.truncated(5, seed=cfg.seed))):
    f = build_frame(data, sources, ctx)
    s = ranker["model"].predict(f[ranker["features"]].astype(np.float32))
    raw = rank_frame(f, s, k=200)
    for cap in (None, 2):
        capped = {u: diversify(np.asarray(v), franchise, 100, cap).tolist() for u, v in raw.items()}
        for mode in ("model", "release", "grouped"):
            ranked = {u: order_franchises(np.asarray(v), franchise, year, mode).tolist()
                      for u, v in capped.items()}
            r = evaluate(ranked, data.holdout, ks=(10,))
            print(f"{name:11s} cap={cap!s:4s} {mode:8s} ndcg@10={r['ndcg@10']:.4f} "
                  f"recall@10={r['recall@10']:.4f}", flush=True)
