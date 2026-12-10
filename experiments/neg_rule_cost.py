"""One-off: NDCG cost of hiding titles from franchises the user rated low."""
from pathlib import Path

import numpy as np

from anime_recsys.config import load_config
from anime_recsys.data.matrices import load_split
from anime_recsys.evaluation.metrics import evaluate
from anime_recsys.models.base import load_pickle
from anime_recsys.ranking.context import ItemContext
from anime_recsys.ranking.features import build_frame
from anime_recsys.ranking.train import load_sources, rank_frame

cfg = load_config()
run = Path(cfg.paths.artifacts) / "v2-baselines"
ranker = load_pickle(run / "ranker" / "ranker.pkl")
ctx = ItemContext.build(cfg.paths.lake)
sources = load_sources(run, cfg)
test = load_split(cfg.paths.lake, "test", max_users=5000, seed=cfg.seed)

for name, data in (("full", test), ("20 ratings", test.truncated(20, seed=cfg.seed)),
                   ("5 ratings", test.truncated(5, seed=cfg.seed))):
    f = build_frame(data, sources, ctx)
    s = ranker["model"].predict(f[ranker["features"]].astype(np.float32))
    for rule, thr in (("model as is", None), ("hide z<=-1", -1.0), ("hide z<=-1.5", -1.5)):
        sc = s if thr is None else np.where(
            (f.franchise_n_rated > 0) & (f.franchise_mean_z <= thr), s - 1e3, s)
        res = evaluate(rank_frame(f, sc, k=100), data.holdout, ks=(10,))
        print(f"{name:11s} {rule:13s} ndcg@10={res['ndcg@10']:.4f} recall@10={res['recall@10']:.4f}")
