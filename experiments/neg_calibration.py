"""One-off: is the ranker calibrated on titles from franchises the user disliked?
Compare the hit rate (held-out positive) of such titles with other titles at the same ranks."""
from pathlib import Path

import numpy as np
import pandas as pd

from anime_recsys.config import load_config
from anime_recsys.data.matrices import load_split
from anime_recsys.models.base import load_pickle
from anime_recsys.ranking.context import ItemContext
from anime_recsys.ranking.features import build_frame
from anime_recsys.ranking.train import load_sources

cfg = load_config()
run = Path(cfg.paths.artifacts) / "v2-baselines"
ranker = load_pickle(run / "ranker" / "ranker.pkl")
ctx = ItemContext.build(cfg.paths.lake)
sources = load_sources(run, cfg)
test = load_split(cfg.paths.lake, "test", max_users=5000, seed=cfg.seed)

for name, data in (("full", test), ("20 ratings", test.truncated(20, seed=cfg.seed))):
    f = build_frame(data, sources, ctx)
    f["s"] = ranker["model"].predict(f[ranker["features"]].astype(np.float32))
    f["rank"] = f.groupby("user")["s"].rank(ascending=False, method="first")
    f["hit"] = f["label"] > 0
    f["fr"] = np.select(
        [f.franchise_n_rated == 0, f.franchise_mean_z <= -1, f.franchise_mean_z < 0.5],
        ["not rated", "DISLIKED (z<=-1)", "neutral"], "liked")
    f["band"] = pd.cut(f["rank"], [0, 10, 30, 100, 10_000], labels=["1-10", "11-30", "31-100", ">100"])
    t = (f.groupby(["band", "fr"], observed=True)["hit"].agg(["mean", "size"])
         .unstack("fr"))
    print(f"\n=== {name}: hit rate (share of held-out positives) by rank band x franchise state")
    print(t["mean"].round(3).to_string())
    print("rows:")
    print(t["size"].to_string())
