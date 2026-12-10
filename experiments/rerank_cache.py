"""One-off: cache the working ranker's top-150 candidates (with every source's rank/score)
for 5 k val users the ranker was NOT trained on, so post-ranking heuristics can be tuned
cleanly and quickly. Writes artifacts/experiments/rerank/{full,20,5}.parquet + holdout.pkl."""
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from anime_recsys.config import load_config
from anime_recsys.data.matrices import COLUMNS, SplitData, _csr, n_items_in_lake
from anime_recsys.models.base import load_pickle
from anime_recsys.ranking.context import ItemContext
from anime_recsys.ranking.features import build_frame
from anime_recsys.ranking.train import load_sources

N_USERS, TOP = 5000, 150
cfg = load_config()
lake = Path(cfg.paths.lake)
run = Path(cfg.paths.artifacts) / "v2-baselines"
out = Path("artifacts/experiments/rerank")
out.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(lake / "interactions" / "split=val", columns=COLUMNS)
all_users = np.unique(df["user_idx"].to_numpy())
# the exact users load_split(max_users=train_users, seed) gave the ranker
trained = np.random.default_rng(cfg.seed).choice(all_users, size=cfg.ranker.train_users,
                                                 replace=False)
fresh = np.setdiff1d(all_users, trained)
keep = np.sort(np.random.default_rng(7).choice(fresh, size=N_USERS, replace=False))
df = df.loc[df["user_idx"].isin(keep)]
users, inv = np.unique(df["user_idx"].to_numpy(), return_inverse=True)
df = df.assign(user_idx=inv.astype(np.int32))
n_items = n_items_in_lake(lake)
vis, hold = df.loc[~df["is_holdout"]], df.loc[df["is_holdout"] & (df["label"] == 1)]
holdout: dict[int, dict[int, int]] = {}
for u, a, g in zip(hold["user_idx"], hold["anime_idx"], hold["grade"], strict=True):
    holdout.setdefault(int(u), {})[int(a)] = int(g)
val = SplitData(split="val_fresh", n_items=n_items, users=users,
                rating=_csr(vis, "rating", len(users), n_items, np.float32),
                grade=_csr(vis.assign(grade=vis["grade"].astype(np.float32)), "grade",
                           len(users), n_items, np.float32),
                z=_csr(vis, "z", len(users), n_items, np.float32), holdout=holdout)
print(f"{len(users)} fresh val users (not in the ranker's {len(trained)})", flush=True)

ranker = load_pickle(run / "ranker" / "ranker.pkl")
ctx = ItemContext.build(lake)
sources = load_sources(run, cfg)
pool = ranker.get("sources") or [s.name for s in sources if f"{s.name}_score" in ranker["features"]]
sources = [s for s in sources if s.name in pool]

variants = {"full": val, "20": val.truncated(20, seed=cfg.seed), "5": val.truncated(5, seed=cfg.seed)}
profiles = {}
for name, data in variants.items():
    t = time.time()
    f = build_frame(data, sources, ctx)
    f["s"] = ranker["model"].predict(f[ranker["features"]].astype(np.float32))
    keep_cols = ["user", "anime_idx", "label", "s", "franchise_n_rated", "franchise_mean_z"] + [
        c for c in f.columns if c.endswith("_rank") or c.endswith("_score")]
    f = f[keep_cols].sort_values(["user", "s"], ascending=[True, False])
    f["s_rank"] = f.groupby("user", sort=False).cumcount() + 1
    # ranker's top plus each personalised source's own top-50 (for slot / fusion rules)
    near = (f["s_rank"] <= TOP) | (f["als_rank"] <= 50) | (f["multivae_rank"] <= 50) | (
        f["bert_rank"] <= 50) | (f["tags_rank"] <= 30)
    f = f.loc[near].reset_index(drop=True)
    f.to_parquet(out / f"{name}.parquet")
    r = data.rating
    profiles[name] = {u: (r.indices[r.indptr[u]:r.indptr[u + 1]].copy(),
                          r.data[r.indptr[u]:r.indptr[u + 1]].copy())
                      for u in range(data.n_users)}
    print(f"{name}: {len(f):,} rows in {time.time() - t:.0f}s", flush=True)
    del f
with open(out / "holdout.pkl", "wb") as fh:
    pickle.dump({"holdout": holdout, "profiles": profiles, "exclude": {
        u: val.rating.indices[val.rating.indptr[u]:val.rating.indptr[u + 1]].copy()
        for u in range(val.n_users)}}, fh)
print("done")
