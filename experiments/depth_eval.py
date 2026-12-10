"""One-off: the "depth of finds" knob. A find must lie outside the popularity head; the head
is the most-rated titles that together hold `share` of all ratings. Deeper = bigger head
excluded = more obscure finds. Measured for "finds only" and "surprise" (2 slots) on 5 k
fresh val users (artifacts/experiments/rerank cache).

  head titles   how many titles count as "too popular" at this depth
  gems/100u     hidden positives in the top-10 from a new franchise outside THIS head
  gems⅓/100u    same, but always against the default head (1/3), to compare depths
  hits/100u     all hidden positives in the top-10
  list prec     share of finds-only list titles that are hidden positives
  med rank      median popularity rank of shown titles (0 = most rated title)
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from anime_recsys.config import load_config
from anime_recsys.serving.recommender import discovery_scores, diversify, head_mask, insert_finds

pd.set_option("display.width", 250)
K = 10
cfg = load_config()
lake = Path(cfg.paths.lake)
cache = Path("artifacts/experiments/rerank")
vname = sys.argv[1] if len(sys.argv) > 1 else "full"

items = pd.read_parquet(lake / "items").sort_values("anime_idx").reset_index(drop=True)
cat = pd.read_parquet(lake / "catalog" / "anime.parquet").set_index("anime_id").reindex(
    items["anime_id"])
nr = items["n_ratings"].to_numpy(np.float64)
log_pop = np.log1p(nr)
pop_rank = np.empty(len(nr))
pop_rank[np.argsort(-nr, kind="stable")] = np.arange(len(nr))
fr = cat["franchise_id"].to_numpy(np.int64)
base_head = head_mask(nr, 1 / 3)
data = pickle.loads((cache / "holdout.pkl").read_bytes())
holdout = data["holdout"]
frame = pd.read_parquet(cache / f"{vname}.parquet")
groups = {u: c for u, c in frame.groupby("user", sort=False)}
users = [u for u in groups if holdout.get(u)]
prof_fr = {u: set(fr[idx].tolist()) for u, (idx, _) in data["profiles"][vname].items()}

pre = {}
for u in users:
    c = groups[u]
    idx = c["anime_idx"].to_numpy()
    cont = c["franchise_n_rated"].to_numpy() > 0
    mixed = discovery_scores(c["s"].to_numpy(), log_pop[idx], cont, 0.25, 0.5)
    pre[u] = (idx[np.argsort(-mixed, kind="stable")], idx[~cont])

rows = []
for share in (1 / 3, 1 / 2, 2 / 3, 0.8, 0.9):
    head = head_mask(nr, share)
    for mode in ("finds only", "surprise (2 slots)"):
        gems, gems3, hits, prec, ranks, short = [], [], [], [], [], 0
        for u in users:
            ranked, new_items = pre[u]
            is_find = np.zeros(len(nr), bool)
            is_find[new_items] = True
            is_find &= ~head
            if mode == "finds only":
                only = ranked[is_find[ranked]]
                short += len(diversify(only, fr, K, 2)) < K
                ranked = np.concatenate([only, ranked[~is_find[ranked]]])
            else:
                ranked, _ = insert_finds(ranked, is_find, 2)
            top = diversify(ranked, fr, K, 2)
            rel = holdout[u]
            hit = np.array([int(i) in rel for i in top])
            new = np.array([fr[i] not in prof_fr[u] for i in top])
            gems.append((hit & new & ~head[top]).sum())
            gems3.append((hit & new & ~base_head[top]).sum())
            hits.append(hit.sum())
            prec.append(hit[is_find[top]].mean() if is_find[top].any() else np.nan)
            ranks.append(np.median(pop_rank[top]))
        rows.append({"depth (head share)": f"{share:.2f}", "mode": mode,
                     "head titles": int(head.sum()), "gems/100u": 100 * np.mean(gems),
                     "gems⅓/100u": 100 * np.mean(gems3), "hits/100u": 100 * np.mean(hits),
                     "find prec": np.nanmean(prec), "med rank": np.median(ranks),
                     "short lists%": 100 * short / len(users) if mode == "finds only" else np.nan})
        print(f"{vname} {share:.2f} {mode:<20} gems={100*np.mean(gems):.1f}", flush=True)

t = pd.DataFrame(rows).set_index(["depth (head share)", "mode"])
print(f"\n######## {vname} ratings, {len(users)} fresh val users ########")
print(t.round(3).to_string())
