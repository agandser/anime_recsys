"""One-off: what is each candidate model good at? Diagnostics on 5 k VAL users (not test:
rules we design from this must not be tuned on the test set).

Per model and profile length (full / 20 / 5 ratings):
  quality      ndcg@10, recall@20
  shape        coverage, popularity of what it shows, continuations share, genre diversity,
               year of recs
  hit types    recall@20 split by what the hidden positive is: a continuation of a rated
               franchise / a new franchise from the head / mid / long tail of popularity
  exclusivity  hits nobody else finds in their top-20
  segments     ndcg@10 by profile size and by how mainstream the user is
  genre/format/era  recall@20 of positives of that kind
  overlap      top-10 Jaccard between models; oracle = per-user best model
Rankings are cached in artifacts/experiments/baseline_rankings.npz for follow-up questions.
"""
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from anime_recsys.config import load_config
from anime_recsys.data.matrices import load_split
from anime_recsys.evaluation.metrics import ndcg_at_k
from anime_recsys.evaluation.protocol import rank_split
from anime_recsys.ranking.features import INPUTS
from anime_recsys.ranking.train import load_sources

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
K, KR = 10, 20
cfg = load_config()
lake = Path(cfg.paths.lake)
run = Path(cfg.paths.artifacts) / "v2-baselines"
out_dir = Path("artifacts/experiments")
out_dir.mkdir(parents=True, exist_ok=True)

items = pd.read_parquet(lake / "items").sort_values("anime_idx").reset_index(drop=True)
cat = pd.read_parquet(lake / "catalog" / "anime.parquet").set_index("anime_id").reindex(
    items["anime_id"])
n_items = len(items)
n_ratings = items["n_ratings"].to_numpy(np.float64)
# popularity bands by share of all ratings: head = titles holding the top third of ratings
order = np.argsort(-n_ratings)
cum = np.cumsum(n_ratings[order]) / n_ratings.sum()
band = np.empty(n_items, dtype=object)
band[order] = np.where(cum <= 1 / 3, "head", np.where(cum <= 2 / 3, "mid", "tail"))
pop_rank = np.empty(n_items)
pop_rank[order] = np.arange(n_items)
print("titles per band:", pd.Series(band).value_counts().to_dict())

fr = cat["franchise_id"].to_numpy(np.int64)
fr_codes, fr_idx = np.unique(fr, return_inverse=True)
F = csr_matrix((np.ones(n_items, np.float32), (np.arange(n_items), fr_idx)),
               shape=(n_items, len(fr_codes)))
year = cat["year"].astype(float).to_numpy()
fmt = cat["format"].fillna("OTHER").to_numpy()
genres = [set(g) if isinstance(g, np.ndarray) else set() for g in cat["genres"]]
top_genres = pd.Series([g for gs in genres for g in gs]).value_counts().head(14).index.tolist()

sources = load_sources(run, cfg)
val = load_split(lake, "val", max_users=5000, seed=cfg.seed + 1)
variants = {"full": val, "20": val.truncated(20, seed=cfg.seed),
            "5": val.truncated(5, seed=cfg.seed)}

# user descriptors (from the full visible profile)
n_rated = np.diff(val.rating.indptr)
main = np.array([np.median(pop_rank[val.rating.indices[val.rating.indptr[u]:val.rating.indptr[u + 1]]])
                 if n_rated[u] else np.nan for u in range(val.n_users)])
size_seg = pd.cut(n_rated, [0, 30, 100, 300, 10**6], labels=["<30", "30-100", "100-300", "300+"])
main_seg = pd.qcut(main, 3, labels=["mainstream", "middle", "niche"])

rankings: dict[tuple[str, str], np.ndarray] = {}
for vname, data in variants.items():
    for s in sources:
        t = time.time()
        r = rank_split(s.model.score, data, INPUTS[s.input](data), k=100)
        rankings[(vname, s.name)] = np.array([r[u] for u in range(data.n_users)])
        print(f"{vname:>4} {s.name:<9} ranked in {time.time() - t:.0f}s", flush=True)
np.savez_compressed(out_dir / "baseline_rankings.npz",
                    **{f"{v}|{m}": a for (v, m), a in rankings.items()})
models = [s.name for s in sources]


def gjacc(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


report = []
for vname, data in variants.items():
    prof = (csr_matrix((np.ones_like(data.rating.data), data.rating.indices, data.rating.indptr),
                       shape=data.rating.shape) @ F).tocsr()
    prof_fr = [set(fr_codes[prof.indices[prof.indptr[u]:prof.indptr[u + 1]]])
               for u in range(data.n_users)]
    # hidden positives and their type
    pos = []
    for u, rel in data.holdout.items():
        for i, g in rel.items():
            kind = "continuation" if fr[i] in prof_fr[u] else f"new-{band[i]}"
            pos.append((u, i, g, kind, fmt[i], year[i], genres[i]))
    pos = pd.DataFrame(pos, columns=["u", "i", "g", "kind", "fmt", "year", "genres"])
    users = sorted(u for u, r in data.holdout.items() if r)

    rows, nd_all, hits20 = [], {}, {}
    for m in models:
        R = rankings[(vname, m)]
        nd = np.array([ndcg_at_k(R[u], data.holdout[u], K) for u in users])
        nd_all[m] = nd
        top20 = {u: set(R[u, :KR]) for u in users}
        hits20[m] = top20
        pos[m] = [i in top20[u] for u, i in zip(pos["u"], pos["i"], strict=True)]
        top10 = R[users, :K]
        cont = np.mean([[fr[i] in prof_fr[u] for i in R[u, :K]] for u in users])
        ild = np.mean([1 - np.mean([gjacc(genres[a], genres[b]) for a, b in combinations(R[u, :K], 2)])
                       for u in users[:1500]])
        rows.append({
            "model": m, "ndcg@10": nd.mean(),
            "recall@20": pos.groupby("u")[m].mean().mean(),
            "cov@10": len(np.unique(top10)) / n_items,
            "pop_rank@10": np.median(pop_rank[top10]),
            "head%@10": np.mean(band[top10] == "head"),
            "cont%@10": cont, "genre_div@10": ild,
            "year@10": np.nanmean(year[top10]),
        })
    base = pd.DataFrame(rows).set_index("model")

    # recall by hit type (micro: share of positives of that type found in top-20)
    by_kind = pos.groupby("kind")[models].mean().T
    by_kind.loc["positives share"] = pos["kind"].value_counts(normalize=True)
    # exclusivity: hits in my top-20 that no other model has in its top-20
    excl = {}
    for m in models:
        others = [o for o in models if o != m and o not in ("popular",)]
        hit = pos[m]
        nobody = ~pos[others].any(axis=1)
        excl[m] = {"hits": int(hit.sum()), "exclusive": int((hit & nobody).sum()),
                   "exclusive_new_tail+mid": int((hit & nobody & pos["kind"].isin(
                       ["new-tail", "new-mid"])).sum())}
    excl = pd.DataFrame(excl).T

    print(f"\n\n######## profile: {vname} ratings, {len(users)} val users ########")
    print("\n-- quality & shape (pop_rank: median popularity rank of shown titles, 0 = most popular)")
    print(base.round(3).to_string())
    print("\n-- recall@20 by type of hidden positive")
    print(by_kind.round(3).to_string())
    print("\n-- hits in top-20 that no other personalised model has in its top-20")
    print(excl.to_string())

    nd_df = pd.DataFrame(nd_all)
    oracle = nd_df.max(axis=1).mean()
    best_single = nd_df.mean().max()
    print(f"\n-- oracle (best model per user) ndcg@10 = {oracle:.3f} vs best single "
          f"{best_single:.3f}; winner share: "
          f"{nd_df.idxmax(axis=1)[nd_df.max(axis=1) > 0].value_counts(normalize=True).round(3).to_dict()}")

    if vname == "full":
        seg = pd.DataFrame({"size": np.asarray(size_seg)[users], "main": np.asarray(main_seg)[users]})
        for col in ("size", "main"):
            t = nd_df.groupby(seg[col].to_numpy(), observed=True).mean()
            t["n users"] = seg[col].value_counts()
            print(f"\n-- ndcg@10 by user {col}")
            print(t.round(3).to_string())
        top10s = {m: rankings[("full", m)][users, :K] for m in models}
        ov = pd.DataFrame(index=models, columns=models, dtype=float)
        for a in models:
            for b in models:
                ov.loc[a, b] = np.mean([len(set(x) & set(y)) / len(set(x) | set(y))
                                        for x, y in zip(top10s[a], top10s[b], strict=True)])
        print("\n-- top-10 overlap (Jaccard)")
        print(ov.round(2).to_string())

    if vname in ("full", "5"):
        g = {gn: pos.loc[pos["genres"].map(lambda s, gn=gn: gn in s), models].mean()
             for gn in top_genres}
        g = pd.DataFrame(g).T
        g["n pos"] = [pos["genres"].map(lambda s, gn=gn: gn in s).sum() for gn in top_genres]
        print("\n-- recall@20 by genre of the hidden positive (relative to the row's best = 1.00)")
        rel = g[models].div(g[models].max(axis=1), axis=0)
        print(pd.concat([rel.round(2), g[["n pos"]]], axis=1).to_string())
        f = pos.groupby("fmt")[models].mean()
        f["n pos"] = pos["fmt"].value_counts()
        print("\n-- recall@20 by format")
        print(f.loc[f["n pos"] > 300].round(3).to_string())
        era = pd.cut(pos["year"], [0, 1999, 2009, 2015, 2030],
                     labels=["<2000", "2000-09", "2010-15", "2016+"])
        e = pos.groupby(era, observed=True)[models].mean()
        e["n pos"] = era.value_counts()
        print("\n-- recall@20 by release era")
        print(e.round(3).to_string())
