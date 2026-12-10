"""One-off: post-ranking heuristics on top of the working ranker, measured on 5 k val users
the ranker never saw (cache from rerank_cache.py).

Every method reorders the ranker's candidates, then the serving default applies
(at most 2 titles per franchise), and we score the top-10.

Metrics (per user, averaged):
  ndcg@10   accuracy
  hits@10   hidden positives in top-10
  finds@10  hidden positives in top-10 that are a NEW franchise outside the popularity head
            ("приятная неожиданность" that actually landed), per 100 users
  new%      share of the top-10 from franchises the user has not rated
  niche%    share of the top-10 that is new franchise AND outside the head (what feels unexpected)
  ild       genre diversity: mean pairwise (1 - Jaccard) of MAL genres in the top-10
  miscal    KL(profile genre distribution || list genre distribution), Steck 2018; lower = the
            list mirrors the user's taste mix
  cov       catalog coverage of top-10 over all users
"""
import os
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from anime_recsys.config import load_config
from anime_recsys.evaluation.metrics import ndcg_at_k
from anime_recsys.serving.recommender import diversify, order_franchises

pd.set_option("display.width", 250)
K = 10
cfg = load_config()
lake = Path(cfg.paths.lake)
cache = Path("artifacts/experiments/rerank")
variants = sys.argv[1:] or ["full", "20", "5"]

# ---- item metadata ---------------------------------------------------------------
items = pd.read_parquet(lake / "items").sort_values("anime_idx").reset_index(drop=True)
cat = pd.read_parquet(lake / "catalog" / "anime.parquet").set_index("anime_id").reindex(
    items["anime_id"])
n_items = len(items)
nr = items["n_ratings"].to_numpy(np.float64)
order = np.argsort(-nr)
cum = np.cumsum(nr[order]) / nr.sum()
is_head = np.zeros(n_items, bool)
is_head[order[cum <= 1 / 3]] = True
log_pop = np.log1p(nr)
fr = cat["franchise_id"].to_numpy(np.int64)
year = cat["year"].astype(float).to_numpy()
genres = [set(g) if isinstance(g, np.ndarray) else set() for g in cat["genres"]]
glist = sorted({g for gs in genres for g in gs})
gidx = {g: k for k, g in enumerate(glist)}
G = np.zeros((n_items, len(glist)), np.float32)
for i, gs in enumerate(genres):
    for g in gs:
        G[i, gidx[g]] = 1.0

# content vectors for MMR similarity: AniList tags (weighted) + MAL genres, idf, L2
tags = pd.read_parquet(lake / "catalog" / "tags.parquet")
tags = tags.loc[tags["source"].isin(["anilist", "mal_genre"])]
pos = pd.Series(items.index.to_numpy(), index=items["anime_id"].to_numpy())
tags = tags.loc[tags["anime_id"].isin(pos.index)]
tcodes, tcol = np.unique(tags["tag"].to_numpy(), return_inverse=True)
T = csr_matrix((tags["weight"].to_numpy(np.float32), (tags["anime_id"].map(pos).to_numpy(), tcol)),
               shape=(n_items, len(tcodes)))
df_ = np.asarray((T > 0).sum(axis=0)).ravel()
T = csr_matrix(T.multiply(np.log(n_items / (1 + df_))[None, :]))
norm = np.sqrt(np.asarray(T.multiply(T).sum(axis=1)).ravel()) + 1e-9
T = csr_matrix(T.multiply(1 / norm[:, None])).astype(np.float32)

data = pickle.loads((cache / "holdout.pkl").read_bytes())
holdout = data["holdout"]


# ---- methods: (cands DataFrame of one user, ctx) -> ordered item array ----------------
def zs(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-9)


def by(score: np.ndarray, items_: np.ndarray) -> np.ndarray:
    return items_[np.argsort(-score, kind="stable")]


def m_base(c, u):
    return c["anime_idx"].to_numpy()


def m_pop(beta):
    def f(c, u):
        it = c["anime_idx"].to_numpy()
        return by(zs(c["s"].to_numpy()) - beta * zs(log_pop[it]), it)
    return f


def m_newfr(gamma):
    """penalise titles of franchises the user already rated (sequels go to their own shelf)"""
    def f(c, u):
        it = c["anime_idx"].to_numpy()
        cont = (c["franchise_n_rated"].to_numpy() > 0).astype(float)
        return by(zs(c["s"].to_numpy()) - gamma * cont, it)
    return f


def m_mix(beta, gamma):
    """one score: ranker - beta * popularity - gamma * already-rated franchise (z-scored)"""
    def f(c, u):
        it = c["anime_idx"].to_numpy()
        cont = (c["franchise_n_rated"].to_numpy() > 0).astype(float)
        return by(zs(c["s"].to_numpy()) - beta * zs(log_pop[it]) - gamma * cont, it)
    return f


def m_mmr(lam, n=20):
    """Maximal Marginal Relevance on tag/genre cosine (Carbonell & Goldstein 1998)."""
    def f(c, u):
        it = c["anime_idx"].to_numpy()[:150]
        rel = c["s"].to_numpy()[:150]
        rel = (rel - rel.min()) / (rel.max() - rel.min() + 1e-9)
        S = (T[it] @ T[it].T).toarray()
        chosen, maxsim = [], np.zeros(len(it))
        avail = np.ones(len(it), bool)
        for _ in range(min(n, len(it))):
            val = lam * rel - (1 - lam) * maxsim
            val[~avail] = -np.inf
            j = int(np.argmax(val))
            chosen.append(j)
            avail[j] = False
            maxsim = np.maximum(maxsim, S[j])
        rest = [j for j in range(len(it)) if avail[j]]
        return it[chosen + rest]
    return f


def m_slots(n_slots, by_col="s", positions=(3, 6, 9)):
    """reserve positions in the top-10 for the best 'find' (new franchise, outside the head)"""
    def f(c, u):
        it = c["anime_idx"].to_numpy()
        niche = (c["franchise_n_rated"].to_numpy() == 0) & ~is_head[it]
        key = c[by_col].to_numpy()
        key = -key if by_col.endswith("_rank") else key
        finds = list(it[niche][np.argsort(-key[niche], kind="stable")][:n_slots])
        base = [i for i in it if i not in set(finds)]
        out = list(base)
        for p, i in zip(sorted(positions[:n_slots]), finds, strict=False):
            out.insert(p, i)
        return np.asarray(out)
    return f


def m_rrf(weights: dict, k=20):
    """reciprocal rank fusion of the ranker with single sources' own ranks"""
    def f(c, u):
        it = c["anime_idx"].to_numpy()
        sc = 1 / (k + c["s_rank"].to_numpy())
        for col, w in weights.items():
            r = c[f"{col}_rank"].to_numpy()
            sc = sc + w / (k + np.nan_to_num(r, nan=1e6))
        return by(sc, it)
    return f


def m_calib(lam, n=20):
    """Calibrated recommendations (Steck 2018): greedy, keep the genre mix of the profile."""
    def f(c, u, prof=None):
        it = c["anime_idx"].to_numpy()[:150]
        rel = c["s"].to_numpy()[:150]
        rel = (rel - rel.min()) / (rel.max() - rel.min() + 1e-9)
        p = PROF_G[u]
        P_MASK = np.where(p > 0, p, 0)[None, :]
        chosen, acc = [], np.zeros(G.shape[1])
        avail = np.ones(len(it), bool)
        Gi = G[it] / np.maximum(G[it].sum(axis=1, keepdims=True), 1)
        for step in range(min(n, len(it))):
            q = (acc[None, :] + Gi) / (step + 1)
            q = 0.99 * q + 0.01 * p[None, :]
            q = np.where(P_MASK > 0, q, 1.0)
            kl = (P_MASK * np.log(np.where(p > 0, p, 1)[None, :] / q)).sum(axis=1)
            val = (1 - lam) * rel - lam * kl
            val[~avail] = -np.inf
            j = int(np.argmax(val))
            chosen.append(j)
            avail[j] = False
            acc += Gi[j]
        return it[chosen + [j for j in range(len(it)) if avail[j]]]
    return f


def m_chain(*fs):
    """apply methods one after another: each reorders the previous output"""
    def f(c, u):
        cur = c
        for g in fs:
            o = g(cur, u)
            rank = {int(i): r for r, i in enumerate(o)}
            cur = cur.assign(_r=cur["anime_idx"].map(rank)).sort_values("_r")
            cur = cur.assign(s=-cur["_r"].to_numpy(np.float64), s_rank=np.arange(1, len(cur) + 1))
        return cur["anime_idx"].to_numpy()
    return f


METHODS = {
    "ranker (no cap)": (m_base, None),
    "ranker": (m_base, 2),
    "release order": ("release", 2),
    "grouped order": ("grouped", 2),
    **{f"pop penalty {b}": (m_pop(b), 2) for b in (0.1, 0.25, 0.5)},
    **{f"new-franchise boost {g}": (m_newfr(g), 2) for g in (0.25, 0.5, 1.0)},
    **{f"MMR {lam}": (m_mmr(lam), 2) for lam in (0.9, 0.8, 0.7)},
    **{f"calibrated {lam}": (m_calib(lam), 2) for lam in (0.3, 0.6)},
    **{f"find slots x{n} (ranker)": (m_slots(n), 2) for n in (1, 2, 3)},
    **{f"find slots x{n} (ALS)": (m_slots(n, "als_rank"), 2) for n in (1, 2)},
    "RRF ranker+ALS 0.5": (m_rrf({"als": 0.5}), 2),
    "RRF ranker+ALS+MultiVAE 0.3": (m_rrf({"als": 0.3, "multivae": 0.3}), 2),
    "combo: MMR 0.8 + 1 ALS slot": (m_chain(m_mmr(0.8, 150), m_slots(1, "als_rank")), 2),
    "combo: boost 0.5 + MMR 0.8": (m_chain(m_newfr(0.5), m_mmr(0.8, 150)), 2),
}


def gjacc(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


PRESETS = {
    "ranker": (m_base, 2),
    "P mix pop0.1 new0.25": (m_mix(0.1, 0.25), 2),
    "P mix pop0.25 new0.5": (m_mix(0.25, 0.5), 2),
    "P mix pop0.1 new0.25 + MMR0.9": (m_chain(m_mix(0.1, 0.25), m_mmr(0.9, 150)), 2),
    "P mix pop0.1 new0.25 + 1 slot": (m_chain(m_mix(0.1, 0.25), m_slots(1)), 2),
    "P mix pop0.25 new0.5 + 1 slot": (m_chain(m_mix(0.25, 0.5), m_slots(1)), 2),
    "P mix pop0.25 new0.5 + 2 slots": (m_chain(m_mix(0.25, 0.5), m_slots(2)), 2),
    "P mix pop0.25 new0.5 + 3 slots": (m_chain(m_mix(0.25, 0.5), m_slots(3)), 2),
    "P mix pop0.5 new1.0 + 3 slots": (m_chain(m_mix(0.5, 1.0), m_slots(3)), 2),
    "P MMR 0.85": (m_mmr(0.85), 2),
    "P cap 1 per franchise": (m_base, 1),
}

if os.environ.get("PRESETS"):
    METHODS = PRESETS

for vname in variants:
    frame = pd.read_parquet(cache / f"{vname}.parquet")
    prof_items = data["profiles"][vname]
    # profile genre distribution (positives weighted by rating, as in Steck)
    PROF_G = {}
    prof_fr = {}
    for u, (idx, r) in prof_items.items():
        w = np.maximum(r - 5, 0.5)
        g = (G[idx] / np.maximum(G[idx].sum(axis=1, keepdims=True), 1) * w[:, None]).sum(axis=0)
        PROF_G[u] = g / max(g.sum(), 1e-9) if g.sum() else np.full(G.shape[1], 1 / G.shape[1])
        prof_fr[u] = set(fr[idx].tolist())
    groups = {u: c.reset_index(drop=True) for u, c in frame.groupby("user", sort=False)}
    users = [u for u in groups if holdout.get(u)]
    rows = []
    for name, (meth, cap) in METHODS.items():
        nd, hits, finds, new, niche, ild, mis, shown = [], [], [], [], [], [], [], set()
        for u in users:
            c = groups[u]
            if isinstance(meth, str):
                o = diversify(c["anime_idx"].to_numpy(), fr, K, cap)
                top = order_franchises(o, fr, year, meth)
            else:
                top = diversify(np.asarray(meth(c, u)), fr, K, cap)
            rel = holdout[u]
            nd.append(ndcg_at_k(list(top), rel, K))
            is_new = np.array([fr[i] not in prof_fr[u] for i in top])
            nic = is_new & ~is_head[top]
            hit = np.array([int(i) in rel for i in top])
            hits.append(hit.sum())
            finds.append((hit & nic).sum())
            new.append(is_new.mean())
            niche.append(nic.mean())
            ild.append(1 - np.mean([gjacc(genres[a], genres[b]) for a, b in combinations(top, 2)]))
            q = G[top] / np.maximum(G[top].sum(axis=1, keepdims=True), 1)
            q = 0.99 * q.mean(axis=0) + 0.01 * PROF_G[u]
            p = PROF_G[u]
            q = np.where(p > 0, q, 1.0)
            mis.append(float(np.sum(np.where(p > 0, p * np.log(np.where(p > 0, p, 1) / q), 0))))
            shown.update(int(i) for i in top)
        rows.append({"method": name, "ndcg@10": np.mean(nd), "hits@10": np.mean(hits),
                     "finds/100u": 100 * np.mean(finds), "new%": np.mean(new),
                     "niche%": np.mean(niche), "ild": np.mean(ild), "miscal": np.mean(mis),
                     "cov": len(shown) / n_items})
        print(f"{vname:>4} {name:<32} ndcg={np.mean(nd):.4f} finds={100*np.mean(finds):.1f}",
              flush=True)
    t = pd.DataFrame(rows).set_index("method")
    base = t.loc["ranker"]
    t["Δndcg%"] = 100 * (t["ndcg@10"] / base["ndcg@10"] - 1)
    print(f"\n######## {vname} ratings, {len(users)} fresh val users ########")
    print(t.round(4).to_string())
    t.to_csv(cache / f"result_{vname}{'_presets' if os.environ.get('PRESETS') else ''}.csv")
