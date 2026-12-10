"""One-off: who should pick the titles for the "find" slots, to land the most gems?

Same setup as "surprise": discovery mix (pop 0.25, franchise 0.5), then n slots at fixed
positions, then at most 2 per franchise, top-10. Only the slot SELECTOR changes.
Candidates for a slot: new franchise (not rated) and outside the popularity head.
Measured on 5 k fresh val users (artifacts/experiments/rerank cache).

  finds/100u   gems that landed in the top-10 (hidden positive, new franchise, non-head)
  slot prec    share of slot titles that are hidden positives
  slot mid%    share of slot titles from the mid band (vs. the long tail)
"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from anime_recsys.config import load_config
from anime_recsys.evaluation.metrics import ndcg_at_k
from anime_recsys.serving.recommender import discovery_scores, diversify, head_mask

pd.set_option("display.width", 250)
K = 10
SRC = ["ease", "multivae", "bert", "als", "tags"]
cfg = load_config()
lake = Path(cfg.paths.lake)
cache = Path("artifacts/experiments/rerank")
vname = sys.argv[1] if len(sys.argv) > 1 else "full"

items = pd.read_parquet(lake / "items").sort_values("anime_idx").reset_index(drop=True)
cat = pd.read_parquet(lake / "catalog" / "anime.parquet").set_index("anime_id").reindex(
    items["anime_id"])
nr = items["n_ratings"].to_numpy(np.float64)
log_pop = np.log1p(nr)
head = head_mask(nr)
mid = head_mask(nr, 2 / 3) & ~head
fr = cat["franchise_id"].to_numpy(np.int64)
data = pickle.loads((cache / "holdout.pkl").read_bytes())
holdout = data["holdout"]
frame = pd.read_parquet(cache / f"{vname}.parquet")
prof_fr = {u: set(fr[idx].tolist()) for u, (idx, _) in data["profiles"][vname].items()}


# selectors: (candidate DataFrame of niche titles, mixed scores) -> ordering key (higher first)
def sel_mixed(c, mixed):
    return mixed


def sel_raw(c, mixed):
    return c["s"].to_numpy()


def best_rank(c):
    return c[[f"{s}_rank" for s in SRC]].min(axis=1).to_numpy()


def sel_best_source(c, mixed):
    return -best_rank(c) + 1e-6 * mixed


def sel_minority(c, mixed):
    """a gem one model puts in its top-10 while the ranker keeps it below its top-30"""
    br = best_rank(c)
    minority = (br <= 10) & (c["s_rank"].to_numpy() > 30)
    return np.where(minority, 1e3 - br, mixed - 1e3)


def sel_consensus(c, mixed):
    r = sum(1 / (10 + c[f"{s}_rank"].to_numpy()) for s in SRC)
    return r + 1 / (10 + c["s_rank"].to_numpy())


def sel_votes(c, mixed):
    votes = sum((c[f"{s}_rank"].to_numpy() <= 50).astype(float) for s in SRC)
    return votes + 1e-3 * (mixed - mixed.min()) / (np.ptp(mixed) + 1e-9)


def sel_mixed_votes(c, mixed):
    """ranker's mixed score + a bonus per personal model that has it in its top-50"""
    z = (mixed - mixed.mean()) / (mixed.std() + 1e-9)
    votes = sum((c[f"{s}_rank"].to_numpy() <= 50).astype(float) for s in SRC)
    return z + 0.5 * votes


def sel_raw_mid(c, mixed):
    """ranker raw score, mid band first (closer to the head, likelier hits)"""
    return c["s"].to_numpy() + 1e3 * mid[c["anime_idx"].to_numpy()]


SELECTORS = {"ranker mixed (current)": sel_mixed, "ranker raw": sel_raw,
             "best single-model rank": sel_best_source, "minority vote": sel_minority,
             "consensus RRF": sel_consensus, "votes in top-50": sel_votes,
             "mixed + 0.5/vote": sel_mixed_votes, "raw, mid band first": sel_raw_mid}
POS = (3, 6, 9, 1, 8)

groups = {u: c.reset_index(drop=True) for u, c in frame.groupby("user", sort=False)}
users = [u for u in groups if holdout.get(u)]
pre = {}
for u in users:
    c = groups[u]
    idx = c["anime_idx"].to_numpy()
    cont = c["franchise_n_rated"].to_numpy() > 0
    mixed = discovery_scores(c["s"].to_numpy(), log_pop[idx], cont, 0.25, 0.5)
    niche = ~cont & ~head[idx]
    pre[u] = (idx, mixed, niche)

rows = []

EXTRA = bool(os.environ.get("GEMS_EXTRA"))
if EXTRA:
    SELECTORS = {"ranker mixed (current)": sel_mixed,
                 "tail only (deep gems)": lambda c, m: np.where(
                     mid[c["anime_idx"].to_numpy()], -1e3, 0) + m}
for n_slots in ((2, 4, 5, 10) if EXTRA else (0, 2, 3)):
    for name, sel in SELECTORS.items():
        if n_slots == 0 and name != "ranker mixed (current)":
            continue
        nd, finds, sp, smid, nslot = [], [], [], [], 0
        for u in users:
            idx, mixed, niche = pre[u]
            order = idx[np.argsort(-mixed, kind="stable")]
            slot_items = []
            if n_slots:
                c = groups[u].loc[niche]
                key = sel(c, mixed[niche])
                slot_items = list(c["anime_idx"].to_numpy()[np.argsort(-key, kind="stable")][
                    :n_slots if n_slots < 10 else 40])
            rest = [int(i) for i in order if int(i) not in set(slot_items)]
            if n_slots >= 10:      # a whole shelf of finds: every place is a niche title
                rest = [int(i) for i in slot_items]
            for p, i in zip(sorted(POS[:n_slots]), slot_items if n_slots < 10 else [], strict=False):
                rest.insert(p, int(i))
            top = diversify(np.asarray(rest), fr, K, 2)
            rel = holdout[u]
            nd.append(ndcg_at_k(list(top), rel, K))
            finds.append(sum(1 for i in top if int(i) in rel and fr[i] not in prof_fr[u]
                             and not head[i]))
            for i in slot_items:
                if i in set(top.tolist()):
                    nslot += 1
                    sp.append(int(i) in rel)
                    smid.append(mid[i])
        rows.append({"slots": n_slots, "selector": name, "ndcg@10": np.mean(nd),
                     "finds/100u": 100 * np.mean(finds),
                     "slot prec": np.mean(sp) if sp else np.nan,
                     "slot mid%": np.mean(smid) if smid else np.nan})
        print(f"{vname} {n_slots} {name:<26} ndcg={np.mean(nd):.4f} finds={100*np.mean(finds):.1f}",
              flush=True)
t = pd.DataFrame(rows).set_index(["slots", "selector"])
print(f"\n######## {'EXTRA ' if EXTRA else ''}{vname} ratings, {len(users)} fresh val users ########")
print(t.round(4).to_string())
