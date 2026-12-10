"""One-off: does a low rating push the same franchise down? Counterfactual on one profile."""
import numpy as np

from anime_recsys.ranking.features import build_frame
from anime_recsys.serving.profile import profile_split
from anime_recsys.serving.recommender import Recommender
from anime_recsys.serving.settings import Settings

rec = Recommender.load(Settings.from_env())
bastard = rec.lookup("BASTARD!! -Heavy Metal", limit=1)[0]["anime_id"]
base = {225: 10, 1106: 10, 1125: 10, 3061: 10, bastard: 10, 2376: 5}
HELLSING, ULT = 213, 102
COLS = ["franchise_mean_z", "franchise_n_rated", "ease_rank", "multivae_rank", "bert_rank",
        "bert_score", "multivae_score"]


def probe(ratings, label):
    data = profile_split(ratings, rec.vocab_pos, rec.n_items, rec.cfg.labels)
    allowed = rec._allowed(__import__("anime_recsys.retrieval.filters", fromlist=["x"])
                           .RequestFilters(), set(ratings))
    frame = build_frame(data, rec.sources, rec.ctx, with_labels=False, batch_size=1,
                        allowed=allowed)
    s = rec.ranker["model"].predict(frame[rec.ranker["features"]].astype(np.float32))
    frame["score"] = s
    frame["rank"] = (-s).argsort().argsort() + 1
    row = frame.loc[frame["anime_idx"] == rec.vocab_pos[HELLSING]]
    if row.empty:
        print(f"{label:28s} Hellsing not in candidate pool")
        return
    r = row.iloc[0]
    print(f"{label:28s} rank={int(r['rank']):3d}/{len(frame)} score={r['score']:.3f} " +
          " ".join(f"{c}={r[c]:.3g}" for c in COLS))


probe(dict(base), "no Hellsing Ultimate")
for rating in (10, 7, 4, 1):
    probe({**base, ULT: rating}, f"Hellsing Ultimate = {rating}")
