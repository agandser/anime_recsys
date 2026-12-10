"""Static item-side context for the ranker, aligned to the collaborative vocabulary.

Everything here is computed once per run from the catalog and train-user statistics:

* item_features   dense per-item numbers (popularity, rating stats, year, format, ...)
* studio, director, franchise   sparse item x group membership matrices
* prequel         sparse item x item matrix, prequel[i, j] = 1 if j is a prequel of i

The membership matrices let the feature builder compute "how does this user feel about
this studio / director / franchise" for every item with one sparse matmul per batch.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

FORMATS = ["TV", "TV_SHORT", "MOVIE", "OVA", "ONA", "SPECIAL", "MUSIC"]


def _membership(item_pos: pd.Series, groups: pd.Series, n_items: int) -> csr_matrix:
    """item x group binary matrix from parallel (item position, group key) columns."""
    codes, _ = pd.factorize(groups)
    m = csr_matrix(
        (np.ones(len(codes), np.float32), (item_pos.to_numpy(), codes)),
        shape=(n_items, max(int(codes.max()) + 1, 1) if len(codes) else 1),
    )
    m.data[:] = 1.0  # duplicates collapse to 1
    return m


@dataclass
class ItemContext:
    anime_ids: np.ndarray              # anime_id for each anime_idx
    item_features: pd.DataFrame        # indexed by anime_idx
    studio: csr_matrix
    director: csr_matrix
    franchise: csr_matrix
    prequel: csr_matrix

    @property
    def n_items(self) -> int:
        return len(self.anime_ids)

    @classmethod
    def build(cls, lake: str | Path) -> ItemContext:
        lake = Path(lake)
        items = pd.read_parquet(lake / "items").sort_values("anime_idx").reset_index(drop=True)
        n = len(items)
        pos = pd.Series(items["anime_idx"].to_numpy(), index=items["anime_id"].to_numpy())
        cat = pd.read_parquet(lake / "catalog" / "anime.parquet").set_index("anime_id")
        cat = cat.reindex(items["anime_id"])

        fmt = cat["format"].fillna(cat["mal_type"]).fillna("UNKNOWN").str.upper()
        franchise_size = cat.groupby("franchise_id")["franchise_id"].transform("size")
        feats = pd.DataFrame(
            {
                "item_log_n_ratings": np.log1p(items["n_ratings"].to_numpy()),
                "item_mean_rating": items["mean_rating"].to_numpy(),
                "item_std_rating": items["std_rating"].to_numpy(),
                "item_positive_share": items["positive_share"].to_numpy(),
                "item_mean_user_z": items["mean_user_z"].to_numpy(),
                "item_year": cat["year"].astype("float").to_numpy(),
                "item_episodes": cat["episodes"].astype("float").to_numpy(),
                "item_duration": cat["duration_min"].astype("float").to_numpy(),
                "item_anilist_score": cat["anilist_score"].astype("float").to_numpy(),
                "item_log_anilist_pop": np.log1p(cat["anilist_popularity"].astype("float"))
                .to_numpy(),
                "item_franchise_size": franchise_size.astype("float").to_numpy(),
                "item_is_adult": cat["is_adult"].fillna(False).astype(float).to_numpy(),
                "item_format": pd.Categorical(fmt.where(fmt.isin(FORMATS), "OTHER")).codes,
            },
            index=items["anime_idx"].to_numpy(),
        )

        def load(name: str) -> pd.DataFrame:
            df = pd.read_parquet(lake / "catalog" / f"{name}.parquet")
            return df.loc[df["anime_id"].isin(pos.index)]

        studios = load("studios")
        staff = load("staff")
        directors = staff.loc[staff["role"].str.lower().str.startswith("director")]
        rel = load("relations")
        rel = rel.loc[(rel["relation"] == "PREQUEL") & rel["related_anime_id"].isin(pos.index)]
        fr = cat["franchise_id"].fillna(-1).astype(int)

        prequel = csr_matrix(
            (np.ones(len(rel), np.float32),
             (rel["anime_id"].map(pos).to_numpy(), rel["related_anime_id"].map(pos).to_numpy())),
            shape=(n, n),
        )
        prequel.data[:] = 1.0
        feats["item_n_prequels"] = np.asarray(prequel.sum(axis=1)).ravel()

        return cls(
            anime_ids=items["anime_id"].to_numpy(),
            item_features=feats,
            studio=_membership(studios["anime_id"].map(pos), studios["studio_id"], n),
            director=_membership(directors["anime_id"].map(pos), directors["staff_id"], n),
            franchise=_membership(pd.Series(np.arange(n)), pd.Series(fr.to_numpy()), n),
            prequel=prequel,
        )
