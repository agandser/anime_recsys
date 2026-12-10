"""Build the unified item catalog: MAL metadata + AniList enrichment + clean taxonomy.

Run after `anime_recsys.data.anilist`:
    python -m anime_recsys.data.catalog

Outputs (data/lake/catalog/):
    anime.parquet      one row per title, display + metadata fields
    tags.parquet       (anime_id, tag, weight, source) clean taxonomy
    franchise.parquet  (anime_id, franchise_id) connected components of the relations graph
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from anime_recsys.config import load_config
from anime_recsys.data.anilist import mal_id_from_url
from anime_recsys.data.tags import build_taxonomy, parse_list

# Relations that mean "same story / same franchise". CHARACTER (cameo) and OTHER are
# too loose: they would glue unrelated franchises into one giant component.
FRANCHISE_RELATIONS = {
    "PREQUEL", "SEQUEL", "PARENT", "SIDE_STORY", "SPIN_OFF", "SUMMARY",
    "ALTERNATIVE", "COMPILATION", "CONTAINS",
}


def franchise_components(anime_ids: np.ndarray, relations: pd.DataFrame) -> pd.DataFrame:
    """Franchise id = connected component over franchise-type relation edges.

    Crossovers ("Lupin III vs. Detective Conan") have PARENT edges to two different
    franchises and would merge them into one component. A title with >= 2 distinct
    parents is treated as a crossover: its PARENT / SIDE_STORY links to the parents
    are dropped, its own sequel chain is kept.
    """
    pos = {int(a): i for i, a in enumerate(anime_ids)}
    rel = relations.loc[relations["relation"].isin(FRANCHISE_RELATIONS)]
    rel = rel.loc[rel["anime_id"].isin(pos) & rel["related_anime_id"].isin(pos)]

    parents = rel.loc[rel["relation"] == "PARENT"].groupby("anime_id")["related_anime_id"].nunique()
    crossovers = set(parents[parents >= 2].index)
    if crossovers:
        bridge = rel["relation"].isin({"PARENT", "SIDE_STORY", "SPIN_OFF"}) & (
            rel["anime_id"].isin(crossovers) | rel["related_anime_id"].isin(crossovers)
        )
        rel = rel.loc[~bridge]
    rows = rel["anime_id"].map(pos).to_numpy()
    cols = rel["related_anime_id"].map(pos).to_numpy()
    n = len(anime_ids)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return pd.DataFrame({"anime_id": anime_ids.astype(int), "franchise_id": labels.astype(int)})


# words that, right after a one-word base title, mark a part of the same franchise
_PART_WORDS = {
    "part", "season", "cour", "movie", "movies", "film", "special", "specials", "ova",
    "oad", "ona", "recap", "recaps", "pv", "final", "prologue", "epilogue", "picture",
    "drama", "episode", "2nd", "3rd", "4th", "5th", "ii", "iii", "iv", "2", "3", "4", "5",
}


def _norm_title(t) -> str:
    return re.sub(r"[^\w]+", " ", str(t).lower()).strip() if isinstance(t, str) else ""


def attach_orphans(catalog: pd.DataFrame, franchise: pd.DataFrame) -> pd.DataFrame:
    """Give MAL-only titles (no AniList match, hence no relations) the franchise of the
    title whose name starts theirs: "Jujutsu Kaisen Season 2 Recaps" -> Jujutsu Kaisen.

    Measured problem: ~2.5 k such titles each formed a one-title franchise, so the
    per-franchise cap, the franchise features and the disliked-franchise filter were
    blind to them ("Bastard!! ... Part 2" next to the season the user already rated).
    The base must be 2+ words, or one word followed by a part word ("Naruto Movie 3"),
    so "Monster" does not swallow "Monster Musume".
    """
    fr = franchise.set_index("anime_id")["franchise_id"].copy()
    has_al = catalog["anilist_id"].notna().to_numpy()
    anchors: dict[str, int] = {}
    for col in ("title", "title_english", "alternative_title"):
        if col not in catalog:
            continue
        for name, aid in zip(catalog.loc[has_al, col], catalog.loc[has_al, "anime_id"],
                             strict=True):
            n = _norm_title(name)
            if n and n not in anchors:
                anchors[n] = int(fr[aid])
    moved = 0
    for row in catalog.loc[~has_al].itertuples():
        best = None
        for name in (row.title, getattr(row, "alternative_title", None)):
            n = _norm_title(name)
            words = n.split()
            for cut in range(len(words) - 1, 0, -1):        # longest base first
                base, rest = " ".join(words[:cut]), words[cut]
                if base in anchors and (cut >= 2 or (len(base) >= 4 and rest in _PART_WORDS)):
                    if best is None or len(base) > len(best[0]):
                        best = (base, anchors[base])
                    break
        if best is not None:
            fr[row.anime_id] = best[1]
            moved += 1
    logger.info(f"orphan titles attached to a franchise by name: {moved:,} of "
                f"{int((~has_al).sum()):,}")
    return fr.rename("franchise_id").reset_index()


def build_catalog(mal: pd.DataFrame, anilist: pd.DataFrame) -> pd.DataFrame:
    mal = mal.copy()
    mal["mal_id"] = mal["mal_url"].map(mal_id_from_url)
    mal["mal_score"] = pd.to_numeric(mal["score"], errors="coerce")
    mal["mal_year"] = pd.to_numeric(mal["year"], errors="coerce")
    base = mal.rename(columns={"animeID": "anime_id", "type": "mal_type"})[
        ["anime_id", "mal_id", "title", "alternative_title", "mal_type", "mal_year", "mal_score",
         "episodes", "sequel", "image_url", "genres"]
    ]
    base["genres"] = base["genres"].map(parse_list)
    al = anilist.drop(columns=["mal_id", "genres"], errors="ignore")
    cat = base.merge(al, on="anime_id", how="left")
    cat["year"] = cat["year"].fillna(cat["mal_year"]).astype("Int64")
    cat["episodes"] = cat["episodes_y"].fillna(cat["episodes_x"]).astype("Int64")
    cat["cover_url"] = cat["cover_url"].fillna(cat["image_url"])
    cat["synopsis"] = cat["synopsis"].fillna("")
    cat["is_adult"] = cat["is_adult"].astype("boolean").fillna(False).astype(bool)
    return cat.drop(columns=["episodes_x", "episodes_y", "mal_year", "image_url"])


def main() -> None:
    cfg = load_config()
    out = Path(cfg.paths.lake) / "catalog"
    mal = pd.read_csv(cfg.paths.raw_anime)
    anilist = pd.read_parquet(out / "anilist.parquet")
    anilist_tags = pd.read_parquet(out / "tags_anilist.parquet")
    relations = pd.read_parquet(out / "relations.parquet")

    catalog = build_catalog(mal, anilist)
    franchise = franchise_components(catalog["anime_id"].to_numpy(), relations)
    franchise = attach_orphans(catalog, franchise)
    catalog = catalog.merge(franchise, on="anime_id", how="left")
    tags = build_taxonomy(mal, anilist_tags)

    catalog.to_parquet(out / "anime.parquet", index=False)
    tags.to_parquet(out / "tags.parquet", index=False)
    franchise.to_parquet(out / "franchise.parquet", index=False)

    sizes = franchise.groupby("franchise_id").size()
    logger.info(
        f"catalog={len(catalog):,} titles, with synopsis={(catalog.synopsis != '').sum():,}, "
        f"tags={tags.tag.nunique():,} ({len(tags):,} rows), "
        f"franchises={len(sizes):,} (multi-title={int((sizes > 1).sum()):,}, "
        f"largest={int(sizes.max())})"
    )


if __name__ == "__main__":
    main()
