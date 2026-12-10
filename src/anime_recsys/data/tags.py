"""One clean tag taxonomy from two noisy sources.

Sources:
* MAL `genres`            ~20 broad genres, reliable, weight 1.0
* MAL `genres_detailed`   ~3k free-form tags with duplicates ("sci-fi", "sci fi",
                          "science fiction", "science-fiction"), no relevance score
* AniList `tags`          ~400 curated tags with rank 0..100 (how central the tag is)

Output: one row per (anime_id, tag) with a weight in [0, 1] that downstream code
uses for content embeddings, user-tag affinity features and query filters.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable

import pandas as pd

# Hand-checked merges for the frequent duplicates that string normalisation alone misses.
SYNONYMS = {
    "sci fi": "science fiction",
    "scifi": "science fiction",
    "speculative fiction": "science fiction",
    "slice of life anime": "slice of life",
    "shonen": "shounen",
    "shoujo ai": "girls love",
    "yuri": "girls love",
    "shounen ai": "boys love",
    "yaoi": "boys love",
    "school life": "school",
    "magical girl": "mahou shoujo",
    "super power": "super powers",
    "superpower": "super powers",
    "martial art": "martial arts",
    "based on a manga": "source manga",
    "manga": "source manga",
    "based on a light novel": "source light novel",
    "light novel": "source light novel",
    "cg anime": "cgi",
    "cg animation": "cgi",
    "full cgi": "cgi",
    "demon": "demons",
    "robot": "robots",
    "anthropomorphic": "anthropomorphism",
    "predominantly female cast": "primarily female cast",
    "shorts": "short episodes",
    "chinese animation": "chinese production",
}

# Parent nodes of the AniDB-style hierarchy behind `genres_detailed`
# (place > earth > asia > japan, time > present). They mark *that* a branch
# exists, not what the title is about.
STRUCTURAL_NODES = {
    "place", "earth", "asia", "japan", "time", "present", "past", "future", "new",
    "tropes", "ending", "sequel", "storytelling", "stereotypes", "novel", "original work",
}

MAL_DETAILED_WEIGHT = 0.5
MAL_GENRE_WEIGHT = 1.0


def canonical(tag: str) -> str:
    """Lowercase, unify separators, apply synonym map."""
    key = tag.lower().replace("&", " and ")
    key = re.sub(r"[^a-z0-9]+", " ", key).strip()
    key = re.sub(r"\s+", " ", key)
    return SYNONYMS.get(key, key)


def parse_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return [v.strip() for v in value.split(",") if v.strip()]
    return [str(v) for v in parsed] if isinstance(parsed, (list, tuple)) else []


def _explode(anime_ids: Iterable[int], lists: Iterable[object], weight: float, source: str):
    for aid, raw in zip(anime_ids, lists, strict=True):
        for tag in parse_list(raw):
            key = canonical(tag)
            if key and key not in STRUCTURAL_NODES:
                yield {"anime_id": int(aid), "tag": key, "weight": weight, "source": source}


def build_taxonomy(
    mal_anime: pd.DataFrame,
    anilist_tags: pd.DataFrame | None = None,
    min_titles: int = 10,
    max_title_share: float = 0.4,
) -> pd.DataFrame:
    """Merge sources, keep the strongest weight per (anime, tag), prune by document frequency.

    * tags on fewer than `min_titles` titles are noise for a 20k catalog
    * tags on more than `max_title_share` of titles carry no information
      ("japanese production" is on 55% of MAL titles)
    """
    rows = list(_explode(mal_anime["animeID"], mal_anime["genres"], MAL_GENRE_WEIGHT, "mal_genre"))
    rows += _explode(
        mal_anime["animeID"], mal_anime["genres_detailed"], MAL_DETAILED_WEIGHT, "mal_detailed"
    )
    tags = pd.DataFrame(rows, columns=["anime_id", "tag", "weight", "source"])

    if anilist_tags is not None and len(anilist_tags):
        al = anilist_tags.loc[~anilist_tags["is_spoiler"]].copy()
        al["tag"] = al["tag"].map(canonical)
        al["weight"] = al["rank"].clip(0, 100) / 100.0
        al["source"] = "anilist"
        tags = pd.concat([tags, al[["anime_id", "tag", "weight", "source"]]], ignore_index=True)

    tags = (
        tags.sort_values("weight", ascending=False)
        .drop_duplicates(["anime_id", "tag"])
        .reset_index(drop=True)
    )
    n_titles = mal_anime["animeID"].nunique()
    df_count = tags.groupby("tag")["anime_id"].transform("nunique")
    keep = (df_count >= min_titles) & (df_count <= max_title_share * n_titles)
    return tags.loc[keep].sort_values(["anime_id", "weight"], ascending=[True, False]).reset_index(
        drop=True
    )
