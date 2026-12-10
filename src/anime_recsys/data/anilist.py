"""Catalog enrichment from the public AniList GraphQL API.

The MAL dump only has title, type, year, score and a noisy free-form tag list.
AniList adds what a recommender can actually use:

* synopsis                -> text embeddings / plot search
* curated tags with rank  -> how central a tag is to the title (rank 0..100)
* studios and key staff   -> "I like everything by this director / studio"
* relations graph         -> franchise grouping, "user has seen the prequel" feature
* source, season, format  -> metadata features

Run (host Python is fine, no Spark needed):
    python -m anime_recsys.data.anilist

Raw responses are cached per batch, so the job is resumable and the parquet
build is reproducible offline.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from loguru import logger

from anime_recsys.config import load_config

API_URL = "https://graphql.anilist.co"
KEY_STAFF_ROLES = ("director", "original creator", "series composition", "music",
                   "character design")

QUERY = """
query ($ids: [Int], $perPage: Int) {
  Page(perPage: $perPage) {
    media(idMal_in: $ids, type: ANIME) {
      id
      idMal
      title { romaji english native }
      synonyms
      description(asHtml: false)
      format
      episodes
      duration
      source
      season
      seasonYear
      startDate { year }
      genres
      isAdult
      averageScore
      popularity
      favourites
      coverImage { large }
      tags { name rank category isMediaSpoiler }
      studios(isMain: true) { nodes { id name } }
      staff(perPage: 12, sort: RELEVANCE) { edges { role node { id name { full } } } }
      relations { edges { relationType node { id idMal type } } }
    }
  }
}
"""


def mal_id_from_url(url: str) -> int | None:
    m = re.search(r"/anime/(\d+)", str(url))
    return int(m.group(1)) if m else None


class AniListClient:
    """Rate-limit aware client: obeys X-RateLimit-Remaining and 429 Retry-After."""

    def __init__(self, session: requests.Session | None = None, min_interval: float = 2.1) -> None:
        self.session = session or requests.Session()
        self.session.headers.update({"Content-Type": "application/json",
                                     "Accept": "application/json"})
        self.min_interval = min_interval
        self._last = 0.0

    def fetch(self, mal_ids: list[int], max_retries: int = 6) -> list[dict[str, Any]]:
        ids = [int(i) for i in mal_ids]
        payload = {"query": QUERY, "variables": {"ids": ids, "perPage": len(ids)}}
        for attempt in range(max_retries):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                resp = self.session.post(API_URL, json=payload, timeout=60)
            except requests.RequestException as exc:
                logger.warning(f"network error ({exc}); retry {attempt + 1}")
                time.sleep(5 * (attempt + 1))
                continue
            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", "60"))
                logger.warning(f"rate limited, sleeping {retry_after}s")
                time.sleep(retry_after + 1)
                continue
            if resp.status_code >= 500:
                time.sleep(5 * (attempt + 1))
                continue
            resp.raise_for_status()
            body = resp.json()
            if body.get("errors"):
                raise RuntimeError(f"AniList error: {body['errors']}")
            return body["data"]["Page"]["media"]
        raise RuntimeError(f"AniList request failed after {max_retries} retries")


def download(mal_ids: list[int], cache_dir: Path, batch_size: int = 50) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted({int(i) for i in mal_ids})
    batches = [ids[i : i + batch_size] for i in range(0, len(ids), batch_size)]
    client = AniListClient()
    for n, batch in enumerate(batches):
        path = cache_dir / f"batch_{batch[0]:06d}_{batch[-1]:06d}.json"
        if path.exists():
            continue
        media = client.fetch(batch)
        path.write_text(json.dumps(media, ensure_ascii=False), encoding="utf-8")
        if n % 20 == 0:
            logger.info(f"batch {n + 1}/{len(batches)}: {len(media)}/{len(batch)} titles found")


def _clean_description(text: str | None) -> str:
    if not text:
        return ""
    text = re.sub(r"<br\s*/?>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\(Source:[^)]*\)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def build_tables(cache_dir: Path, mal_to_anime: dict[int, int]) -> dict[str, pd.DataFrame]:
    """Flatten cached responses into relational tables keyed by our anime_id."""
    media: dict[int, dict] = {}
    for path in sorted(cache_dir.glob("batch_*.json")):
        for m in json.loads(path.read_text(encoding="utf-8")):
            if m.get("idMal") in mal_to_anime:
                media[m["idMal"]] = m

    rows, tags, staff, studios, relations = [], [], [], [], []
    for mal_id, m in media.items():
        aid = mal_to_anime[mal_id]
        rows.append(
            {
                "anime_id": aid,
                "mal_id": mal_id,
                "anilist_id": m["id"],
                "title_romaji": m["title"].get("romaji"),
                "title_english": m["title"].get("english"),
                "title_native": m["title"].get("native"),
                "synonyms": m.get("synonyms") or [],
                "synopsis": _clean_description(m.get("description")),
                "format": m.get("format"),
                "episodes": m.get("episodes"),
                "duration_min": m.get("duration"),
                "source": m.get("source"),
                "season": m.get("season"),
                "year": m.get("seasonYear") or (m.get("startDate") or {}).get("year"),
                "genres": m.get("genres") or [],
                "is_adult": bool(m.get("isAdult")),
                "anilist_score": m.get("averageScore"),
                "anilist_popularity": m.get("popularity"),
                "anilist_favourites": m.get("favourites"),
                "cover_url": (m.get("coverImage") or {}).get("large"),
            }
        )
        for t in m.get("tags") or []:
            tags.append(
                {
                    "anime_id": aid,
                    "tag": t["name"],
                    "rank": t.get("rank") or 0,
                    "category": t.get("category"),
                    "is_spoiler": bool(t.get("isMediaSpoiler")),
                }
            )
        for s in (m.get("studios") or {}).get("nodes") or []:
            studios.append({"anime_id": aid, "studio_id": s["id"], "studio": s["name"]})
        for e in (m.get("staff") or {}).get("edges") or []:
            role = (e.get("role") or "").lower()
            if any(role.startswith(r) for r in KEY_STAFF_ROLES):
                staff.append(
                    {
                        "anime_id": aid,
                        "staff_id": e["node"]["id"],
                        "name": e["node"]["name"]["full"],
                        "role": e["role"],
                    }
                )
        for e in (m.get("relations") or {}).get("edges") or []:
            node = e.get("node") or {}
            if node.get("type") != "ANIME" or node.get("idMal") not in mal_to_anime:
                continue
            relations.append(
                {
                    "anime_id": aid,
                    "related_anime_id": mal_to_anime[node["idMal"]],
                    "relation": e["relationType"],
                }
            )

    return {
        "anilist": pd.DataFrame(rows),
        "tags_anilist": pd.DataFrame(tags),
        "studios": pd.DataFrame(studios),
        "staff": pd.DataFrame(staff),
        "relations": pd.DataFrame(relations),
    }


def main() -> None:
    cfg = load_config()
    anime = pd.read_csv(cfg.paths.raw_anime)
    anime["mal_id"] = anime["mal_url"].map(mal_id_from_url)
    anime = anime.dropna(subset=["mal_id"])
    mal_to_anime = dict(zip(anime["mal_id"].astype(int), anime["animeID"].astype(int), strict=True))

    cache = Path(cfg.paths.anilist_cache)
    download(list(mal_to_anime), cache)

    out = Path(cfg.paths.lake) / "catalog"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in build_tables(cache, mal_to_anime).items():
        df.to_parquet(out / f"{name}.parquet", index=False)
        logger.info(f"{name}: {len(df):,} rows")


if __name__ == "__main__":
    main()
