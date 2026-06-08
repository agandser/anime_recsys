"""Fetch anime descriptions from AniList by MAL anime_id and cache them locally."""

from __future__ import annotations

import argparse
import html
import time
from pathlib import Path

import pandas as pd
import requests

ANILIST_URL = "https://graphql.anilist.co"
QUERY = """
query ($ids: [Int], $page: Int, $perPage: Int) {
  Page(page: $page, perPage: $perPage) {
    media(idMal_in: $ids, type: ANIME) {
      id
      idMal
      title {
        romaji
        english
        native
      }
      description(asHtml: false)
      genres
      tags {
        name
        rank
      }
    }
  }
}
"""


def clean_text(value: str | None) -> str:
    if not value:
        return ""
    value = html.unescape(value)
    return value.replace("<br>", " ").replace("<br />", " ").replace("\n", " ").strip()


def fetch_batch(ids: list[int], timeout: int = 30, max_retries: int = 5) -> list[dict]:
    payload = None
    for attempt in range(max_retries):
        try:
            response = requests.post(
                ANILIST_URL,
                json={"query": QUERY, "variables": {"ids": ids, "page": 1, "perPage": len(ids)}},
                timeout=timeout,
            )
            if response.status_code == 429:
                retry_after = float(response.headers.get("Retry-After", "60"))
                print(f"rate limited; sleeping {retry_after:.0f}s")
                time.sleep(retry_after)
                continue
            response.raise_for_status()
            payload = response.json()
            break
        except requests.RequestException as exc:
            if attempt == max_retries - 1:
                raise
            sleep_s = min(60.0, 2.0 ** attempt)
            print(f"request failed ({exc}); retrying in {sleep_s:.0f}s")
            time.sleep(sleep_s)

    if payload is None:
        raise RuntimeError("AniList returned no payload")
    if "errors" in payload:
        raise RuntimeError(payload["errors"])

    rows = []
    for media in payload["data"]["Page"]["media"]:
        title = media.get("title") or {}
        tags = media.get("tags") or []
        rows.append(
            {
                "anime_id": int(media["idMal"]),
                "mal_anime_id": int(media["idMal"]),
                "anilist_id": int(media["id"]),
                "anilist_title_romaji": title.get("romaji"),
                "anilist_title_english": title.get("english"),
                "anilist_title_native": title.get("native"),
                "synopsis": clean_text(media.get("description")),
                "anilist_genres": ", ".join(media.get("genres") or []),
                "anilist_tags": ", ".join(
                    tag["name"] for tag in tags if int(tag.get("rank") or 0) >= 50
                ),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--anime-meta", default="data/processed/anime_meta.parquet")
    parser.add_argument("--output", default="data/enriched/anime_descriptions.parquet")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    anime_meta = pd.read_parquet(args.anime_meta)
    id_col = "mal_anime_id" if "mal_anime_id" in anime_meta.columns else "anime_id"
    id_map = (
        anime_meta[["anime_id", id_col]]
        .dropna()
        .astype({"anime_id": int, id_col: int})
        .drop_duplicates(id_col)
        .set_index(id_col)["anime_id"]
        .to_dict()
    )
    ids = sorted(id_map)
    if args.limit:
        ids = ids[: args.limit]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    existing = pd.DataFrame()
    if output.exists():
        existing = pd.read_parquet(output)
        if id_col == "mal_anime_id" and "mal_anime_id" not in existing.columns:
            print("existing cache has no mal_anime_id; ignoring old-description cache")
            existing = pd.DataFrame()
        done_col = "mal_anime_id" if "mal_anime_id" in existing.columns else "anime_id"
        done = (
            set(existing[done_col].dropna().astype(int))
            if done_col in existing.columns
            else set()
        )
        ids = [anime_id for anime_id in ids if anime_id not in done]
        print(f"resume: {len(done)} cached, {len(ids)} remaining")

    rows = []
    for start in range(0, len(ids), args.batch_size):
        batch = ids[start : start + args.batch_size]
        if not batch:
            continue
        fetched = fetch_batch(batch)
        for row in fetched:
            row["mal_anime_id"] = int(row["mal_anime_id"])
            row["anime_id"] = int(id_map.get(row["mal_anime_id"], row["mal_anime_id"]))
        rows.extend(fetched)
        merged = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
        merged.drop_duplicates("anime_id").to_parquet(output, index=False)
        print(f"fetched {min(start + len(batch), len(ids))}/{len(ids)}")
        time.sleep(args.sleep)

    if rows:
        result = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    else:
        result = existing
    result = result.drop_duplicates("anime_id")
    result.to_parquet(output, index=False)
    print(f"saved {len(result)} descriptions to {output}")


if __name__ == "__main__":
    main()
