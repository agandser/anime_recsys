"""Load the parquet lake and catalog tables into ClickHouse.

Run:
    docker compose run --rm etl python -m anime_recsys.data.clickhouse_load

Ratings are streamed file by file (≈150M rows never sit in RAM at once).
Each table is truncated and reloaded, so the job is idempotent.
"""

from __future__ import annotations

import os
from pathlib import Path

import clickhouse_connect
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from anime_recsys.config import load_config

SCHEMA_SQL = Path(__file__).with_name("clickhouse_schema.sql")


def client():
    return clickhouse_connect.get_client(
        host=os.environ.get("CLICKHOUSE_HOST", "localhost"),
        port=int(os.environ.get("CLICKHOUSE_PORT", "8123")),
        username=os.environ.get("CLICKHOUSE_USER", "recsys"),
        password=os.environ.get("CLICKHOUSE_PASSWORD", "recsys"),
        database="recsys",
    )


def apply_schema(ch) -> None:
    statements = [s.strip() for s in SCHEMA_SQL.read_text(encoding="utf-8").split(";")]
    for stmt in statements:
        body = "\n".join(line for line in stmt.splitlines() if not line.strip().startswith("--"))
        if body.strip():
            ch.command(body)


def load_ratings(ch, lake: Path) -> int:
    ch.command("TRUNCATE TABLE IF EXISTS recsys.ratings")
    total = 0
    for split_dir in sorted((lake / "interactions").glob("split=*")):
        split = split_dir.name.split("=", 1)[1]
        for file in sorted(split_dir.glob("*.parquet")):
            table = pq.read_table(file)
            table = table.append_column("split", pa.array([split] * table.num_rows, pa.string()))
            ch.insert_arrow("ratings", table)
            total += table.num_rows
        logger.info(f"ratings split={split}: {total:,} rows loaded so far")
    return total


def load_parquet(ch, table: str, path: Path) -> int:
    if not path.exists():
        logger.warning(f"skip {table}: {path} not found")
        return 0
    ch.command(f"TRUNCATE TABLE IF EXISTS recsys.{table}")
    data = pq.read_table(path)
    ch.insert_arrow(table, data)
    return data.num_rows


def main() -> None:
    cfg = load_config()
    lake = Path(cfg.paths.lake)
    ch = client()
    apply_schema(ch)

    n = load_ratings(ch, lake)
    logger.info(f"ratings: {n:,}")
    for table, path in {
        "items": lake / "items",
        "anime_tags": lake / "catalog" / "tags.parquet",
        "anime_relations": lake / "catalog" / "relations.parquet",
        "anime_staff": lake / "catalog" / "staff.parquet",
        "anime_studios": lake / "catalog" / "studios.parquet",
    }.items():
        logger.info(f"{table}: {load_parquet(ch, table, path):,}")

    check = ch.query(
        "SELECT split, uniqExact(user_idx) AS users, count() AS ratings, avg(label) AS pos "
        "FROM recsys.ratings GROUP BY split ORDER BY split"
    ).result_rows
    for row in check:
        logger.info(f"check {row}")


if __name__ == "__main__":
    main()
