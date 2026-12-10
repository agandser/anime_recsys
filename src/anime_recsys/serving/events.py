"""Online event log in ClickHouse (table recsys.events).

Every served list is logged as impressions (anime_id, position, score, mode, model
version); the frontend reports clicks and ratings. That is the raw material for CTR by
position / mode / model version and for the next training set — the dataset this
project lacks (no timestamps, no exposure) would accumulate here in a real product.

Writes are batched in a background thread: the request path only appends to a queue.
ClickHouse is optional, like Redis: without it events are dropped with a log line.
"""

from __future__ import annotations

import json
import queue
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from loguru import logger

COLUMNS = ["ts", "request_id", "session_id", "event", "anime_id", "position", "score",
           "mode", "model_version", "payload"]


def event_row(event: str, mode: str, model_version: str, request_id: str,
              session_id: str | None = None, anime_id: int | None = None,
              position: int | None = None, score: float | None = None,
              payload: dict[str, Any] | None = None) -> list:
    return [datetime.now(timezone.utc), uuid.UUID(request_id), session_id or "", event,
            anime_id, position, None if score is None else float(score), mode, model_version,
            json.dumps(payload or {}, ensure_ascii=False, default=str)]


def events_ddl() -> str:
    """The `events` CREATE TABLE statement from the single schema file."""
    sql = (Path(__file__).parents[1] / "data" / "clickhouse_schema.sql").read_text(encoding="utf-8")
    for stmt in sql.split(";"):
        if "CREATE TABLE IF NOT EXISTS recsys.events" in stmt:
            body = stmt[stmt.index("CREATE TABLE"):]
            return body.replace("recsys.events", "events")
    raise RuntimeError("events table not found in clickhouse_schema.sql")


class EventLogger(Protocol):
    def log(self, rows: list[list]) -> None: ...
    def close(self) -> None: ...


class NullEventLogger:
    def __init__(self) -> None:
        self.rows: list[list] = []      # kept for tests / debugging, bounded

    def log(self, rows: list[list]) -> None:
        self.rows = (self.rows + rows)[-10_000:]

    def close(self) -> None:
        return None


class ClickHouseEventLogger:
    def __init__(self, host: str, port: int, user: str, password: str, database: str,
                 flush_every: float = 2.0, max_batch: int = 2000) -> None:
        import clickhouse_connect

        self.client = clickhouse_connect.get_client(host=host, port=port, username=user,
                                                    password=password, database=database)
        self.table = "events"
        self.client.command(events_ddl())          # idempotent: API works on a fresh volume
        self.queue: queue.Queue[list] = queue.Queue(maxsize=100_000)
        self.flush_every = flush_every
        self.max_batch = max_batch
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="events-writer", daemon=True)
        self._thread.start()

    def log(self, rows: list[list]) -> None:
        for row in rows:
            try:
                self.queue.put_nowait(row)
            except queue.Full:
                logger.warning("event queue full, dropping events")
                return

    def _drain(self) -> list[list]:
        batch: list[list] = []
        while len(batch) < self.max_batch:
            try:
                batch.append(self.queue.get_nowait())
            except queue.Empty:
                break
        return batch

    def _flush(self) -> None:
        batch = self._drain()
        if not batch:
            return
        try:
            self.client.insert(self.table, batch, column_names=COLUMNS)
        except Exception as exc:  # noqa: BLE001 - logging must never break serving
            logger.warning(f"clickhouse insert of {len(batch)} events failed: {exc}")

    def _run(self) -> None:
        while not self._stop.wait(self.flush_every):
            self._flush()
        self._flush()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


def make_event_logger(host: str | None, port: int, user: str, password: str,
                      database: str) -> EventLogger:
    if not host:
        return NullEventLogger()
    try:
        ev = ClickHouseEventLogger(host, port, user, password, database)
        logger.info(f"events: clickhouse at {host}:{port}/{database}")
        return ev
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"event logging disabled, clickhouse unavailable ({exc})")
        return NullEventLogger()
