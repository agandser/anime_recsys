"""Response cache in Redis.

What is cached: full responses of /recommend, /search and /similar, keyed by a hash of
the normalised request plus the model version. A new model version changes every key,
so a deploy never serves stale results and needs no explicit invalidation.

Why it pays off here: the ranker path scores the whole catalog with five models for
every request (~tens of ms on CPU), while popular entry points — the empty-profile
feed, "similar to <top title>", common search queries — repeat constantly.

Redis is optional: if it is down or not configured, the API works uncached (a cache
must never become a single point of failure).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Protocol

from loguru import logger


def request_key(namespace: str, version: str, payload: dict[str, Any]) -> str:
    body = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return f"recsys:{version}:{namespace}:{hashlib.sha1(body.encode()).hexdigest()}"


class Cache(Protocol):
    def get(self, key: str) -> dict | None: ...
    def set(self, key: str, value: dict) -> None: ...


class NullCache:
    def get(self, key: str) -> dict | None:
        return None

    def set(self, key: str, value: dict) -> None:
        return None


class RedisCache:
    def __init__(self, url: str, ttl_seconds: int = 600) -> None:
        import redis

        self.client = redis.Redis.from_url(url, socket_timeout=0.2, socket_connect_timeout=0.5)
        self.ttl = ttl_seconds
        self.client.ping()

    def get(self, key: str) -> dict | None:
        try:
            raw = self.client.get(key)
        except Exception as exc:  # noqa: BLE001 - a cache miss is better than a 500
            logger.warning(f"redis get failed: {exc}")
            return None
        return json.loads(raw) if raw else None

    def set(self, key: str, value: dict) -> None:
        try:
            self.client.setex(key, self.ttl, json.dumps(value, ensure_ascii=False, default=str))
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"redis set failed: {exc}")


def make_cache(url: str | None, ttl_seconds: int = 600) -> Cache:
    if not url:
        return NullCache()
    try:
        cache = RedisCache(url, ttl_seconds)
        logger.info(f"cache: redis at {url}, ttl={ttl_seconds}s")
        return cache
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"cache disabled, redis unavailable ({exc})")
        return NullCache()
