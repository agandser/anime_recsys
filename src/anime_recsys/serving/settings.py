"""Serving settings from environment variables (12-factor; .env is read if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from anime_recsys.llm.client import load_dotenv


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


# OpenAI-compatible endpoints a visitor may send their own key to (/agent, X-LLM-* headers).
# A fixed list: the server must not POST to an arbitrary URL a client names.
BYOK_BASE_URLS = (
    "https://api.openai.com/v1",
    "https://openrouter.ai/api/v1",
    "https://api.deepseek.com/v1",
    "https://api.groq.com/openai/v1",
    "https://api.mistral.ai/v1",
    "https://api.vsellm.ru/v1",
)


def resolve_run_dir(explicit: str | None, artifacts: Path,
                    fallback: str = "v2-baselines") -> Path:
    """RECSYS_RUN_DIR if set (pin a version), else the promoted run from the pointer the
    Airflow gate writes (artifacts/runs/production.json), else the baseline run."""
    if explicit:
        return Path(explicit)
    from anime_recsys.pipeline.gate import read_pointer

    run_id = read_pointer(artifacts) or fallback
    return artifacts / run_id


@dataclass(frozen=True)
class Settings:
    run_dir: Path
    lake: Path
    config: Path
    redis_url: str | None
    cache_ttl: int
    clickhouse_host: str | None
    clickhouse_port: int
    clickhouse_user: str
    clickhouse_password: str
    clickhouse_db: str
    cors_origins: tuple[str, ...]
    admin_token: str | None = None
    blas_threads: int = 4
    byok_base_urls: tuple[str, ...] = BYOK_BASE_URLS
    static_dir: Path | None = None   # built web UI served from the API (one-container demo)

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv()
        env = os.environ.get
        return cls(
            run_dir=resolve_run_dir(env("RECSYS_RUN_DIR"),
                                    Path(env("RECSYS_ARTIFACTS", "artifacts/runs"))),
            lake=Path(env("RECSYS_LAKE", "data/lake")),
            config=Path(env("RECSYS_CONFIG", "configs/pipeline.yaml")),
            redis_url=env("REDIS_URL") or None,
            cache_ttl=_int("CACHE_TTL_SECONDS", 600),
            clickhouse_host=env("CLICKHOUSE_HOST") or None,
            clickhouse_port=_int("CLICKHOUSE_PORT", 8123),
            clickhouse_user=env("CLICKHOUSE_USER", "recsys"),
            clickhouse_password=env("CLICKHOUSE_PASSWORD", "recsys"),
            clickhouse_db=env("CLICKHOUSE_DB", "recsys"),
            cors_origins=tuple(env("CORS_ORIGINS", "http://localhost:5173").split(",")),
            admin_token=env("ADMIN_TOKEN") or None,
            blas_threads=_int("BLAS_THREADS", 4),
            byok_base_urls=tuple(u.strip().rstrip("/") for u in
                                 env("LLM_BYOK_BASE_URLS", ",".join(BYOK_BASE_URLS)).split(",")
                                 if u.strip()),
            static_dir=Path(env("STATIC_DIR")) if env("STATIC_DIR") else None,
        )
