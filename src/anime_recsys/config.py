"""Typed access to configs/pipeline.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_CONFIG = Path("configs/pipeline.yaml")


class Paths(BaseModel):
    raw_ratings: Path
    raw_anime: Path
    anilist_cache: Path
    lake: Path
    artifacts: Path


class EtlConfig(BaseModel):
    min_ratings_per_user: int = 10
    min_ratings_per_item: int = 20
    max_kcore_iterations: int = 5
    split_fractions: dict[str, float] = Field(
        default_factory=lambda: {"train": 0.8, "val": 0.1, "test": 0.1}
    )
    holdout_fraction: float = 0.2
    min_holdout_positives: int = 1

    @model_validator(mode="after")
    def _check_split(self) -> EtlConfig:
        if set(self.split_fractions) != {"train", "val", "test"}:
            raise ValueError("split_fractions must define exactly train/val/test")
        if abs(sum(self.split_fractions.values()) - 1.0) > 1e-6:
            raise ValueError("split_fractions must sum to 1")
        if not 0.0 < self.holdout_fraction < 1.0:
            raise ValueError("holdout_fraction must be in (0, 1)")
        return self


class LabelConfig(BaseModel):
    positive_threshold: int = 7
    grade_z_cutoffs: list[float] = Field(default_factory=lambda: [0.0, 1.0])


class EvalConfig(BaseModel):
    max_users: int | None = 20000
    ks: list[int] = Field(default_factory=lambda: [10, 20, 100])
    short_profiles: list[int] = Field(default_factory=lambda: [5, 20])


class SourceConfig(BaseModel):
    input: str = "graded"
    top_n: int = 50


class RankerConfig(BaseModel):
    sources: dict[str, SourceConfig] = Field(default_factory=dict)
    train_users: int = 40000
    early_stop_share: float = 0.1
    profile_mix: dict[str, float] = Field(default_factory=lambda: {"full": 1.0})
    catboost: dict[str, Any] = Field(default_factory=dict)
    ablation_iterations: int = 600


class GateConfig(BaseModel):
    """Quality gate a retrained run must pass before it replaces production."""

    metric: str = "ndcg@10"
    variants: list[str] = Field(default_factory=lambda: ["test", "test_short5", "test_short20"])
    max_relative_drop: float = 0.01          # vs the production run, per variant
    min_metric: dict[str, float] = Field(default_factory=dict)   # absolute floors
    min_coverage: float = 0.05               # catalog coverage@10 on full profiles
    must_beat: str | None = "popular"        # candidate model the ranker must beat


class SearchConfig(BaseModel):
    """Plot search, chosen on the search benchmark (evaluation/compare_search.py)."""

    encoder: str = "BAAI/bge-m3"
    query_prefix: str = ""                   # e5 needs "query: " / "passage: ", bge-m3 none
    passage_prefix: str = ""
    themes_min_rank: int | None = 60         # AniList tag rank for "Themes: ..."; None = off
    max_themes: int = 8
    popularity_weight: float = 0.02          # score = cosine + w * z(log popularity), top-100
    max_seq_length: int = 512


class PipelineConfig(BaseModel):
    seed: int = 42
    paths: Paths
    etl: EtlConfig = Field(default_factory=EtlConfig)
    labels: LabelConfig = Field(default_factory=LabelConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    models: dict[str, Any] = Field(default_factory=dict)
    ranker: RankerConfig = Field(default_factory=RankerConfig)
    gate: GateConfig = Field(default_factory=GateConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)


def load_config(path: str | Path = DEFAULT_CONFIG) -> PipelineConfig:
    with open(path, encoding="utf-8") as f:
        return PipelineConfig.model_validate(yaml.safe_load(f))
