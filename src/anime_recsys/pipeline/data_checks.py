"""Data checks between ETL and training: fail fast before burning GPU hours.

    python -m anime_recsys.pipeline.data_checks [--clickhouse]

etl        the Spark report (data/lake/etl_report.json) is sane: splits are non-empty and
           sized as configured, val/test users have hidden positives, the positive share
           is plausible, k-core filtering did not eat the dataset
clickhouse the warehouse holds exactly what the lake holds (row counts per split), so
           SQL analytics and the models see the same data
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from loguru import logger

from anime_recsys.config import PipelineConfig, load_config


def check_etl_report(report: dict, cfg: PipelineConfig, min_users: int = 1000,
                     min_kept: float = 0.8, share_tol: float = 0.02,
                     positive_share: tuple[float, float] = (0.5, 0.95)) -> list[str]:
    """Return a list of problems (empty = all good)."""
    problems: list[str] = []
    splits = report.get("splits", {})
    total_users = sum(s.get("users", 0) for s in splits.values()) or 1
    for name, frac in cfg.etl.split_fractions.items():
        s = splits.get(name)
        if not s:
            problems.append(f"split {name} is missing")
            continue
        if s["users"] < min_users:
            problems.append(f"split {name}: only {s['users']} users")
        share = s["users"] / total_users
        if abs(share - frac) > share_tol:
            problems.append(f"split {name}: {share:.3f} of users, expected {frac}")
        if name != "train" and s.get("holdout_ratings", 0) <= 0:
            problems.append(f"split {name}: no holdout ratings to evaluate on")
        lo, hi = positive_share
        if not lo <= s.get("positive_share", 0) <= hi:
            problems.append(f"split {name}: positive share {s.get('positive_share')}")
    kept = report.get("clean_ratings", 0) / max(report.get("raw_ratings", 0), 1)
    if kept < min_kept:
        problems.append(f"only {kept:.1%} of raw ratings survived cleaning / k-core")
    if report.get("n_items", 0) < 1000:
        problems.append(f"vocabulary has only {report.get('n_items')} items")
    return problems


def check_clickhouse(report: dict) -> list[str]:
    from anime_recsys.data.clickhouse_load import client

    rows = dict(client().query(
        "SELECT split, count() FROM recsys.ratings GROUP BY split").result_rows)
    problems = []
    for name, s in report.get("splits", {}).items():
        if rows.get(name) != s["ratings"]:
            problems.append(f"clickhouse {name}: {rows.get(name)} rows, lake has {s['ratings']}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clickhouse", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    report = json.loads((Path(cfg.paths.lake) / "etl_report.json").read_text())
    problems = check_etl_report(report, cfg)
    if args.clickhouse:
        problems += check_clickhouse(report)
    for p in problems:
        logger.error(p)
    if problems:
        sys.exit(1)
    logger.info("data checks passed")


if __name__ == "__main__":
    main()
