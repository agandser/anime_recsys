"""Prepare the processed recommendation dataset from configs/config.yaml."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.data.preprocess import preprocess_and_save


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--sample-n-users", type=int, default=None)
    parser.add_argument("--processed-dir", default=None)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_cfg = cfg["data"]

    sample_n_users = (
        args.sample_n_users
        if args.sample_n_users is not None
        else data_cfg.get("sample_n_users")
    )
    processed_dir = args.processed_dir or data_cfg["processed_dir"]

    preprocess_and_save(
        raw_dir=data_cfg["raw_dir"],
        processed_dir=processed_dir,
        sample_n_users=sample_n_users,
        min_ratings_per_user=int(data_cfg["min_ratings_per_user"]),
        min_ratings_per_anime=int(data_cfg["min_ratings_per_anime"]),
        test_size=int(data_cfg["test_size"]),
        negative_samples=int(data_cfg["negative_samples"]),
        filter_recommendation_catalog=bool(
            data_cfg.get("filter_recommendation_catalog", True)
        ),
        catalog_min_score=float(data_cfg.get("catalog_min_score", 6.5)),
        seed=int(cfg.get("seed", 42)),
    )
    print(f"processed data saved to {Path(processed_dir)}")


if __name__ == "__main__":
    main()
