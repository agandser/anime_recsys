"""Train basic retrieval artifacts: Popular baseline and implicit ALS."""

from __future__ import annotations

import argparse
import pickle
import shutil
from pathlib import Path

import pandas as pd
import yaml
from scipy.sparse import load_npz

from src.models.als import ALSModel
from src.retrieval import PopularRetriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--processed-dir", default=None)
    parser.add_argument("--artifacts-dir", default="artifacts")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    processed_dir = Path(args.processed_dir or cfg["data"]["processed_dir"])
    artifacts_dir = Path(args.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    with open(processed_dir / "mappings.pkl", "rb") as f:
        mappings = pickle.load(f)

    for filename in ["mappings.pkl", "anime_meta.parquet", "train.parquet"]:
        shutil.copy2(processed_dir / filename, artifacts_dir / filename)

    popular = PopularRetriever()
    popular.fit(train_df, n_items=mappings["n_anime"])
    popular.save(str(artifacts_dir / "popular"))

    als_cfg = cfg["models"]["retrieval"]["als"]
    interaction_matrix = load_npz(processed_dir / "train_interactions.npz")
    als = ALSModel(
        factors=int(als_cfg["factors"]),
        regularization=float(als_cfg["regularization"]),
        iterations=int(als_cfg["iterations"]),
        use_gpu=bool(als_cfg.get("use_gpu", False)),
        random_state=int(cfg.get("seed", 42)),
    )
    als.fit(interaction_matrix)
    als.save(str(artifacts_dir / "als"))

    print(
        "saved basic retrieval artifacts: "
        f"users={mappings['n_users']:,}, anime={mappings['n_anime']:,}"
    )


if __name__ == "__main__":
    main()
