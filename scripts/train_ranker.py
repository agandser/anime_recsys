"""Train CatBoost ranker from saved retrieval artifacts."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from src.data.features import build_ranker_features
from src.evaluation.metrics import compare_models, evaluate_ranking
from src.models.als import ALSModel
from src.models.ranker import RankerModel
from src.retrieval import (
    CandidateGenerator,
    ImplicitALSRetriever,
    ItemSimilarityRetriever,
    NeuralEmbeddingRetriever,
    PopularRetriever,
    PrecomputedScoreRetriever,
)


def load_retrieval_models(artifacts_dir: Path) -> list:
    models = [ImplicitALSRetriever(ALSModel.load(str(artifacts_dir / "als")))]

    optional_loaders = [
        ("popular", lambda p: PopularRetriever.load(str(p))),
        ("content", lambda p: NeuralEmbeddingRetriever.load(str(p), name="content")),
        ("ease", lambda p: ItemSimilarityRetriever.load(str(p), name="ease")),
        ("multivae", lambda p: PrecomputedScoreRetriever.load(str(p), name="multivae")),
        ("bert4rec", lambda p: PrecomputedScoreRetriever.load(str(p), name="bert4rec")),
    ]
    for name, loader in optional_loaders:
        path = artifacts_dir / name
        if path.exists():
            models.append(loader(path))
    return models


def split_holdout_for_ranker(
    holdout_df: pd.DataFrame,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    ranker_parts = []
    final_parts = []
    for _, group in holdout_df.groupby("user_idx", sort=False):
        indices = group.index.to_numpy().copy()
        rng.shuffle(indices)
        n_ranker = max(1, len(indices) // 2)
        ranker_parts.append(holdout_df.loc[indices[:n_ranker]])
        final_parts.append(holdout_df.loc[indices[n_ranker:]])
    return pd.concat(ranker_parts, ignore_index=True), pd.concat(final_parts, ignore_index=True)


def build_candidate_frame(
    holdout_df: pd.DataFrame,
    generator: CandidateGenerator,
    seen_by_user: dict[int, set[int]],
    top_k_per_model: int,
    force_add_positives: bool,
) -> pd.DataFrame:
    frames = []
    positives_by_user = holdout_df.groupby("user_idx")["anime_idx"].apply(
        lambda s: set(s.astype(int))
    )
    for user_idx, positives in tqdm(positives_by_user.items(), total=len(positives_by_user)):
        candidates = generator.recommend(
            user_idx=int(user_idx),
            top_k_per_model=top_k_per_model,
            exclude_items=seen_by_user.get(int(user_idx), set()),
        )
        if force_add_positives:
            missing = positives - set(candidates["anime_idx"].astype(int))
            if missing:
                candidates = pd.concat(
                    [
                        candidates,
                        pd.DataFrame(
                            {
                                "user_idx": [int(user_idx)] * len(missing),
                                "anime_idx": sorted(missing),
                            }
                        ),
                    ],
                    ignore_index=True,
                )
        candidates["label"] = candidates["anime_idx"].astype(int).isin(positives).astype(int)
        frames.append(candidates)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--processed-dir", default=None)
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--ranker-users", type=int, default=6000)
    parser.add_argument("--top-k-per-model", type=int, default=100)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seed = int(cfg.get("seed", 42))
    processed_dir = Path(args.processed_dir or cfg["data"]["processed_dir"])
    artifacts_dir = Path(args.artifacts_dir)

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")
    anime_meta = pd.read_parquet(processed_dir / "anime_meta.parquet")
    with open(processed_dir / "mappings.pkl", "rb") as f:
        mappings = pickle.load(f)

    rng = np.random.default_rng(seed)
    test_users = test_df["user_idx"].drop_duplicates().to_numpy()
    if len(test_users) > args.ranker_users:
        sampled_users = set(rng.choice(test_users, size=args.ranker_users, replace=False).tolist())
        test_df = test_df.loc[test_df["user_idx"].isin(sampled_users)].copy()

    ranker_holdout, final_holdout = split_holdout_for_ranker(test_df, seed=seed)
    print(
        f"ranker users={ranker_holdout.user_idx.nunique():,}, "
        f"final users={final_holdout.user_idx.nunique():,}"
    )

    retrieval_models = load_retrieval_models(artifacts_dir)
    print("retrieval models:", [model.name for model in retrieval_models])
    generator = CandidateGenerator(retrieval_models)

    seen_by_user = {
        int(uid): set(group["anime_idx"].astype(int).tolist())
        for uid, group in train_df.groupby("user_idx")
    }

    print("building ranker candidates")
    ranker_candidates = build_candidate_frame(
        ranker_holdout,
        generator,
        seen_by_user,
        top_k_per_model=args.top_k_per_model,
        force_add_positives=True,
    )
    print("building final candidates")
    final_candidates = build_candidate_frame(
        final_holdout,
        generator,
        seen_by_user,
        top_k_per_model=args.top_k_per_model,
        force_add_positives=False,
    )

    print(
        f"ranker candidates={len(ranker_candidates):,}, "
        f"final candidates={len(final_candidates):,}, "
        f"final positive rate={final_candidates.label.mean():.5f}"
    )

    ranker_scores = generator.score_candidates(ranker_candidates)
    final_scores = generator.score_candidates(final_candidates)

    ranker_features = build_ranker_features(
        candidates_df=ranker_candidates,
        train_df=train_df,
        anime_meta=anime_meta,
        retrieval_scores=ranker_scores,
    )
    final_features = build_ranker_features(
        candidates_df=final_candidates,
        train_df=train_df,
        anime_meta=anime_meta,
        retrieval_scores=final_scores,
    )

    ranker_cfg = cfg["models"]["ranker"]["catboost"].copy()
    ranker = RankerModel(**ranker_cfg)
    ranker.fit(ranker_features, eval_features=final_features)
    final_features["catboost_full"] = ranker.predict(final_features)

    results = {"catboost_full": evaluate_ranking(final_features, "catboost_full")}
    for score_col in sorted(c for c in final_features.columns if c.endswith("_score")):
        results[score_col.removesuffix("_score")] = evaluate_ranking(final_features, score_col)
    comparison = compare_models(results)
    print(comparison.to_string(index=False))

    ranker.save(str(artifacts_dir / "ranker"))
    importance = ranker.get_feature_importance()
    comparison.to_csv(artifacts_dir / "ranker_ablation.csv", index=False)
    importance.to_csv(artifacts_dir / "ranker_feature_importance.csv", index=False)
    print(f"saved ranker artifacts to {artifacts_dir.resolve()}")
    print(f"data shape: users={mappings['n_users']:,}, anime={mappings['n_anime']:,}")


if __name__ == "__main__":
    main()
