"""Train CatBoost for the explicit anonymous-profile serving protocol."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation.metrics import compare_models, evaluate_ranking
from src.models.ranker import RankerModel
from src.pipeline.inference import RecommendationPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--ranker-users", type=int, default=2500)
    parser.add_argument("--eval-users", type=int, default=1500)
    parser.add_argument("--candidate-count", type=int, default=280)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--task-type", choices=["CPU", "GPU"], default=None)
    parser.add_argument("--iterations", type=int, default=700)
    return parser.parse_args()


def _sample_users(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_ranker_users: int,
    n_eval_users: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    train_counts = train_df.groupby("user_idx")["rating"].agg(
        n_total="count",
        n_liked=lambda s: int((s >= 7).sum()),
        n_disliked=lambda s: int((s <= 5).sum()),
    )
    test_counts = test_df.groupby("user_idx")["rating"].agg(
        n_pos=lambda s: int((s >= 8).sum()),
        n_neg=lambda s: int((s <= 5).sum()),
    )
    eligible = train_counts.join(test_counts, how="inner").fillna(0)
    eligible = eligible.loc[
        (eligible["n_total"] >= 8)
        & (eligible["n_liked"] >= 2)
        & ((eligible["n_pos"] >= 1) | (eligible["n_neg"] >= 1))
    ]
    users = eligible.index.to_numpy(dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(users)
    n_total = min(len(users), n_ranker_users + n_eval_users)
    users = users[:n_total]
    return users[: min(n_ranker_users, len(users))], users[min(n_ranker_users, len(users)) :]


def _profile_from_train(group: pd.DataFrame, rng: np.random.Generator) -> list[dict[str, float]]:
    liked = group.loc[group["rating"] >= 7, ["anime_id", "rating"]]
    disliked = group.loc[group["rating"] <= 5, ["anime_id", "rating"]]
    neutral = group.loc[(group["rating"] > 5) & (group["rating"] < 7), ["anime_id", "rating"]]

    rows = []
    if not liked.empty:
        n_liked = min(len(liked), int(rng.integers(3, 9)))
        rows.append(liked.sample(n=n_liked, random_state=int(rng.integers(0, 2**31 - 1))))
    if not disliked.empty:
        n_disliked = min(len(disliked), int(rng.integers(1, 5)))
        rows.append(disliked.sample(n=n_disliked, random_state=int(rng.integers(0, 2**31 - 1))))
    if not neutral.empty and rng.random() < 0.35:
        rows.append(neutral.sample(n=1, random_state=int(rng.integers(0, 2**31 - 1))))
    if not rows:
        rows.append(group[["anime_id", "rating"]].sample(n=1))

    profile = pd.concat(rows, ignore_index=True).drop_duplicates("anime_id")
    return [
        {"anime_id": int(row.anime_id), "score": float(row.rating)}
        for row in profile.itertuples(index=False)
    ]


def _build_features_for_users(
    pipe: RecommendationPipeline,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    users: np.ndarray,
    candidate_count: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    train_by_user = {int(uid): group for uid, group in train_df.groupby("user_idx", sort=False)}
    test_by_user = {int(uid): group for uid, group in test_df.groupby("user_idx", sort=False)}
    frames = []

    for synthetic_uid, user_idx in enumerate(users):
        user_idx = int(user_idx)
        profile = _profile_from_train(train_by_user[user_idx], rng)
        holdout = test_by_user[user_idx]
        pos_items = set(holdout.loc[holdout["rating"] >= 8, "anime_idx"].astype(int))
        neg_items = set(holdout.loc[holdout["rating"] <= 5, "anime_idx"].astype(int))
        extra_items = pos_items | neg_items
        if not extra_items:
            continue

        bundle = pipe._build_anonymous_candidate_features(
            profile,
            top_k=20,
            candidate_count=candidate_count,
            serving_user_idx=synthetic_uid,
            extra_candidate_items=extra_items,
        )
        if bundle is None:
            continue
        features = bundle["features_df"].copy()
        features["label"] = 0.0
        features.loc[features["anime_idx"].astype(int).isin(pos_items), "label"] = 1.0
        features.loc[features["anime_idx"].astype(int).isin(neg_items), "label"] = 0.0
        if features["label"].sum() <= 0:
            continue
        frames.append(features)

    if not frames:
        raise RuntimeError("No anonymous-ranker training frames were produced")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    args = parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    artifacts_dir = Path(args.artifacts_dir)

    train_df = pd.read_parquet(artifacts_dir / "train.parquet")
    test_df = pd.read_parquet(Path(cfg["data"]["processed_dir"]) / "test.parquet")

    ranker_users, eval_users = _sample_users(
        train_df,
        test_df,
        n_ranker_users=args.ranker_users,
        n_eval_users=args.eval_users,
        seed=seed,
    )
    print(
        f"anonymous ranker users={len(ranker_users):,}, "
        f"eval users={len(eval_users):,}",
        flush=True,
    )

    pipe = RecommendationPipeline(str(artifacts_dir))
    pipe.load()

    print("building anonymous ranker training features", flush=True)
    ranker_features = _build_features_for_users(
        pipe,
        train_df,
        test_df,
        ranker_users,
        candidate_count=args.candidate_count,
        seed=seed,
    )
    print("building anonymous ranker eval features", flush=True)
    eval_features = _build_features_for_users(
        pipe,
        train_df,
        test_df,
        eval_users,
        candidate_count=args.candidate_count,
        seed=seed + 1,
    )
    print(
        f"train rows={len(ranker_features):,}, eval rows={len(eval_features):,}, "
        f"train positive rate={ranker_features.label.mean():.5f}, "
        f"eval positive rate={eval_features.label.mean():.5f}",
        flush=True,
    )

    ranker_cfg = cfg["models"]["ranker"]["catboost"].copy()
    ranker_cfg["iterations"] = int(args.iterations)
    if args.task_type is not None:
        ranker_cfg["task_type"] = args.task_type
    if ranker_cfg.get("task_type") == "CPU":
        ranker_cfg.pop("devices", None)
    ranker = RankerModel(**ranker_cfg)
    ranker.fit(ranker_features, eval_features=eval_features)
    eval_features["catboost_full"] = ranker.predict(eval_features)

    results = {"catboost_full": evaluate_ranking(eval_features, "catboost_full")}
    for score_col in sorted(c for c in eval_features.columns if c.endswith("_score")):
        results[score_col.removesuffix("_score")] = evaluate_ranking(eval_features, score_col)
    comparison = compare_models(results)
    print(comparison.to_string(index=False), flush=True)

    ranker.save(str(artifacts_dir / "ranker"))
    ranker.get_feature_importance().to_csv(
        artifacts_dir / "ranker_feature_importance.csv",
        index=False,
    )
    comparison.to_csv(artifacts_dir / "ranker_ablation.csv", index=False)
    print("saved anonymous-profile ranker", flush=True)


if __name__ == "__main__":
    main()
