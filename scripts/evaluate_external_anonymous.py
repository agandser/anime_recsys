"""Evaluate external AnimeRecBERT on the anonymous-profile protocol."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_external_animerecbert import load_external_model
from scripts.train_anonymous_ranker import (
    _build_features_for_users,
    _profile_from_train,
    _sample_users,
)
from src.evaluation.metrics import compare_models, evaluate_ranking
from src.models.ranker import RankerModel
from src.pipeline.inference import RecommendationPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--external-dir", default="artifacts/external_animerecbert")
    parser.add_argument("--ranker-users", type=int, default=1500)
    parser.add_argument("--eval-users", type=int, default=800)
    parser.add_argument("--candidate-count", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output-dir", default="artifacts/external_animerecbert/anonymous_eval")
    parser.add_argument("--train-ranker-with-external", action="store_true")
    parser.add_argument("--iterations", type=int, default=450)
    parser.add_argument("--task-type", choices=["CPU", "GPU"], default="CPU")
    return parser.parse_args()


def _external_scores_for_profiles(
    model,
    eval_features: pd.DataFrame,
    profiles: dict[int, list[dict[str, float]]],
    anime_id_by_idx: np.ndarray,
    external_smap: dict[int, int],
    mask_token: int,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    signed = np.full(len(eval_features), -1e9, dtype=np.float32)
    positive = np.full(len(eval_features), -1e9, dtype=np.float32)
    grouped = eval_features.groupby("user_idx").indices
    users = [int(uid) for uid in grouped if int(uid) in profiles]

    def make_sequence(profile: list[dict[str, float]], sign: str) -> list[int] | None:
        if sign == "positive":
            rows = [r for r in profile if float(r["score"]) >= 7.0]
        else:
            rows = [r for r in profile if float(r["score"]) <= 5.0]
        tokens = [external_smap.get(int(r["anime_id"])) for r in rows]
        tokens = [int(t) for t in tokens if t is not None and int(t) > 0]
        if not tokens:
            return None
        tokens = tokens[-127:] + [mask_token]
        return [0] * (128 - len(tokens)) + tokens

    with torch.no_grad():
        for start in range(0, len(users), batch_size):
            batch_users = users[start : start + batch_size]
            pos_sequences = [make_sequence(profiles[uid], "positive") for uid in batch_users]
            neg_sequences = [make_sequence(profiles[uid], "negative") for uid in batch_users]

            pos_logits = None
            if any(seq is not None for seq in pos_sequences):
                tensor = torch.tensor(
                    [seq if seq is not None else [0] * 127 + [mask_token] for seq in pos_sequences],
                    dtype=torch.long,
                    device=device,
                )
                pos_logits = model.score_last(tensor).detach().cpu().numpy()

            neg_logits = None
            if any(seq is not None for seq in neg_sequences):
                tensor = torch.tensor(
                    [seq if seq is not None else [0] * 127 + [mask_token] for seq in neg_sequences],
                    dtype=torch.long,
                    device=device,
                )
                neg_logits = model.score_last(tensor).detach().cpu().numpy()

            for row_idx, uid in enumerate(batch_users):
                indices = np.asarray(grouped[uid], dtype=np.int64)
                anime_idx = eval_features.iloc[indices]["anime_idx"].to_numpy(dtype=np.int64)
                anime_ids = anime_id_by_idx[anime_idx]
                tokens = np.array([external_smap.get(int(anime_id), 0) for anime_id in anime_ids])
                valid = tokens > 0
                if pos_logits is not None and pos_sequences[row_idx] is not None:
                    positive[indices[valid]] = pos_logits[row_idx, tokens[valid]]
                    signed[indices[valid]] = pos_logits[row_idx, tokens[valid]]
                if neg_logits is not None and neg_sequences[row_idx] is not None:
                    neg_values = neg_logits[row_idx, tokens[valid]]
                    if pos_logits is not None and pos_sequences[row_idx] is not None:
                        signed[indices[valid]] -= neg_values
                    else:
                        signed[indices[valid]] = -neg_values
    return signed, positive


def main() -> None:
    args = parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seed = int(cfg.get("seed", 42))
    artifacts_dir = Path(args.artifacts_dir)
    external_dir = Path(args.external_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(artifacts_dir / "train.parquet")
    test_df = pd.read_parquet(Path(cfg["data"]["processed_dir"]) / "test.parquet")
    anime_meta = pd.read_parquet(Path(cfg["data"]["processed_dir"]) / "anime_meta.parquet")
    anime_id_by_idx = anime_meta.sort_values("anime_idx")["anime_id"].to_numpy(dtype=np.int64)

    ranker_users, eval_users = _sample_users(
        train_df,
        test_df,
        n_ranker_users=args.ranker_users,
        n_eval_users=args.eval_users,
        seed=seed,
    )
    print(f"anonymous eval users={len(eval_users):,}", flush=True)

    pipe = RecommendationPipeline(str(artifacts_dir))
    pipe.load()

    train_by_user = {int(uid): group for uid, group in train_df.groupby("user_idx", sort=False)}
    train_features = None
    train_profiles = None
    if args.train_ranker_with_external:
        print("building anonymous ranker training features", flush=True)
        train_features = _build_features_for_users(
            pipe,
            train_df,
            test_df,
            ranker_users,
            candidate_count=args.candidate_count,
            seed=seed,
        )
        train_rng = np.random.default_rng(seed)
        train_profiles = {
            synthetic_uid: _profile_from_train(train_by_user[int(user_idx)], train_rng)
            for synthetic_uid, user_idx in enumerate(ranker_users)
            if int(user_idx) in train_by_user
        }

    print("building anonymous ranker eval features", flush=True)
    eval_features = _build_features_for_users(
        pipe,
        train_df,
        test_df,
        eval_users,
        candidate_count=args.candidate_count,
        seed=seed + 1,
    )
    eval_features["catboost_full"] = pipe.ranker.predict(eval_features)

    rng = np.random.default_rng(seed + 1)
    profiles = {
        synthetic_uid: _profile_from_train(train_by_user[int(user_idx)], rng)
        for synthetic_uid, user_idx in enumerate(eval_users)
        if int(user_idx) in train_by_user
    }

    with (external_dir / "dataset.pkl").open("rb") as f:
        external_dataset = pickle.load(f)
    external_smap = {int(k): int(v) for k, v in external_dataset["smap"].items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, state = load_external_model(external_dir / "pretrained_bert.pth", device=device)
    mask_token = state["bert.embedding.token.weight"].shape[0] - 1
    print(f"external device={device}, mask_token={mask_token}", flush=True)

    if train_features is not None and train_profiles is not None:
        train_signed, train_positive = _external_scores_for_profiles(
            model=model,
            eval_features=train_features,
            profiles=train_profiles,
            anime_id_by_idx=anime_id_by_idx,
            external_smap=external_smap,
            mask_token=mask_token,
            device=device,
            batch_size=args.batch_size,
        )
        train_features["external_animerecbert_score"] = train_signed
        train_features["external_animerecbert_pos_score"] = train_positive

    signed, positive = _external_scores_for_profiles(
        model=model,
        eval_features=eval_features,
        profiles=profiles,
        anime_id_by_idx=anime_id_by_idx,
        external_smap=external_smap,
        mask_token=mask_token,
        device=device,
        batch_size=args.batch_size,
    )
    eval_features["external_animerecbert_score"] = signed
    eval_features["external_animerecbert_pos_score"] = positive

    results = {
        "catboost_full": evaluate_ranking(eval_features, "catboost_full"),
        "our_bert4rec": evaluate_ranking(eval_features, "bert4rec_score"),
        "our_bert4rec_pos": evaluate_ranking(eval_features, "bert4rec_pos_score"),
        "external_animerecbert": evaluate_ranking(eval_features, "external_animerecbert_score"),
        "external_animerecbert_pos": evaluate_ranking(
            eval_features,
            "external_animerecbert_pos_score",
        ),
    }
    comparison = compare_models(results)
    comparison.to_csv(output_dir / "anonymous_external_comparison.csv", index=False)
    eval_features[
        [
            "user_idx",
            "anime_idx",
            "label",
            "catboost_full",
            "bert4rec_score",
            "bert4rec_pos_score",
            "external_animerecbert_score",
            "external_animerecbert_pos_score",
        ]
    ].to_parquet(output_dir / "anonymous_external_scores.parquet", index=False)

    if train_features is not None:
        ranker_cfg = cfg["models"]["ranker"]["catboost"].copy()
        ranker_cfg["iterations"] = int(args.iterations)
        ranker_cfg["task_type"] = args.task_type
        if ranker_cfg.get("task_type") == "CPU":
            ranker_cfg.pop("devices", None)
        external_ranker = RankerModel(**ranker_cfg)
        external_ranker.fit(train_features, eval_features=eval_features)
        eval_features["catboost_with_external_animerecbert"] = external_ranker.predict(
            eval_features
        )
        external_ranker_metrics = evaluate_ranking(
            eval_features,
            "catboost_with_external_animerecbert",
            top_k_values=[5, 10, 20],
        )
        results["catboost_with_external_animerecbert"] = external_ranker_metrics
        comparison = compare_models(results)
        comparison.to_csv(output_dir / "anonymous_external_comparison.csv", index=False)
        external_ranker_metrics.to_csv(
            output_dir / "ranker_with_external_metrics.csv",
            index=False,
        )
        external_ranker.get_feature_importance().to_csv(
            output_dir / "ranker_with_external_feature_importance.csv",
            index=False,
        )
        external_ranker.save(str(output_dir / "ranker_with_external"))

    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
