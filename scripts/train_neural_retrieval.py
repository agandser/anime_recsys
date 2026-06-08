"""Train RecBole neural retrieval models and export serving embeddings."""

from __future__ import annotations

import argparse
import pickle
import shutil
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.training.recbole_gpu import (
    export_bert4rec_topk_retriever,
    export_ease_similarity,
    export_full_sort_topk_retriever,
    export_multivae_online_retriever,
    patch_recbole_compat,
    save_metrics,
    train_recbole_model,
    write_bert4rec_atomic,
    write_ease_atomic,
    write_multivae_atomic,
)


def copy_latest_checkpoint(artifacts_dir: Path, model_prefix: str, output_name: str) -> Path | None:
    """Keep a stable copy of the latest RecBole checkpoint."""
    checkpoint_dir = artifacts_dir / "recbole_checkpoints"
    candidates = sorted(
        checkpoint_dir.glob(f"{model_prefix}-*.pth"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        print(f"No {model_prefix} checkpoint found in {checkpoint_dir}", flush=True)
        return None

    stable_dir = artifacts_dir / "checkpoints"
    stable_dir.mkdir(parents=True, exist_ok=True)
    output_path = stable_dir / output_name
    shutil.copy2(candidates[0], output_path)
    print(f"Saved stable checkpoint copy: {output_path}", flush=True)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--ease-only", action="store_true")
    parser.add_argument("--multivae-only", action="store_true")
    parser.add_argument("--bert4rec-only", action="store_true")
    parser.add_argument(
        "--bert4rec-max-users",
        type=int,
        default=None,
        help=(
            "Train BERT4Rec on the most active positive users, "
            "while exporting into full user space."
        ),
    )
    parser.add_argument("--export-top-k", type=int, default=500)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    config_path = root / args.config
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["seed"]
    recbole_cfg = cfg["models"]["retrieval"]["recbole"]
    artifacts_dir = root / "artifacts"
    processed_dir = root / "data" / "processed"
    recbole_root = root / "data" / "recbole"

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    with open(processed_dir / "mappings.pkl", "rb") as f:
        mappings = pickle.load(f)

    n_users = mappings["n_users"]
    n_items = mappings["n_anime"]
    rating_threshold = float(recbole_cfg.get("rating_threshold", 7.0))
    epochs = args.epochs or int(recbole_cfg.get("epochs", 30))

    print(
        "torch:",
        torch.__version__,
        "cuda:",
        torch.cuda.is_available(),
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        flush=True,
    )
    print(f"users={n_users:,} anime={n_items:,} train_rows={len(train_df):,}", flush=True)

    patch_recbole_compat()

    base_recbole_config = {
        "data_path": str(recbole_root),
        "USER_ID_FIELD": "user_id",
        "ITEM_ID_FIELD": "item_id",
        "RATING_FIELD": "rating",
        "LABEL_FIELD": "label",
        "load_col": {"inter": ["user_id", "item_id", "rating"]},
        "use_gpu": bool(recbole_cfg.get("use_gpu", True)),
        "gpu_id": int(recbole_cfg.get("gpu_id", 0)),
        "seed": seed,
        "epochs": epochs,
        "stopping_step": int(recbole_cfg.get("stopping_step", 4)),
        "eval_step": int(recbole_cfg.get("eval_step", 1)),
        "train_batch_size": int(recbole_cfg.get("train_batch_size", 4096)),
        "eval_batch_size": int(recbole_cfg.get("eval_batch_size", 4096)),
        "show_progress": False,
        "checkpoint_dir": str(artifacts_dir / "recbole_checkpoints"),
    }

    requested = {
        name
        for name, enabled in {
            "ease": args.ease_only,
            "multivae": args.multivae_only,
            "bert4rec": args.bert4rec_only,
        }.items()
        if enabled
    }
    if not requested:
        requested = {"ease", "multivae", "bert4rec"}

    if "ease" in requested:
        print("Preparing EASE atomic data...", flush=True)
        write_ease_atomic(train_df, recbole_root, rating_threshold=rating_threshold)
        ease_config = {
            **base_recbole_config,
            "metrics": ["Recall", "NDCG", "MRR"],
            "topk": [10, 20, 50],
            "valid_metric": "NDCG@20",
            "eval_args": {
                "split": {"RS": [0.9, 0.05, 0.05]},
                "order": "RO",
                "group_by": "user",
                "mode": "full",
            },
            "reg_weight": 300.0,
        }
        print("Training EASE...", flush=True)
        model, dataset, metrics = train_recbole_model("EASE", "anime_ease", ease_config)
        export_ease_similarity(
            model,
            artifacts_dir / "ease",
            dataset=dataset,
            n_users=n_users,
            n_items=n_items,
            train_df=train_df,
            rating_threshold=rating_threshold,
        )
        save_metrics(metrics, artifacts_dir / "ease" / "metrics.pkl")
        print(f"EASE metrics: {metrics}", flush=True)

    if "multivae" in requested:
        print("Preparing MultiVAE atomic data...", flush=True)
        write_multivae_atomic(train_df, recbole_root, rating_threshold=rating_threshold)
        multivae_config = {
            **base_recbole_config,
            **recbole_cfg.get("multivae", {}),
            "metrics": ["Recall", "NDCG", "MRR"],
            "topk": [10, 20, 50],
            "valid_metric": "NDCG@20",
            "eval_args": {
                "split": {"RS": [0.9, 0.05, 0.05]},
                "order": "RO",
                "group_by": "user",
                "mode": "full",
            },
        }
        if args.epochs is not None:
            multivae_config["epochs"] = args.epochs
        print("Training MultiVAE...", flush=True)
        model, dataset, metrics = train_recbole_model(
            "MultiVAE",
            "anime_multivae",
            multivae_config,
        )
        export_full_sort_topk_retriever(
            model=model,
            dataset=dataset,
            n_users=n_users,
            n_items=n_items,
            output_dir=artifacts_dir / "multivae",
            name="multivae",
            top_k=args.export_top_k,
            seen_df=train_df,
        )
        export_multivae_online_retriever(
            model=model,
            dataset=dataset,
            n_items=n_items,
            output_dir=artifacts_dir / "multivae_online",
        )
        copy_latest_checkpoint(artifacts_dir, "MultiVAE", "multivae.pth")
        save_metrics(metrics, artifacts_dir / "multivae" / "metrics.pkl")
        print(f"MultiVAE metrics: {metrics}", flush=True)

    if "bert4rec" in requested:
        bert_train_df = train_df
        if args.bert4rec_max_users is not None:
            positives = train_df.loc[train_df["rating"] >= rating_threshold]
            top_users = (
                positives.groupby("user_idx")
                .size()
                .sort_values(ascending=False)
                .head(args.bert4rec_max_users)
                .index
            )
            bert_train_df = train_df.loc[train_df["user_idx"].isin(top_users)].copy()
            print(
                "BERT4Rec high-signal subset: "
                f"{bert_train_df['user_idx'].nunique():,} users, "
                f"{len(bert_train_df):,} interactions",
                flush=True,
            )
        print("Preparing BERT4Rec atomic data...", flush=True)
        write_bert4rec_atomic(
            bert_train_df,
            recbole_root,
            rating_threshold=rating_threshold,
            seed=seed,
        )
        bert4rec_config = {
            **base_recbole_config,
            **recbole_cfg.get("bert4rec", {}),
            "load_col": {"inter": ["user_id", "item_id", "rating", "timestamp"]},
            "TIME_FIELD": "timestamp",
            "metrics": ["Recall", "NDCG", "MRR"],
            "topk": [10, 20, 50],
            "valid_metric": "NDCG@20",
            "eval_args": {
                "split": {"LS": "valid_and_test"},
                "order": "TO",
                "group_by": "user",
                "mode": "full",
            },
            "train_neg_sample_args": None,
        }
        if args.epochs is not None:
            bert4rec_config["epochs"] = args.epochs
        print("Training BERT4Rec...", flush=True)
        model, dataset, metrics = train_recbole_model(
            "BERT4Rec",
            "anime_bert4rec",
            bert4rec_config,
        )
        export_bert4rec_topk_retriever(
            model=model,
            dataset=dataset,
            train_df=bert_train_df,
            n_users=n_users,
            n_items=n_items,
            output_dir=artifacts_dir / "bert4rec",
            top_k=args.export_top_k,
            rating_threshold=rating_threshold,
            seed=seed,
        )
        copy_latest_checkpoint(artifacts_dir, "BERT4Rec", "bert4rec.pth")
        save_metrics(metrics, artifacts_dir / "bert4rec" / "metrics.pkl")
        print(f"BERT4Rec metrics: {metrics}", flush=True)


if __name__ == "__main__":
    main()
