"""Train lightweight anime content embeddings and export a retriever artifact."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd
import torch

from src.training.content_embeddings import (
    build_user_content_embeddings,
    fit_item_content_embeddings,
    fit_item_sentence_embeddings,
    reduce_text_embeddings,
    save_content_retriever,
    save_text_semantic_features,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--descriptions", default="data/enriched/anime_descriptions.parquet")
    parser.add_argument(
        "--method",
        choices=["hybrid", "sentence-transformer", "tfidf"],
        default="hybrid",
    )
    parser.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--n-components", type=int, default=128)
    parser.add_argument("--ranker-components", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    artifacts_dir = Path(args.artifacts_dir)

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    anime_meta = pd.read_parquet(processed_dir / "anime_meta.parquet")
    descriptions_path = Path(args.descriptions)
    if descriptions_path.exists():
        descriptions = pd.read_parquet(descriptions_path)
        anime_meta = anime_meta.merge(descriptions, on="anime_id", how="left")
        print(f"merged descriptions: {descriptions['synopsis'].notna().sum():,}")
    with open(processed_dir / "mappings.pkl", "rb") as f:
        mappings = pickle.load(f)

    if args.method in {"hybrid", "sentence-transformer"}:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"encoding descriptions with {args.model_name} on {device}")
        sentence_item_embeddings = fit_item_sentence_embeddings(
            anime_meta=anime_meta,
            n_items=mappings["n_anime"],
            model_name=args.model_name,
            batch_size=args.batch_size,
            device=device,
        )
        sentence_user_embeddings = build_user_content_embeddings(
            train_df=train_df,
            item_embeddings=sentence_item_embeddings,
            n_users=mappings["n_users"],
        )

        item_ranker_embeddings, user_ranker_embeddings = reduce_text_embeddings(
            item_embeddings=sentence_item_embeddings,
            user_embeddings=sentence_user_embeddings,
            n_components=args.ranker_components,
        )
        save_text_semantic_features(
            artifacts_dir / "text_semantic",
            user_embeddings=sentence_user_embeddings,
            item_embeddings=sentence_item_embeddings,
            user_ranker_embeddings=user_ranker_embeddings,
            item_ranker_embeddings=item_ranker_embeddings,
            model_name=args.model_name,
        )
        print(
            "saved semantic ranker embeddings: "
            f"users={user_ranker_embeddings.shape}, items={item_ranker_embeddings.shape}"
        )

        if args.method == "sentence-transformer":
            save_content_retriever(
                artifacts_dir / "content",
                user_embeddings=sentence_user_embeddings,
                item_embeddings=sentence_item_embeddings,
            )
            print(
                "saved sentence-transformer content retriever: "
                f"users={sentence_user_embeddings.shape}, items={sentence_item_embeddings.shape}"
            )

    if args.method in {"hybrid", "tfidf"}:
        tfidf_item_embeddings = fit_item_content_embeddings(
            anime_meta=anime_meta,
            n_items=mappings["n_anime"],
            n_components=args.n_components,
        )
        tfidf_user_embeddings = build_user_content_embeddings(
            train_df=train_df,
            item_embeddings=tfidf_item_embeddings,
            n_users=mappings["n_users"],
        )
        save_content_retriever(
            artifacts_dir / "content",
            user_embeddings=tfidf_user_embeddings,
            item_embeddings=tfidf_item_embeddings,
        )
        print(
            "saved TF-IDF content retriever: "
            f"users={tfidf_user_embeddings.shape}, items={tfidf_item_embeddings.shape}"
        )


if __name__ == "__main__":
    main()
