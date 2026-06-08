"""Evaluate MRamazan/AnimeRecBERT-Hybrid checkpoint on our split."""

from __future__ import annotations

import argparse
import pickle
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as functional
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_ranker import (  # noqa: E402
    build_candidate_frame,
    load_retrieval_models,
    split_holdout_for_ranker,
)
from src.data.features import build_ranker_features  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    ap_at_k,
    compare_models,
    evaluate_ranking,
    hitrate_at_k,
    mrr_at_k,
    ndcg_at_k,
)
from src.models.ranker import RankerModel  # noqa: E402
from src.retrieval import CandidateGenerator  # noqa: E402


class ExternalLayerNorm(nn.Module):
    def __init__(self, features: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


class GELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (1 + torch.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x.pow(3))))


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(self.activation(self.w_1(x))))


class SublayerConnection(nn.Module):
    def __init__(self, size: int, dropout: float) -> None:
        super().__init__()
        self.norm = ExternalLayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, sublayer) -> torch.Tensor:
        return x + self.dropout(sublayer(self.norm(x)))


class Attention(nn.Module):
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
        dropout: nn.Dropout | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = torch.matmul(query, key.transpose(-2, -1)) / np.sqrt(query.size(-1))
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        p_attn = functional.softmax(scores, dim=-1)
        if dropout is not None:
            p_attn = dropout(p_attn)
        return torch.matmul(p_attn, value), p_attn


class MultiHeadedAttention(nn.Module):
    def __init__(self, h: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self.d_k = d_model // h
        self.h = h
        self.linear_layers = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(3)])
        self.output_linear = nn.Linear(d_model, d_model)
        self.attention = Attention()
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size = query.size(0)
        query, key, value = [
            layer(x).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
            for layer, x in zip(self.linear_layers, (query, key, value), strict=True)
        ]
        x, _ = self.attention(query, key, value, mask=mask, dropout=self.dropout)
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)
        return self.output_linear(x)


class TransformerBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, feed_forward_hidden: int, dropout: float) -> None:
        super().__init__()
        self.attention = MultiHeadedAttention(h=heads, d_model=hidden, dropout=dropout)
        self.feed_forward = PositionwiseFeedForward(
            d_model=hidden,
            d_ff=feed_forward_hidden,
            dropout=dropout,
        )
        self.input_sublayer = SublayerConnection(size=hidden, dropout=dropout)
        self.output_sublayer = SublayerConnection(size=hidden, dropout=dropout)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.input_sublayer(x, lambda y: self.attention(y, y, y, mask=mask))
        x = self.output_sublayer(x, self.feed_forward)
        return self.dropout(x)


class ExternalHybridEmbedding(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], dropout: float) -> None:
        super().__init__()
        token_weight = state["bert.embedding.token.weight"]
        genre_weight = state["bert.embedding.genre_embed.weight"]
        hidden = token_weight.shape[1]
        max_genres = state["bert.embedding.genre_ids"].shape[1]

        self.vocab_size = token_weight.shape[0]
        self.max_genres_per_anime = max_genres
        self.token = nn.Embedding(self.vocab_size, hidden, padding_idx=0)
        self.genre_embed = nn.Embedding(genre_weight.shape[0], hidden, padding_idx=0)
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )
        self.genre_aggregation = nn.Parameter(torch.ones(max_genres) / max_genres)
        self.genre_attention = nn.MultiheadAttention(hidden, num_heads=4, batch_first=True)
        self.dropout = nn.Dropout(p=dropout)

        self.register_buffer("token_ids", state["bert.embedding.token_ids"].clone().long())
        self.register_buffer("genre_ids", state["bert.embedding.genre_ids"].clone().long())

    def _get_multi_genre_mapping(self, sequence: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = sequence.shape
        device = sequence.device
        sequence = torch.clamp(sequence, 0, self.vocab_size - 1)
        genre_sequences = torch.zeros(
            batch_size,
            seq_len,
            self.max_genres_per_anime,
            device=device,
            dtype=torch.long,
        )
        flat_sequence = sequence.flatten()
        token_ids = self.token_ids.to(device)
        genre_ids = self.genre_ids.to(device)
        token_mask = torch.isin(flat_sequence, token_ids)
        if token_mask.any():
            sorted_indices = torch.argsort(token_ids)
            sorted_tokens = token_ids[sorted_indices]
            sorted_genres = genre_ids[sorted_indices]
            valid_tokens = flat_sequence[token_mask]
            indices = torch.searchsorted(sorted_tokens, valid_tokens)
            indices = torch.clamp(indices, 0, len(sorted_tokens) - 1)
            exact_matches = sorted_tokens[indices] == valid_tokens
            valid_positions = token_mask.nonzero(as_tuple=True)[0][exact_matches]
            genre_sequences.view(-1, self.max_genres_per_anime)[valid_positions] = (
                sorted_genres[indices[exact_matches]]
            )
        return genre_sequences

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        sequence = torch.clamp(sequence, 0, self.vocab_size - 1)
        token_emb = self.token(sequence)
        genre_sequences = self._get_multi_genre_mapping(sequence)
        genre_embeddings = self.genre_embed(genre_sequences)
        weights = functional.softmax(self.genre_aggregation, dim=0)
        genre_emb = torch.einsum("bsgd,g->bsd", genre_embeddings, weights)
        return self.dropout(self.fusion_layer(torch.cat([token_emb, genre_emb], dim=-1)))


class ExternalBERT(nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], max_len: int, dropout: float) -> None:
        super().__init__()
        hidden = state["bert.embedding.token.weight"].shape[1]
        n_layers = len({
            key.split(".")[2]
            for key in state
            if key.startswith("bert.transformer_blocks.")
        })
        self.hidden = hidden
        self.embedding = ExternalHybridEmbedding(state, dropout=dropout)
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(hidden, 4, hidden * 4, dropout) for _ in range(n_layers)]
        )
        self.max_len = max_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = (x > 0).unsqueeze(1).repeat(1, x.size(1), 1).unsqueeze(1)
        x = self.embedding(x)
        for transformer in self.transformer_blocks:
            x = transformer(x, mask)
        return x


class ExternalBERTModel(nn.Module):
    def __init__(
        self,
        state: dict[str, torch.Tensor],
        max_len: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.bert = ExternalBERT(state, max_len=max_len, dropout=dropout)
        self.out = nn.Linear(state["out.weight"].shape[1], state["out.weight"].shape[0])

    def score_last(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.bert(x)[:, -1, :])


def load_external_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[ExternalBERTModel, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint)
    model = ExternalBERTModel(state)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, state


def make_user_sequences(
    train_df: pd.DataFrame,
    users: Iterable[int],
    external_smap: dict[int, int],
    max_len: int,
    mask_token: int,
) -> dict[int, list[int]]:
    users = set(int(u) for u in users)
    positives = train_df.loc[
        train_df["user_idx"].isin(users) & (train_df["rating"] >= 7),
        ["user_idx", "anime_id"],
    ].copy()
    positives["external_token"] = positives["anime_id"].map(external_smap)
    positives = positives.dropna(subset=["external_token"])
    result: dict[int, list[int]] = {}
    for uid, group in positives.groupby("user_idx", sort=False):
        tokens = group["external_token"].astype(int).tolist()
        tokens = tokens[-(max_len - 1):] + [mask_token]
        result[int(uid)] = [0] * (max_len - len(tokens)) + tokens
    return result


def score_candidate_frame(
    model: ExternalBERTModel,
    candidates: pd.DataFrame,
    user_sequences: dict[int, list[int]],
    external_token_by_anime_idx: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    scores = np.full(len(candidates), -1e9, dtype=np.float32)
    grouped = candidates.groupby("user_idx").indices
    users = [int(u) for u in grouped if int(u) in user_sequences]
    with torch.no_grad():
        for start in range(0, len(users), batch_size):
            batch_users = users[start : start + batch_size]
            seq = torch.tensor(
                [user_sequences[u] for u in batch_users],
                dtype=torch.long,
                device=device,
            )
            logits = model.score_last(seq).detach().cpu().numpy()
            for row_idx, uid in enumerate(batch_users):
                indices = grouped[uid]
                anime_idx = candidates.iloc[indices]["anime_idx"].to_numpy(dtype=np.int64)
                ext_tokens = external_token_by_anime_idx[anime_idx]
                valid = ext_tokens > 0
                if np.any(valid):
                    scores[np.asarray(indices)[valid]] = logits[row_idx, ext_tokens[valid]]
    return scores


def evaluate_full_catalog(
    model: ExternalBERTModel,
    final_holdout: pd.DataFrame,
    seen_by_user: dict[int, set[int]],
    user_sequences: dict[int, list[int]],
    external_token_by_anime_idx: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> pd.DataFrame:
    users = [
        int(u)
        for u in final_holdout["user_idx"].drop_duplicates()
        if int(u) in user_sequences
    ]
    positives_by_user = final_holdout.groupby("user_idx")["anime_idx"].apply(
        lambda s: set(s.astype(int))
    )
    rows = []
    catalog_idx = np.arange(len(external_token_by_anime_idx), dtype=np.int64)
    catalog_tokens = external_token_by_anime_idx[catalog_idx]
    with torch.no_grad():
        for start in range(0, len(users), batch_size):
            batch_users = users[start : start + batch_size]
            seq = torch.tensor(
                [user_sequences[u] for u in batch_users],
                dtype=torch.long,
                device=device,
            )
            logits = model.score_last(seq).detach().cpu().numpy()
            for row_idx, uid in enumerate(batch_users):
                scores = logits[row_idx, catalog_tokens].astype(np.float32, copy=True)
                seen = seen_by_user.get(uid)
                if seen:
                    seen_arr = np.array(list(seen), dtype=np.int64)
                    scores[seen_arr] = -1e9
                ranked_anime = np.argsort(scores)[::-1]
                positives = positives_by_user.get(uid, set())
                relevances = np.array([1.0 if int(i) in positives else 0.0 for i in ranked_anime])
                for k in [5, 10, 20]:
                    rows.extend([
                        {"metric": "ndcg", "k": k, "value": ndcg_at_k(relevances, k)},
                        {"metric": "map", "k": k, "value": ap_at_k(relevances, k)},
                        {"metric": "hitrate", "k": k, "value": hitrate_at_k(relevances, k)},
                        {"metric": "mrr", "k": k, "value": mrr_at_k(relevances, k)},
                    ])
    return pd.DataFrame(rows).groupby(["metric", "k"])["value"].mean().reset_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--processed-dir", default=None)
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--external-dir", default="artifacts/external_animerecbert")
    parser.add_argument("--ranker-users", type=int, default=6000)
    parser.add_argument("--top-k-per-model", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output-dir", default="artifacts/external_animerecbert/eval")
    parser.add_argument("--train-ranker-with-external", action="store_true")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seed = int(cfg.get("seed", 42))
    processed_dir = Path(args.processed_dir or cfg["data"]["processed_dir"])
    artifacts_dir = Path(args.artifacts_dir)
    external_dir = Path(args.external_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")
    anime_meta = pd.read_parquet(processed_dir / "anime_meta.parquet")
    with (external_dir / "dataset.pkl").open("rb") as f:
        external_dataset = pickle.load(f)
    external_smap = {int(k): int(v) for k, v in external_dataset["smap"].items()}

    external_token_by_anime_idx = np.zeros(len(anime_meta), dtype=np.int64)
    for row in anime_meta[["anime_idx", "anime_id"]].itertuples(index=False):
        external_token_by_anime_idx[int(row.anime_idx)] = external_smap[int(row.anime_id)]

    rng = np.random.default_rng(seed)
    test_users = test_df["user_idx"].drop_duplicates().to_numpy()
    if len(test_users) > args.ranker_users:
        sampled_users = set(rng.choice(test_users, size=args.ranker_users, replace=False).tolist())
        test_df = test_df.loc[test_df["user_idx"].isin(sampled_users)].copy()

    ranker_holdout, final_holdout = split_holdout_for_ranker(test_df, seed=seed)
    seen_by_user = {
        int(uid): set(group["anime_idx"].astype(int).tolist())
        for uid, group in train_df.groupby("user_idx")
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, state = load_external_model(external_dir / "pretrained_bert.pth", device=device)
    mask_token = state["bert.embedding.token.weight"].shape[0] - 1
    sequence_users = final_holdout["user_idx"].drop_duplicates()
    if args.train_ranker_with_external:
        sequence_users = pd.concat([
            ranker_holdout["user_idx"],
            final_holdout["user_idx"],
        ]).drop_duplicates()
    user_sequences = make_user_sequences(
        train_df=train_df,
        users=sequence_users,
        external_smap=external_smap,
        max_len=128,
        mask_token=mask_token,
    )
    print(
        f"external catalog coverage={np.mean(external_token_by_anime_idx > 0):.4f}, "
        f"eval users={len(user_sequences):,}, device={device}"
    )

    retrieval_models = load_retrieval_models(artifacts_dir)
    generator = CandidateGenerator(retrieval_models)
    ranker_candidates = None
    if args.train_ranker_with_external:
        ranker_candidates = build_candidate_frame(
            ranker_holdout,
            generator,
            seen_by_user,
            top_k_per_model=args.top_k_per_model,
            force_add_positives=True,
        )
    final_candidates = build_candidate_frame(
        final_holdout,
        generator,
        seen_by_user,
        top_k_per_model=args.top_k_per_model,
        force_add_positives=False,
    )
    final_candidates["external_animerecbert_score"] = score_candidate_frame(
        model,
        final_candidates,
        user_sequences,
        external_token_by_anime_idx,
        device,
        batch_size=args.batch_size,
    )
    candidate_metrics = evaluate_ranking(
        final_candidates,
        "external_animerecbert_score",
        top_k_values=[5, 10, 20],
    )
    candidate_metrics.to_csv(output_dir / "candidate_metrics.csv", index=False)
    final_candidates[["user_idx", "anime_idx", "label", "external_animerecbert_score"]].to_parquet(
        output_dir / "candidate_scores.parquet",
        index=False,
    )

    full_metrics = evaluate_full_catalog(
        model,
        final_holdout,
        seen_by_user,
        user_sequences,
        external_token_by_anime_idx,
        device,
        batch_size=args.batch_size,
    )
    full_metrics.to_csv(output_dir / "full_catalog_metrics.csv", index=False)

    existing = pd.read_csv(artifacts_dir / "ranker_ablation.csv")
    existing_results = {
        col: existing[["metric", "k", col]].rename(columns={col: "mean_value"})
        for col in existing.columns
        if col not in {"metric", "k"}
    }
    existing_results["external_animerecbert_candidates"] = candidate_metrics.rename(
        columns={"value": "mean_value"}
    )
    comparison = compare_models(existing_results)
    comparison.to_csv(output_dir / "comparison_with_ranker_ablation.csv", index=False)

    if args.train_ranker_with_external and ranker_candidates is not None:
        print("scoring ranker candidates with external AnimeRecBERT")
        ranker_candidates["external_animerecbert_score"] = score_candidate_frame(
            model,
            ranker_candidates,
            user_sequences,
            external_token_by_anime_idx,
            device,
            batch_size=args.batch_size,
        )
        ranker_scores = generator.score_candidates(ranker_candidates)
        final_scores = generator.score_candidates(final_candidates)
        ranker_scores["external_animerecbert_score"] = ranker_candidates[
            "external_animerecbert_score"
        ].to_numpy(dtype=np.float32)
        final_scores["external_animerecbert_score"] = final_candidates[
            "external_animerecbert_score"
        ].to_numpy(dtype=np.float32)
        anime_meta = pd.read_parquet(processed_dir / "anime_meta.parquet")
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
        final_features["catboost_with_external_animerecbert"] = ranker.predict(final_features)
        external_ranker_metrics = evaluate_ranking(
            final_features,
            "catboost_with_external_animerecbert",
            top_k_values=[5, 10, 20],
        )
        importance = ranker.get_feature_importance()
        external_ranker_metrics.to_csv(output_dir / "ranker_with_external_metrics.csv", index=False)
        importance.to_csv(output_dir / "ranker_with_external_feature_importance.csv", index=False)
        ranker.save(str(output_dir / "ranker_with_external"))
        print("ranker with external AnimeRecBERT metrics")
        print(external_ranker_metrics.to_string(index=False))
        print("ranker with external AnimeRecBERT top importances")
        print(importance.head(20).to_string(index=False))

    print("candidate metrics")
    print(candidate_metrics.to_string(index=False))
    print("full catalog metrics")
    print(full_metrics.to_string(index=False))
    print("comparison")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
