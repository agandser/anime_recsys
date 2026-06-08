"""Library-backed candidate retrieval models.

The project-level policy is to prefer proven recommender libraries for retrieval
models and keep custom code focused on data splits, orchestration, evaluation,
and serving.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from loguru import logger
from scipy.sparse import csr_matrix, load_npz, save_npz

from src.models.als import ALSModel


class RetrievalModel(Protocol):
    """Minimal interface expected by the candidate generator."""

    name: str

    def recommend(
        self,
        user_idx: int,
        top_k: int = 100,
        exclude_items: set[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        ...

    def score_pairs(self, user_indices: np.ndarray, anime_indices: np.ndarray) -> np.ndarray:
        ...

    def save(self, path: str) -> None:
        ...


class PopularRetriever:
    """Popularity baseline used as a robust retrieval fallback."""

    name = "popular"

    def __init__(self) -> None:
        self.item_scores: np.ndarray | None = None

    def fit(self, train_df: pd.DataFrame, n_items: int) -> None:
        agg = train_df.groupby("anime_idx").agg(
            n_ratings=("rating", "count"),
            mean_rating=("rating", "mean"),
        )
        scores = np.zeros(n_items, dtype=np.float32)
        # A smoothed score is more stable than raw popularity or raw rating alone.
        score_values = np.log1p(agg["n_ratings"].values) * agg["mean_rating"].values
        scores[agg.index.astype(int).to_numpy()] = score_values.astype(np.float32)
        self.item_scores = scores
        logger.info("Fitted PopularRetriever")

    def recommend(
        self,
        user_idx: int,
        top_k: int = 100,
        exclude_items: set[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.item_scores is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        scores = self.item_scores.copy()
        if exclude_items:
            scores[list(exclude_items)] = -np.inf
        top_indices = np.argsort(scores)[::-1][:top_k]
        return top_indices, scores[top_indices]

    def score_pairs(self, user_indices: np.ndarray, anime_indices: np.ndarray) -> np.ndarray:
        if self.item_scores is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        scores = np.zeros(len(anime_indices), dtype=np.float32)
        valid_mask = (anime_indices >= 0) & (anime_indices < len(self.item_scores))
        if np.any(valid_mask):
            scores[valid_mask] = self.item_scores[anime_indices[valid_mask]]
        return scores

    def save(self, path: str) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        with open(p / "popular.pkl", "wb") as f:
            pickle.dump({"item_scores": self.item_scores}, f)

    @classmethod
    def load(cls, path: str) -> PopularRetriever:
        with open(Path(path) / "popular.pkl", "rb") as f:
            data = pickle.load(f)
        model = cls()
        model.item_scores = data["item_scores"]
        return model


class ImplicitALSRetriever:
    """Adapter over the project's `implicit` ALS wrapper."""

    name = "als"

    def __init__(self, model: ALSModel | None = None) -> None:
        self.model = model or ALSModel()

    def fit(self, interaction_matrix: csr_matrix) -> None:
        self.model.fit(interaction_matrix)

    def recommend(
        self,
        user_idx: int,
        top_k: int = 100,
        exclude_items: set[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        ids, scores = self.model.recommend(user_idx, top_k=top_k, filter_already_liked=True)
        if exclude_items:
            keep = [i for i, item_id in enumerate(ids) if int(item_id) not in exclude_items]
            ids = ids[keep]
            scores = scores[keep]
        return ids, scores

    def score_pairs(self, user_indices: np.ndarray, anime_indices: np.ndarray) -> np.ndarray:
        return self.model.score_pairs(user_indices, anime_indices)

    def get_item_embedding(self, item_idx: int) -> np.ndarray:
        return self.model.get_item_embedding(item_idx)

    def save(self, path: str) -> None:
        self.model.save(path)

    @classmethod
    def load(cls, path: str) -> ImplicitALSRetriever:
        return cls(model=ALSModel.load(path))


class NeuralEmbeddingRetriever:
    """Dot-product retriever over embeddings exported from a library model.

    Training stays inside libraries such as RecBole. This adapter is deliberately
    small: it only loads dense user/item vectors and exposes the same retrieval
    interface as ALS and Popular.
    """

    def __init__(
        self,
        name: str,
        user_embeddings: np.ndarray,
        item_embeddings: np.ndarray,
    ) -> None:
        self.name = name
        self.user_embeddings = user_embeddings.astype(np.float32)
        self.item_embeddings = item_embeddings.astype(np.float32)

    def recommend(
        self,
        user_idx: int,
        top_k: int = 100,
        exclude_items: set[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if user_idx < 0 or user_idx >= self.user_embeddings.shape[0]:
            raise IndexError(f"user_idx {user_idx} is outside neural embedding table")

        scores = self.item_embeddings @ self.user_embeddings[user_idx]
        if exclude_items:
            valid_excludes = [i for i in exclude_items if 0 <= i < len(scores)]
            scores[valid_excludes] = -np.inf
        top_indices = np.argsort(scores)[::-1][:top_k]
        return top_indices, scores[top_indices]

    def score_pairs(self, user_indices: np.ndarray, anime_indices: np.ndarray) -> np.ndarray:
        scores = np.zeros(len(user_indices), dtype=np.float32)
        valid_mask = (
            (user_indices >= 0)
            & (user_indices < self.user_embeddings.shape[0])
            & (anime_indices >= 0)
            & (anime_indices < self.item_embeddings.shape[0])
        )
        if np.any(valid_mask):
            scores[valid_mask] = np.sum(
                self.user_embeddings[user_indices[valid_mask]]
                * self.item_embeddings[anime_indices[valid_mask]],
                axis=1,
            )
        return scores

    def save(self, path: str) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p / "embeddings.npz",
            name=np.array(self.name),
            user_embeddings=self.user_embeddings,
            item_embeddings=self.item_embeddings,
        )

    @classmethod
    def load(cls, path: str, name: str | None = None) -> NeuralEmbeddingRetriever:
        data = np.load(Path(path) / "embeddings.npz", allow_pickle=True)
        saved_name = str(data["name"]) if "name" in data else Path(path).name
        return cls(
            name=name or saved_name,
            user_embeddings=data["user_embeddings"],
            item_embeddings=data["item_embeddings"],
        )


class ItemSimilarityRetriever:
    """Item-item similarity retriever exported from models such as RecBole EASE."""

    def __init__(
        self,
        name: str,
        interaction_matrix: csr_matrix,
        item_similarity: np.ndarray,
    ) -> None:
        self.name = name
        self.interaction_matrix = interaction_matrix.tocsr().astype(np.float32)
        self.item_similarity = item_similarity.astype(np.float32)

    def recommend(
        self,
        user_idx: int,
        top_k: int = 100,
        exclude_items: set[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        scores = np.asarray(
            self.interaction_matrix[user_idx, :] @ self.item_similarity
        ).ravel()
        if exclude_items:
            valid_excludes = [i for i in exclude_items if 0 <= i < len(scores)]
            scores[valid_excludes] = -np.inf
        top_indices = np.argsort(scores)[::-1][:top_k]
        return top_indices, scores[top_indices]

    def score_pairs(self, user_indices: np.ndarray, anime_indices: np.ndarray) -> np.ndarray:
        scores = np.zeros(len(user_indices), dtype=np.float32)
        for idx, (user_idx, anime_idx) in enumerate(zip(user_indices, anime_indices, strict=False)):
            if (
                int(user_idx) < 0
                or int(user_idx) >= self.interaction_matrix.shape[0]
                or int(anime_idx) < 0
                or int(anime_idx) >= self.item_similarity.shape[1]
            ):
                continue
            user_vector = self.interaction_matrix[int(user_idx), :]
            scores[idx] = user_vector.dot(self.item_similarity[:, int(anime_idx)]).item()
        return scores

    def save(self, path: str) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p / "item_similarity.npz",
            name=np.array(self.name),
            item_similarity=self.item_similarity,
        )
        save_npz(p / "interaction_matrix.npz", self.interaction_matrix)

    @classmethod
    def load(cls, path: str, name: str | None = None) -> ItemSimilarityRetriever:
        p = Path(path)
        data = np.load(p / "item_similarity.npz", allow_pickle=True)
        saved_name = str(data["name"]) if "name" in data else p.name
        return cls(
            name=name or saved_name,
            interaction_matrix=load_npz(p / "interaction_matrix.npz"),
            item_similarity=data["item_similarity"],
        )


class PrecomputedScoreRetriever:
    """Retriever backed by sparse per-user scores exported from a library model.

    Models such as MultiVAE and BERT4Rec do not naturally expose one static user
    embedding for serving. We keep them usable in the demo/inference pipeline by exporting their
    full-sort top-K scores into a sparse matrix.
    """

    def __init__(self, name: str, score_matrix: csr_matrix) -> None:
        self.name = name
        self.score_matrix = score_matrix.tocsr().astype(np.float32)

    def recommend(
        self,
        user_idx: int,
        top_k: int = 100,
        exclude_items: set[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        row = self.score_matrix.getrow(user_idx)
        item_ids = row.indices
        scores = row.data
        if exclude_items:
            keep = np.array([int(i) not in exclude_items for i in item_ids], dtype=bool)
            item_ids = item_ids[keep]
            scores = scores[keep]
        if len(item_ids) == 0:
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

        order = np.argsort(scores)[::-1][:top_k]
        return item_ids[order].astype(np.int32), scores[order].astype(np.float32)

    def score_pairs(self, user_indices: np.ndarray, anime_indices: np.ndarray) -> np.ndarray:
        scores = np.zeros(len(user_indices), dtype=np.float32)
        valid_mask = (
            (user_indices >= 0)
            & (user_indices < self.score_matrix.shape[0])
            & (anime_indices >= 0)
            & (anime_indices < self.score_matrix.shape[1])
        )
        if np.any(valid_mask):
            scores[valid_mask] = np.asarray(
                self.score_matrix[user_indices[valid_mask], anime_indices[valid_mask]]
            ).ravel().astype(np.float32)
        return scores

    def save(self, path: str) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        with open(p / "metadata.pkl", "wb") as f:
            pickle.dump({"name": self.name}, f)
        save_npz(p / "score_matrix.npz", self.score_matrix)

    @classmethod
    def load(cls, path: str, name: str | None = None) -> PrecomputedScoreRetriever:
        p = Path(path)
        saved_name = p.name
        metadata_path = p / "metadata.pkl"
        if metadata_path.exists():
            with open(metadata_path, "rb") as f:
                saved_name = pickle.load(f).get("name", saved_name)
        else:
            metadata_npz_path = p / "metadata.npz"
            if metadata_npz_path.exists():
                data = np.load(metadata_npz_path, allow_pickle=False)
                saved_name = str(data["name"]) if "name" in data else saved_name
        return cls(name=name or saved_name, score_matrix=load_npz(p / "score_matrix.npz"))


class OnlineMultiVAERetriever:
    """NumPy inference wrapper for a RecBole MultiVAE export.

    This is used for anonymous/profile-from-prompt serving. It avoids borrowing a
    nearest dataset user while also avoiding a torch/recbole dependency in the
    runtime API image.
    """

    name = "multivae"

    def __init__(
        self,
        encoder_weights: list[np.ndarray],
        encoder_biases: list[np.ndarray],
        decoder_weights: list[np.ndarray],
        decoder_biases: list[np.ndarray],
        project_to_rec_item: np.ndarray,
        rec_to_project_item: np.ndarray,
    ) -> None:
        self.encoder_weights = [w.astype(np.float32) for w in encoder_weights]
        self.encoder_biases = [b.astype(np.float32) for b in encoder_biases]
        self.decoder_weights = [w.astype(np.float32) for w in decoder_weights]
        self.decoder_biases = [b.astype(np.float32) for b in decoder_biases]
        self.project_to_rec_item = project_to_rec_item.astype(np.int32)
        self.rec_to_project_item = rec_to_project_item.astype(np.int32)
        self.n_project_items = len(project_to_rec_item)
        self.n_rec_items = len(rec_to_project_item)

    def score_profile(
        self,
        profile_items: np.ndarray,
        profile_weights: np.ndarray,
        rated_set: set[int] | None = None,
    ) -> np.ndarray:
        rec_vector = np.zeros(self.n_rec_items, dtype=np.float32)
        for project_item, weight in zip(profile_items, profile_weights, strict=False):
            if 0 <= int(project_item) < len(self.project_to_rec_item):
                rec_item = int(self.project_to_rec_item[int(project_item)])
                if rec_item >= 0:
                    rec_vector[rec_item] = float(weight)

        norm = np.linalg.norm(rec_vector)
        if norm > 0:
            rec_vector = rec_vector / norm

        hidden = rec_vector
        for layer_idx, (weight, bias) in enumerate(
            zip(self.encoder_weights, self.encoder_biases, strict=False)
        ):
            hidden = hidden @ weight.T + bias
            if layer_idx != len(self.encoder_weights) - 1:
                hidden = np.tanh(hidden)

        latent_dim = hidden.shape[0]
        hidden = hidden[: latent_dim // 2]

        for layer_idx, (weight, bias) in enumerate(
            zip(self.decoder_weights, self.decoder_biases, strict=False)
        ):
            hidden = hidden @ weight.T + bias
            if layer_idx != len(self.decoder_weights) - 1:
                hidden = np.tanh(hidden)

        scores = np.full(self.n_project_items, -np.inf, dtype=np.float32)
        valid_rec_items = np.flatnonzero(self.rec_to_project_item >= 0)
        project_items = self.rec_to_project_item[valid_rec_items]
        scores[project_items] = hidden[valid_rec_items].astype(np.float32)
        if rated_set:
            valid_seen = [item_idx for item_idx in rated_set if 0 <= item_idx < len(scores)]
            scores[valid_seen] = -np.inf
        return scores

    def save(self, path: str) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "project_to_rec_item": self.project_to_rec_item,
            "rec_to_project_item": self.rec_to_project_item,
            "n_encoder_layers": np.array(len(self.encoder_weights), dtype=np.int32),
            "n_decoder_layers": np.array(len(self.decoder_weights), dtype=np.int32),
        }
        for idx, (weight, bias) in enumerate(
            zip(self.encoder_weights, self.encoder_biases, strict=False)
        ):
            payload[f"encoder_weight_{idx}"] = weight
            payload[f"encoder_bias_{idx}"] = bias
        for idx, (weight, bias) in enumerate(
            zip(self.decoder_weights, self.decoder_biases, strict=False)
        ):
            payload[f"decoder_weight_{idx}"] = weight
            payload[f"decoder_bias_{idx}"] = bias
        np.savez_compressed(p / "online_multivae.npz", **payload)

    @classmethod
    def load(cls, path: str) -> OnlineMultiVAERetriever:
        data = np.load(Path(path) / "online_multivae.npz")
        n_encoder_layers = int(data["n_encoder_layers"])
        n_decoder_layers = int(data["n_decoder_layers"])
        return cls(
            encoder_weights=[data[f"encoder_weight_{idx}"] for idx in range(n_encoder_layers)],
            encoder_biases=[data[f"encoder_bias_{idx}"] for idx in range(n_encoder_layers)],
            decoder_weights=[data[f"decoder_weight_{idx}"] for idx in range(n_decoder_layers)],
            decoder_biases=[data[f"decoder_bias_{idx}"] for idx in range(n_decoder_layers)],
            project_to_rec_item=data["project_to_rec_item"],
            rec_to_project_item=data["rec_to_project_item"],
        )


class OnlineBERT4RecRetriever:
    """Anonymous-profile scorer exported from a trained RecBole BERT4Rec checkpoint.

    The online profile is converted into the same masked-sequence inference
    shape that RecBole uses in ``full_sort_predict``. This keeps the demo API
    light by running the exported transformer in NumPy instead of importing
    RecBole/Torch at serving time.
    """

    name = "bert4rec"

    def __init__(
        self,
        item_embeddings: np.ndarray,
        output_bias: np.ndarray,
        output_ffn_weight: np.ndarray,
        output_ffn_bias: np.ndarray,
        output_ln_weight: np.ndarray,
        output_ln_bias: np.ndarray,
        project_to_rec_item: np.ndarray,
        rec_to_project_item: np.ndarray,
        position_embeddings: np.ndarray | None = None,
        input_ln_weight: np.ndarray | None = None,
        input_ln_bias: np.ndarray | None = None,
        transformer_layers: list[dict[str, np.ndarray]] | None = None,
    ) -> None:
        self.item_embeddings = item_embeddings.astype(np.float32)
        self.output_bias = output_bias.astype(np.float32)
        self.output_ffn_weight = output_ffn_weight.astype(np.float32)
        self.output_ffn_bias = output_ffn_bias.astype(np.float32)
        self.output_ln_weight = output_ln_weight.astype(np.float32)
        self.output_ln_bias = output_ln_bias.astype(np.float32)
        self.project_to_rec_item = project_to_rec_item.astype(np.int32)
        self.rec_to_project_item = rec_to_project_item.astype(np.int32)
        self.n_project_items = len(project_to_rec_item)
        self.position_embeddings = (
            position_embeddings.astype(np.float32) if position_embeddings is not None else None
        )
        self.input_ln_weight = input_ln_weight.astype(np.float32) if input_ln_weight is not None else None
        self.input_ln_bias = input_ln_bias.astype(np.float32) if input_ln_bias is not None else None
        self.transformer_layers = transformer_layers or []
        self.max_seq_length = (
            int(self.position_embeddings.shape[0]) if self.position_embeddings is not None else 50
        )
        self.mask_token = len(self.output_bias)
        self.n_heads = self._infer_n_heads()

    @property
    def uses_transformer_forward(self) -> bool:
        return bool(self.transformer_layers) and self.position_embeddings is not None

    def score_profile(
        self,
        profile_items: np.ndarray,
        profile_weights: np.ndarray,
        rated_set: set[int] | None = None,
    ) -> np.ndarray:
        rec_items = []
        weights = []
        for project_item, weight in zip(profile_items, profile_weights, strict=False):
            if 0 <= int(project_item) < len(self.project_to_rec_item):
                rec_item = int(self.project_to_rec_item[int(project_item)])
                if 0 <= rec_item < len(self.item_embeddings):
                    rec_items.append(rec_item)
                    weights.append(float(weight))

        if not rec_items:
            return np.zeros(self.n_project_items, dtype=np.float32)

        scores = np.full(self.n_project_items, -np.inf, dtype=np.float32)
        if self.uses_transformer_forward:
            raw_scores = self._score_sequence(np.array(rec_items, dtype=np.int32))
            valid_rec_items = np.flatnonzero(self.rec_to_project_item >= 0)
            project_items = self.rec_to_project_item[valid_rec_items]
            valid_rec_items = valid_rec_items[valid_rec_items < len(raw_scores)]
            project_items = self.rec_to_project_item[valid_rec_items]
            scores[project_items] = raw_scores[valid_rec_items].astype(np.float32)
            if rated_set:
                valid_seen = [item_idx for item_idx in rated_set if 0 <= item_idx < len(scores)]
                scores[valid_seen] = -np.inf
            return scores

        weight_array = np.array(weights, dtype=np.float32)
        weight_norm = float(np.sum(np.abs(weight_array)))
        if weight_norm <= 1e-8:
            return scores
        profile_vector = (
            self.item_embeddings[np.array(rec_items, dtype=np.int32)] * weight_array[:, None]
        ).sum(axis=0) / weight_norm
        profile_vector = profile_vector.astype(np.float32)
        profile_vector = profile_vector @ self.output_ffn_weight.T + self.output_ffn_bias
        profile_vector = _gelu(profile_vector)
        profile_vector = _layer_norm(profile_vector, self.output_ln_weight, self.output_ln_bias)

        raw_scores = self.item_embeddings @ profile_vector
        valid_len = min(len(raw_scores), len(self.output_bias))
        raw_scores[:valid_len] += self.output_bias[:valid_len]

        valid_rec_items = np.flatnonzero(self.rec_to_project_item >= 0)
        project_items = self.rec_to_project_item[valid_rec_items]
        scores[project_items] = raw_scores[valid_rec_items].astype(np.float32)
        if rated_set:
            valid_seen = [item_idx for item_idx in rated_set if 0 <= item_idx < len(scores)]
            scores[valid_seen] = -np.inf
        return scores

    def _score_sequence(self, rec_items: np.ndarray) -> np.ndarray:
        seq = rec_items[-self.max_seq_length :].astype(np.int64)
        seq_len = int(len(seq))
        item_seq = np.zeros(self.max_seq_length, dtype=np.int64)
        item_seq[:seq_len] = seq

        reconstructed = np.concatenate([item_seq, np.zeros(1, dtype=np.int64)])
        reconstructed[seq_len] = self.mask_token
        reconstructed = reconstructed[1:]
        gather_index = max(seq_len - 1, 0)

        hidden = self.item_embeddings[reconstructed]
        hidden = hidden + self.position_embeddings[np.arange(self.max_seq_length)]
        hidden = _layer_norm(hidden, self.input_ln_weight, self.input_ln_bias)

        attention_mask = np.where(reconstructed != 0, 0.0, -10000.0).astype(np.float32)
        attention_mask = attention_mask[None, None, :]
        for layer in self.transformer_layers:
            hidden = self._attention_block(hidden, attention_mask, layer)
            hidden = self._feed_forward_block(hidden, layer)

        profile_vector = hidden[gather_index]
        profile_vector = profile_vector @ self.output_ffn_weight.T + self.output_ffn_bias
        profile_vector = _gelu(profile_vector)
        profile_vector = _layer_norm(profile_vector, self.output_ln_weight, self.output_ln_bias)
        return (
            profile_vector @ self.item_embeddings[: len(self.output_bias)].T + self.output_bias
        ).astype(np.float32)

    def _attention_block(
        self,
        hidden: np.ndarray,
        attention_mask: np.ndarray,
        layer: dict[str, np.ndarray],
    ) -> np.ndarray:
        query = hidden @ layer["attention_query_weight"].T + layer["attention_query_bias"]
        key = hidden @ layer["attention_key_weight"].T + layer["attention_key_bias"]
        value = hidden @ layer["attention_value_weight"].T + layer["attention_value_bias"]

        seq_len, hidden_size = query.shape
        head_dim = hidden_size // self.n_heads
        query = query.reshape(seq_len, self.n_heads, head_dim).transpose(1, 0, 2)
        key = key.reshape(seq_len, self.n_heads, head_dim).transpose(1, 2, 0)
        value = value.reshape(seq_len, self.n_heads, head_dim).transpose(1, 0, 2)

        attention = (query @ key) / np.sqrt(float(head_dim))
        attention = _softmax(attention + attention_mask, axis=-1)
        context = attention @ value
        context = context.transpose(1, 0, 2).reshape(seq_len, hidden_size)
        projected = context @ layer["attention_dense_weight"].T + layer["attention_dense_bias"]
        return _layer_norm(
            projected + hidden,
            layer["attention_ln_weight"],
            layer["attention_ln_bias"],
        )

    def _feed_forward_block(
        self,
        hidden: np.ndarray,
        layer: dict[str, np.ndarray],
    ) -> np.ndarray:
        ff = hidden @ layer["ffn_dense_1_weight"].T + layer["ffn_dense_1_bias"]
        ff = _gelu(ff)
        ff = ff @ layer["ffn_dense_2_weight"].T + layer["ffn_dense_2_bias"]
        return _layer_norm(ff + hidden, layer["ffn_ln_weight"], layer["ffn_ln_bias"])

    def _infer_n_heads(self) -> int:
        hidden_size = int(self.item_embeddings.shape[1])
        for candidate in (8, 4, 2, 1):
            if hidden_size % candidate == 0:
                return candidate
        return 1

    def save(self, path: str) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "item_embeddings": self.item_embeddings,
            "output_bias": self.output_bias,
            "output_ffn_weight": self.output_ffn_weight,
            "output_ffn_bias": self.output_ffn_bias,
            "output_ln_weight": self.output_ln_weight,
            "output_ln_bias": self.output_ln_bias,
            "project_to_rec_item": self.project_to_rec_item,
            "rec_to_project_item": self.rec_to_project_item,
            "n_layers": np.array(len(self.transformer_layers), dtype=np.int32),
            "n_heads": np.array(self.n_heads, dtype=np.int32),
        }
        if self.position_embeddings is not None:
            payload["position_embeddings"] = self.position_embeddings
        if self.input_ln_weight is not None:
            payload["input_ln_weight"] = self.input_ln_weight
        if self.input_ln_bias is not None:
            payload["input_ln_bias"] = self.input_ln_bias
        for layer_idx, layer in enumerate(self.transformer_layers):
            for name, value in layer.items():
                payload[f"layer_{layer_idx}_{name}"] = value
        np.savez_compressed(p / "online_bert4rec.npz", **payload)

    @classmethod
    def load(cls, path: str) -> OnlineBERT4RecRetriever:
        data = np.load(Path(path) / "online_bert4rec.npz")
        transformer_layers = []
        n_layers = int(data["n_layers"]) if "n_layers" in data else 0
        for layer_idx in range(n_layers):
            transformer_layers.append({
                key.removeprefix(f"layer_{layer_idx}_"): data[key]
                for key in data.files
                if key.startswith(f"layer_{layer_idx}_")
            })
        instance = cls(
            item_embeddings=data["item_embeddings"],
            output_bias=data["output_bias"],
            output_ffn_weight=data["output_ffn_weight"],
            output_ffn_bias=data["output_ffn_bias"],
            output_ln_weight=data["output_ln_weight"],
            output_ln_bias=data["output_ln_bias"],
            project_to_rec_item=data["project_to_rec_item"],
            rec_to_project_item=data["rec_to_project_item"],
            position_embeddings=data["position_embeddings"] if "position_embeddings" in data else None,
            input_ln_weight=data["input_ln_weight"] if "input_ln_weight" in data else None,
            input_ln_bias=data["input_ln_bias"] if "input_ln_bias" in data else None,
            transformer_layers=transformer_layers,
        )
        if "n_heads" in data:
            instance.n_heads = int(data["n_heads"])
        return instance


def _gelu(x: np.ndarray) -> np.ndarray:
    return (0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))).astype(
        np.float32
    )


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x)
    return (exp_x / np.sum(exp_x, axis=axis, keepdims=True)).astype(np.float32)


def _layer_norm(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    variance = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(variance + eps) * weight + bias).astype(np.float32)


class CandidateGenerator:
    """Combines candidates from multiple retrieval models."""

    def __init__(self, models: list[RetrievalModel]) -> None:
        if not models:
            raise ValueError("CandidateGenerator needs at least one retrieval model")
        self.models = models

    @property
    def model_names(self) -> list[str]:
        return [m.name for m in self.models]

    def recommend(
        self,
        user_idx: int,
        top_k_per_model: int = 100,
        exclude_items: set[int] | None = None,
    ) -> pd.DataFrame:
        candidates: set[int] = set()
        for model in self.models:
            ids, _ = model.recommend(user_idx, top_k=top_k_per_model, exclude_items=exclude_items)
            candidates.update(int(i) for i in ids)

        if exclude_items:
            candidates -= exclude_items

        return pd.DataFrame(
            {
                "user_idx": [user_idx] * len(candidates),
                "anime_idx": sorted(candidates),
            }
        )

    def score_candidates(self, candidates_df: pd.DataFrame) -> dict[str, np.ndarray]:
        user_indices = candidates_df["user_idx"].to_numpy(dtype=np.int64)
        anime_indices = candidates_df["anime_idx"].to_numpy(dtype=np.int64)
        return {
            f"{model.name}_score": model.score_pairs(user_indices, anime_indices)
            for model in self.models
        }
