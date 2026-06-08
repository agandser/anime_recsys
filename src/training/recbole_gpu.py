"""RecBole training helpers for GPU retrieval models.

The helpers keep the training script readable while the actual recommender
models remain RecBole implementations: EASE, MultiVAE, and BERT4Rec.
"""

from __future__ import annotations

import pickle
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.retrieval import OnlineMultiVAERetriever, PrecomputedScoreRetriever


def patch_recbole_compat() -> None:
    """Patch small version mismatches between RecBole 1.2, SciPy and PyTorch 2.6+."""
    import packaging
    import pkg_resources
    import torch

    # RecBole's quick_start imports ray, and ray still expects this old alias.
    pkg_resources.packaging = packaging

    # RecBole checkpoints are trusted local files produced by this notebook.
    if not getattr(torch.load, "_recbole_compat", False):
        real_load = torch.load

        def torch_load_compat(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return real_load(*args, **kwargs)

        torch_load_compat._recbole_compat = True
        torch.load = torch_load_compat


def write_ease_atomic(
    train_df: pd.DataFrame,
    dataset_root: str | Path,
    rating_threshold: float = 7.0,
) -> Path:
    """Write positive interactions for RecBole EASE."""
    root = Path(dataset_root)
    dataset_dir = root / "anime_ease"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    positives = train_df.loc[
        train_df["rating"] >= rating_threshold,
        ["user_idx", "anime_idx", "rating"],
    ].rename(columns={"user_idx": "user_id", "anime_idx": "item_id"})
    positives.to_csv(
        dataset_dir / "anime_ease.inter",
        sep="\t",
        index=False,
        header=["user_id:token", "item_id:token", "rating:float"],
    )
    return dataset_dir


def write_multivae_atomic(
    train_df: pd.DataFrame,
    dataset_root: str | Path,
    rating_threshold: float = 7.0,
) -> Path:
    """Write positive interactions for RecBole MultiVAE."""
    root = Path(dataset_root)
    dataset_dir = root / "anime_multivae"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    positives = train_df.loc[
        train_df["rating"] >= rating_threshold,
        ["user_idx", "anime_idx", "rating"],
    ].rename(columns={"user_idx": "user_id", "anime_idx": "item_id"})
    positives.to_csv(
        dataset_dir / "anime_multivae.inter",
        sep="\t",
        index=False,
        header=["user_id:token", "item_id:token", "rating:float"],
    )
    return dataset_dir


def write_bert4rec_atomic(
    train_df: pd.DataFrame,
    dataset_root: str | Path,
    rating_threshold: float = 7.0,
    seed: int = 42,
) -> Path:
    """Write positive interactions for RecBole BERT4Rec.

    MRamazan/User-Animelist-Dataset has no timestamps. BERT4Rec is a
    bidirectional masked model, so the pseudo-order is only a deterministic
    way to satisfy RecBole's sequential atomic format.
    """
    root = Path(dataset_root)
    dataset_dir = root / "anime_bert4rec"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    positives = train_df.loc[train_df["rating"] >= rating_threshold].copy()
    rng = np.random.default_rng(seed)
    positives["_shuffle"] = rng.random(len(positives))
    positives = positives.sort_values(["user_idx", "_shuffle", "anime_idx"])
    positives["timestamp"] = positives.groupby("user_idx").cumcount().astype(float)

    bert_df = positives[["user_idx", "anime_idx", "rating", "timestamp"]].rename(
        columns={"user_idx": "user_id", "anime_idx": "item_id"}
    )
    bert_df.to_csv(
        dataset_dir / "anime_bert4rec.inter",
        sep="\t",
        index=False,
        header=["user_id:token", "item_id:token", "rating:float", "timestamp:float"],
    )
    return dataset_dir


def train_recbole_model(
    model_name: str,
    dataset_name: str,
    config_dict: dict[str, Any],
    callback_fn: Callable[[int, float], None] | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Train a RecBole model and return the fitted model, dataset and metrics."""
    patch_recbole_compat()

    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import get_model, get_trainer, init_seed

    argv = sys.argv
    sys.argv = [argv[0]]
    try:
        config = Config(model=model_name, dataset=dataset_name, config_dict=config_dict)
    finally:
        sys.argv = argv
    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])
    model = get_model(config["model"])(config, train_data._dataset).to(config["device"])
    if bool(config_dict.get("disable_position_embedding", False)) and hasattr(
        model, "position_embedding"
    ):
        model.position_embedding.weight.data.zero_()
        model.position_embedding.weight.requires_grad_(False)
    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)

    best_valid_score, best_valid_result = trainer.fit(
        train_data,
        valid_data,
        verbose=True,
        saved=True,
        show_progress=config["show_progress"],
        callback_fn=callback_fn,
    )
    test_result = trainer.evaluate(
        test_data,
        load_best_model=False,
        show_progress=config["show_progress"],
    )

    metrics = {
        "best_valid_score": best_valid_score,
        "best_valid_result": best_valid_result,
        "test_result": dict(test_result),
    }
    return model, dataset, metrics


def export_ease_similarity(
    model: Any,
    output_dir: str | Path,
    name: str = "ease",
    dataset: Any | None = None,
    n_users: int | None = None,
    n_items: int | None = None,
    train_df: pd.DataFrame | None = None,
    rating_threshold: float = 7.0,
) -> None:
    """Export RecBole EASE item-item similarity and training matrix."""
    from src.retrieval import ItemSimilarityRetriever

    item_similarity = np.asarray(model.item_similarity, dtype=np.float32)
    interaction_matrix = model.interaction_matrix
    if dataset is not None and n_users is not None and n_items is not None:
        item_token_map = dataset.field2token_id["item_id"]
        project_items = []
        rec_items = []
        for project_item_idx in range(n_items):
            rec_id = item_token_map.get(str(project_item_idx))
            if rec_id is not None and rec_id < item_similarity.shape[0]:
                project_items.append(project_item_idx)
                rec_items.append(rec_id)

        aligned_similarity = np.zeros((n_items, n_items), dtype=np.float32)
        aligned_similarity[np.ix_(project_items, project_items)] = item_similarity[
            np.ix_(rec_items, rec_items)
        ]
        item_similarity = aligned_similarity

        if train_df is not None:
            positives = train_df.loc[train_df["rating"] >= rating_threshold]
            interaction_matrix = csr_matrix(
                (
                    np.ones(len(positives), dtype=np.float32),
                    (
                        positives["user_idx"].astype(int),
                        positives["anime_idx"].astype(int),
                    ),
                ),
                shape=(n_users, n_items),
            )

    retriever = ItemSimilarityRetriever(
        name=name,
        interaction_matrix=interaction_matrix,
        item_similarity=item_similarity,
    )
    retriever.save(str(output_dir))


def export_full_sort_topk_retriever(
    model: Any,
    dataset: Any,
    n_users: int,
    n_items: int,
    output_dir: str | Path,
    name: str,
    top_k: int = 500,
    batch_size: int = 256,
    seen_df: pd.DataFrame | None = None,
) -> None:
    """Export RecBole full-sort scores into a sparse top-K retriever artifact."""
    import torch
    from recbole.data.interaction import Interaction

    device = next(model.parameters()).device
    model.eval()

    user_token_map = dataset.field2token_id["user_id"]
    item_token_map = dataset.field2token_id["item_id"]
    rec_item_to_project = np.full(dataset.item_num, -1, dtype=np.int32)
    for project_item_idx in range(n_items):
        rec_id = item_token_map.get(str(project_item_idx))
        if rec_id is not None and rec_id < len(rec_item_to_project):
            rec_item_to_project[rec_id] = project_item_idx

    seen_rec_items_by_user: dict[int, list[int]] = {}
    if seen_df is not None:
        for project_user, group in seen_df.groupby("user_idx"):
            rec_items = [
                item_token_map.get(str(int(project_item)))
                for project_item in group["anime_idx"].astype(int)
            ]
            seen_rec_items_by_user[int(project_user)] = [
                int(rec_item) for rec_item in rec_items if rec_item is not None
            ]

    invalid_rec_items = torch.as_tensor(
        np.flatnonzero(rec_item_to_project < 0),
        dtype=torch.long,
        device=device,
    )
    valid_top_k = min(top_k, int(np.sum(rec_item_to_project >= 0)))

    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []

    project_users = np.arange(n_users, dtype=np.int32)
    for start in range(0, n_users, batch_size):
        batch_project_users = project_users[start : start + batch_size]
        rec_users = [
            user_token_map.get(str(int(project_user)))
            for project_user in batch_project_users
        ]
        keep = np.array([rec_user is not None for rec_user in rec_users], dtype=bool)
        if not keep.any():
            continue

        kept_project_users = batch_project_users[keep]
        kept_rec_users = torch.as_tensor(
            [int(rec_user) for rec_user in np.array(rec_users, dtype=object)[keep]],
            dtype=torch.long,
            device=device,
        )

        with torch.no_grad():
            interaction = Interaction({"user_id": kept_rec_users})
            scores = model.full_sort_predict(interaction).view(len(kept_rec_users), -1)
            if len(invalid_rec_items) > 0:
                scores[:, invalid_rec_items] = -torch.inf
            for row_idx, project_user in enumerate(kept_project_users):
                seen_rec_items = seen_rec_items_by_user.get(int(project_user), [])
                if seen_rec_items:
                    scores[row_idx, torch.as_tensor(seen_rec_items, device=device)] = -torch.inf
            top_scores, top_rec_items = torch.topk(scores, k=valid_top_k, dim=1)

        top_scores_np = top_scores.detach().cpu().numpy()
        top_rec_items_np = top_rec_items.detach().cpu().numpy()
        for row_idx, project_user in enumerate(kept_project_users):
            project_items = rec_item_to_project[top_rec_items_np[row_idx]]
            valid = project_items >= 0
            rows.extend([int(project_user)] * int(valid.sum()))
            cols.extend(project_items[valid].astype(int).tolist())
            values.extend(top_scores_np[row_idx][valid].astype(float).tolist())

    score_matrix = csr_matrix((values, (rows, cols)), shape=(n_users, n_items), dtype=np.float32)
    PrecomputedScoreRetriever(name=name, score_matrix=score_matrix).save(str(output_dir))


def export_multivae_online_retriever(
    model: Any,
    dataset: Any,
    n_items: int,
    output_dir: str | Path,
) -> None:
    """Export RecBole MultiVAE weights for direct NumPy anonymous inference."""
    import torch.nn as nn

    item_token_map = dataset.field2token_id["item_id"]
    project_to_rec_item = np.full(n_items, -1, dtype=np.int32)
    rec_to_project_item = np.full(dataset.item_num, -1, dtype=np.int32)
    for project_item_idx in range(n_items):
        rec_id = item_token_map.get(str(project_item_idx))
        if rec_id is not None and rec_id < len(rec_to_project_item):
            project_to_rec_item[project_item_idx] = int(rec_id)
            rec_to_project_item[int(rec_id)] = project_item_idx

    def collect_linear_layers(module: Any) -> tuple[list[np.ndarray], list[np.ndarray]]:
        weights = []
        biases = []
        for layer in module:
            if isinstance(layer, nn.Linear):
                weights.append(layer.weight.detach().cpu().numpy().astype(np.float32))
                biases.append(layer.bias.detach().cpu().numpy().astype(np.float32))
        return weights, biases

    encoder_weights, encoder_biases = collect_linear_layers(model.encoder)
    decoder_weights, decoder_biases = collect_linear_layers(model.decoder)
    OnlineMultiVAERetriever(
        encoder_weights=encoder_weights,
        encoder_biases=encoder_biases,
        decoder_weights=decoder_weights,
        decoder_biases=decoder_biases,
        project_to_rec_item=project_to_rec_item,
        rec_to_project_item=rec_to_project_item,
    ).save(str(output_dir))


def export_bert4rec_topk_retriever(
    model: Any,
    dataset: Any,
    train_df: pd.DataFrame,
    n_users: int,
    n_items: int,
    output_dir: str | Path,
    top_k: int = 500,
    batch_size: int = 128,
    rating_threshold: float = 7.0,
    seed: int = 42,
) -> None:
    """Export BERT4Rec full-sort top-K scores into a sparse retriever artifact."""
    import torch
    from recbole.data.interaction import Interaction

    device = next(model.parameters()).device
    model.eval()

    item_token_map = dataset.field2token_id["item_id"]
    rec_item_to_project = np.full(dataset.item_num, -1, dtype=np.int32)
    for project_item_idx in range(n_items):
        rec_id = item_token_map.get(str(project_item_idx))
        if rec_id is not None and rec_id < len(rec_item_to_project):
            rec_item_to_project[rec_id] = project_item_idx

    seq_df = train_df.loc[train_df["rating"] >= rating_threshold].copy()
    rng = np.random.default_rng(seed)
    seq_df["_shuffle"] = rng.random(len(seq_df))
    seq_df = seq_df.sort_values(["user_idx", "_shuffle", "anime_idx"])

    max_len = int(model.max_seq_length)
    user_sequences: dict[int, list[int]] = {}
    seen_rec_items_by_user: dict[int, list[int]] = {}
    for project_user, group in seq_df.groupby("user_idx", sort=False):
        rec_items = [
            item_token_map.get(str(int(project_item)))
            for project_item in group["anime_idx"].astype(int)
        ]
        rec_items = [int(rec_item) for rec_item in rec_items if rec_item is not None]
        if rec_items:
            user_sequences[int(project_user)] = rec_items[-max_len:]
            seen_rec_items_by_user[int(project_user)] = rec_items

    invalid_rec_items = torch.as_tensor(
        np.flatnonzero(rec_item_to_project < 0),
        dtype=torch.long,
        device=device,
    )
    valid_top_k = min(top_k, int(np.sum(rec_item_to_project >= 0)))

    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    users = np.array(sorted(user_sequences), dtype=np.int32)

    for start in range(0, len(users), batch_size):
        batch_users = users[start : start + batch_size]
        item_seq = torch.zeros((len(batch_users), max_len), dtype=torch.long, device=device)
        seq_len = torch.zeros(len(batch_users), dtype=torch.long, device=device)
        for row_idx, project_user in enumerate(batch_users):
            seq = user_sequences[int(project_user)]
            item_seq[row_idx, : len(seq)] = torch.as_tensor(seq, dtype=torch.long, device=device)
            seq_len[row_idx] = len(seq)

        with torch.no_grad():
            interaction = Interaction({model.ITEM_SEQ: item_seq, model.ITEM_SEQ_LEN: seq_len})
            scores = model.full_sort_predict(interaction).view(len(batch_users), -1)
            if len(invalid_rec_items) > 0:
                scores[:, invalid_rec_items] = -torch.inf
            for row_idx, project_user in enumerate(batch_users):
                seen_rec_items = seen_rec_items_by_user.get(int(project_user), [])
                if seen_rec_items:
                    scores[row_idx, torch.as_tensor(seen_rec_items, device=device)] = -torch.inf
            top_scores, top_rec_items = torch.topk(scores, k=valid_top_k, dim=1)

        top_scores_np = top_scores.detach().cpu().numpy()
        top_rec_items_np = top_rec_items.detach().cpu().numpy()
        for row_idx, project_user in enumerate(batch_users):
            project_items = rec_item_to_project[top_rec_items_np[row_idx]]
            valid = project_items >= 0
            rows.extend([int(project_user)] * int(valid.sum()))
            cols.extend(project_items[valid].astype(int).tolist())
            values.extend(top_scores_np[row_idx][valid].astype(float).tolist())

    _save_precomputed_score_artifact(
        score_matrix=csr_matrix((values, (rows, cols)), shape=(n_users, n_items), dtype=np.float32),
        output_dir=output_dir,
        name="bert4rec",
    )


def save_metrics(metrics: dict[str, Any], output_path: str | Path) -> None:
    with open(output_path, "wb") as f:
        pickle.dump(metrics, f)


def _save_precomputed_score_artifact(
    score_matrix: csr_matrix,
    output_dir: str | Path,
    name: str,
) -> None:
    from scipy.sparse import save_npz

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_npz(output / "score_matrix.npz", score_matrix.tocsr().astype(np.float32))
    np.savez_compressed(output / "metadata.npz", name=np.array(name))
