"""Export a lightweight NumPy BERT4Rec online inference artifact."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.retrieval import OnlineBERT4RecRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/bert4rec.pth")
    parser.add_argument("--base-online", default="artifacts/bert4rec_online/online_bert4rec.npz")
    parser.add_argument("--output-dir", default="artifacts/bert4rec_online")
    parser.add_argument("--n-heads", type=int, default=None)
    return parser.parse_args()


def tensor(state: dict[str, torch.Tensor], key: str) -> np.ndarray:
    return state[key].detach().cpu().numpy().astype(np.float32)


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    config = checkpoint.get("config")
    n_heads = args.n_heads
    if n_heads is None and config is not None:
        try:
            n_heads = int(config["n_heads"])
        except Exception:
            n_heads = None
    if n_heads is None:
        n_heads = 8
    base = np.load(args.base_online)

    layers = []
    layer_idx = 0
    while f"trm_encoder.layer.{layer_idx}.multi_head_attention.query.weight" in state:
        prefix = f"trm_encoder.layer.{layer_idx}"
        layers.append({
            "attention_query_weight": tensor(
                state, f"{prefix}.multi_head_attention.query.weight"
            ),
            "attention_query_bias": tensor(state, f"{prefix}.multi_head_attention.query.bias"),
            "attention_key_weight": tensor(state, f"{prefix}.multi_head_attention.key.weight"),
            "attention_key_bias": tensor(state, f"{prefix}.multi_head_attention.key.bias"),
            "attention_value_weight": tensor(
                state, f"{prefix}.multi_head_attention.value.weight"
            ),
            "attention_value_bias": tensor(state, f"{prefix}.multi_head_attention.value.bias"),
            "attention_dense_weight": tensor(
                state, f"{prefix}.multi_head_attention.dense.weight"
            ),
            "attention_dense_bias": tensor(state, f"{prefix}.multi_head_attention.dense.bias"),
            "attention_ln_weight": tensor(
                state, f"{prefix}.multi_head_attention.LayerNorm.weight"
            ),
            "attention_ln_bias": tensor(
                state, f"{prefix}.multi_head_attention.LayerNorm.bias"
            ),
            "ffn_dense_1_weight": tensor(state, f"{prefix}.feed_forward.dense_1.weight"),
            "ffn_dense_1_bias": tensor(state, f"{prefix}.feed_forward.dense_1.bias"),
            "ffn_dense_2_weight": tensor(state, f"{prefix}.feed_forward.dense_2.weight"),
            "ffn_dense_2_bias": tensor(state, f"{prefix}.feed_forward.dense_2.bias"),
            "ffn_ln_weight": tensor(state, f"{prefix}.feed_forward.LayerNorm.weight"),
            "ffn_ln_bias": tensor(state, f"{prefix}.feed_forward.LayerNorm.bias"),
        })
        layer_idx += 1

    retriever = OnlineBERT4RecRetriever(
        item_embeddings=tensor(state, "item_embedding.weight"),
        output_bias=tensor(state, "output_bias"),
        output_ffn_weight=tensor(state, "output_ffn.weight"),
        output_ffn_bias=tensor(state, "output_ffn.bias"),
        output_ln_weight=tensor(state, "output_ln.weight"),
        output_ln_bias=tensor(state, "output_ln.bias"),
        project_to_rec_item=base["project_to_rec_item"],
        rec_to_project_item=base["rec_to_project_item"],
        position_embeddings=tensor(state, "position_embedding.weight"),
        input_ln_weight=tensor(state, "LayerNorm.weight"),
        input_ln_bias=tensor(state, "LayerNorm.bias"),
        transformer_layers=layers,
    )
    retriever.n_heads = int(n_heads)
    retriever.save(args.output_dir)
    print(
        f"saved {len(layers)}-layer, {n_heads}-head BERT4Rec online artifact "
        f"to {Path(args.output_dir)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
