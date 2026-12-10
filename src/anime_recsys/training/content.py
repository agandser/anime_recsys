"""Build content embeddings + FAISS indexes and evaluate content profile retrieval.

Run:
    python -m anime_recsys.training.content --run-id v2-baselines

Writes artifacts/runs/<run_id>/content/:
    text_emb.npy, tag_emb.npy, anime_ids.npy     full catalog (incl. titles nobody rated)
    faiss_text/, faiss_tags/                     exact inner-product indexes
    faiss_search/, search.json                   plot-search index (cfg.search encoder) and
                                                 the query-side spec serving must match
    text.pkl, tags.pkl                           ContentProfileModel over the CF vocabulary
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from anime_recsys.config import load_config
from anime_recsys.data.matrices import load_split
from anime_recsys.evaluation.protocol import evaluate_model
from anime_recsys.models.base import save_pickle
from anime_recsys.models.content import (
    ContentProfileModel,
    encode_texts,
    has_synopsis_mask,
    popularity_stats,
    search_documents,
    tag_embeddings,
    title_documents,
)
from anime_recsys.retrieval.faiss_index import ItemIndex


def build_search_index(cfg, catalog: pd.DataFrame, lake: Path, out: Path, flags: dict,
                       reuse: bool) -> None:
    """Plot-search index. Separate from `text` on purpose: the encoder and documents were
    picked on the query benchmark, while `text` is a ranker feature whose change would
    mean retraining the ranker (it adds ~0 NDCG there, see the ablation)."""
    s = cfg.search
    path = out / "search_emb.npy"
    if reuse and path.exists():
        emb = np.load(path)
    else:
        t = time.time()
        anilist = pd.read_parquet(lake / "catalog" / "tags_anilist.parquet")
        docs = search_documents(catalog, anilist, s.passage_prefix, s.themes_min_rank,
                                s.max_themes)
        emb = encode_texts(docs, s.encoder, batch_size=32, max_seq_length=s.max_seq_length,
                           fp16=True)
        logger.info(f"search embeddings {emb.shape} ({s.encoder}) in {time.time() - t:.0f}s")
        np.save(path, emb)
    ItemIndex(emb, catalog["anime_id"].to_numpy(), **flags).save(out / "faiss_search")
    mean, std = popularity_stats(catalog)
    spec = {"encoder": s.encoder, "query_prefix": s.query_prefix,
            "popularity_weight": s.popularity_weight,
            "popularity_mean": mean, "popularity_std": std}
    (out / "search.json").write_text(json.dumps(spec, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--reuse-embeddings", action="store_true",
                        help="skip encoding, rebuild indexes from saved .npy files")
    parser.add_argument("--indexes-only", action="store_true",
                        help="stop after writing embeddings and FAISS indexes")
    parser.add_argument("--search-only", action="store_true",
                        help="only (re)build the plot-search index")
    parser.add_argument("--metrics-file", default="metrics.json",
                        help="per-task file when steps run in parallel (Airflow)")
    args = parser.parse_args()
    cfg = load_config()
    lake = Path(cfg.paths.lake)
    run_dir = Path(cfg.paths.artifacts) / args.run_id
    out = run_dir / "content"
    out.mkdir(parents=True, exist_ok=True)

    catalog = pd.read_parquet(lake / "catalog" / "anime.parquet")
    tags = pd.read_parquet(lake / "catalog" / "tags.parquet")
    anime_ids = catalog["anime_id"].to_numpy()

    flags = {
        "is_adult": catalog["is_adult"].astype(bool).to_numpy(),
        "has_synopsis": has_synopsis_mask(catalog),
    }
    build_search_index(cfg, catalog, lake, out, flags, reuse=args.reuse_embeddings)
    if args.search_only:
        return

    if args.reuse_embeddings:
        text_emb = np.load(out / "text_emb.npy")
        tag_emb = np.load(out / "tag_emb.npy")
    else:
        t = time.time()
        text_emb = encode_texts(title_documents(catalog))
        logger.info(f"text embeddings {text_emb.shape} in {time.time() - t:.0f}s")
        tag_emb = tag_embeddings(tags, anime_ids, dim=128, seed=cfg.seed)

    np.save(out / "text_emb.npy", text_emb)
    np.save(out / "tag_emb.npy", tag_emb)
    np.save(out / "anime_ids.npy", anime_ids)
    # indexes hold the whole catalog; adult / synopsis filters are applied per request
    ItemIndex(text_emb, anime_ids, **flags).save(out / "faiss_text")
    ItemIndex(tag_emb, anime_ids, **flags).save(out / "faiss_tags")
    logger.info(f"indexes: {len(anime_ids):,} titles, adult={int(flags['is_adult'].sum()):,}, "
                f"with synopsis={int(flags['has_synopsis'].sum()):,}")
    if args.indexes_only:
        return

    # project catalog embeddings onto the collaborative vocabulary (anime_idx order)
    items = pd.read_parquet(lake / "items", columns=["anime_idx", "anime_id"])
    row = pd.Series(np.arange(len(anime_ids)), index=anime_ids)
    order = row.reindex(items.sort_values("anime_idx")["anime_id"]).to_numpy()
    missing = np.isnan(order.astype(float)).sum()
    if missing:
        raise RuntimeError(f"{missing} vocabulary items missing from catalog")
    order = order.astype(int)

    train = load_split(lake, "train")
    popularity = np.asarray((train.grade > 0).sum(axis=0), np.float64).ravel() + 1.0
    del train
    evals = {s: load_split(lake, s, max_users=cfg.eval.max_users, seed=cfg.seed)
             for s in ("val", "test")}

    metrics_path = run_dir / args.metrics_file
    report = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for name, emb in (("text", text_emb), ("tags", tag_emb)):
        model = ContentProfileModel(name, emb[order])
        report[name] = {"params": {"embedding": name}, "input": "z"}
        for split, data in evals.items():
            res = evaluate_model(model.score, data, data.z, popularity, ks=cfg.eval.ks)
            report[name][split] = res
            logger.info(f"{name:8s} {split}: ndcg@10={res['ndcg@10']:.4f} "
                        f"recall@100={res['recall@100']:.4f} cov@10={res['coverage@10']:.3f}")
        save_pickle(model, out / f"{name}.pkl")
    metrics_path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
