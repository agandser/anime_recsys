"""Which text-search setup should serve plot queries? One table, same benchmark.

    python -m anime_recsys.evaluation.compare_search --run-id v2-baselines \
        --models e5-base e5-large bge-m3 --tags --llm --pop-weights 0 0.02 0.05

Axes
  encoder      multilingual-e5-base (baseline) / e5-large / bge-m3
  document     title + genres + synopsis (baseline) / + AniList themes
  query        raw / rewritten by the LLM parser (English search text: the synopses
               are English, so this is the cross-lingual fix for Russian queries)
  popularity   score = cosine + w * z(log AniList popularity) on the top-100

Leakage note: intent queries take their relevance labels from AniList tags, so a
document that *contains* those tags would be graded on its own labels. The
"+themes" variant is therefore reported on paraphrase queries only.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from anime_recsys.config import load_config
from anime_recsys.evaluation.search_benchmark import (
    evaluate_search,
    intent_queries,
    paraphrase_queries,
    searchable_catalog,
)
from anime_recsys.models.content import search_documents

MODELS = {
    "e5-base": ("intfloat/multilingual-e5-base", "query: ", "passage: "),
    "e5-large": ("intfloat/multilingual-e5-large", "query: ", "passage: "),
    "bge-m3": ("BAAI/bge-m3", "", ""),
}
CACHE = Path("artifacts/search_cache")


_LOADED: dict[str, object] = {}


def _model(model_name: str):
    """Keep one encoder in memory at a time (8 GB GPU), reuse it across variants."""
    import torch
    from sentence_transformers import SentenceTransformer

    if model_name not in _LOADED:
        _LOADED.clear()
        torch.cuda.empty_cache()
        model = SentenceTransformer(model_name,
                                    device="cuda" if torch.cuda.is_available() else "cpu")
        model.max_seq_length = min(model.max_seq_length, 512)   # bge-m3 defaults to 8192
        if model.device.type == "cuda":
            model.half()
        _LOADED[model_name] = model
    return _LOADED[model_name]


def encode(model_name: str, texts: list[str], batch_size: int = 64) -> np.ndarray:
    emb = _model(model_name).encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                    show_progress_bar=len(texts) > 1000,
                                    convert_to_numpy=True)
    return emb.astype(np.float32)


def cached_doc_embeddings(name: str, docs: list[str], doc_variant: str) -> np.ndarray:
    path = CACHE / f"{name}_{doc_variant}.npy"
    if path.exists():
        emb = np.load(path)
        if len(emb) == len(docs):
            return emb
    CACHE.mkdir(parents=True, exist_ok=True)
    emb = encode(MODELS[name][0], docs, batch_size=32 if name != "e5-base" else 64)
    np.save(path, emb)
    return emb


def llm_rewrites(queries: list[str], workers: int = 6) -> dict[str, str]:
    """Query -> parser search_text, cached on disk (LLM calls cost money and time)."""
    from anime_recsys.llm.client import LLMClient
    from anime_recsys.llm.query_parser import QueryParser

    path = CACHE / "llm_search_text.json"
    done: dict[str, str] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [q for q in dict.fromkeys(queries) if q not in done]
    parser = QueryParser(LLMClient(), [])
    if todo and not parser.uses_llm:
        raise RuntimeError("--llm needs LLM_API_KEY")
    logger.info(f"LLM rewrites: {len(done)} cached, {len(todo)} to do")

    def one(q: str) -> tuple[str, str | None]:
        plan = parser.parse(q)
        return q, plan.search_text if plan.parser == "llm" else None

    CACHE.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        path.write_text(json.dumps(done, ensure_ascii=False, indent=0), encoding="utf-8")

    with ThreadPoolExecutor(workers) as pool:
        for i, (q, text) in enumerate(pool.map(one, todo), 1):
            if text:
                done[q] = text
            if i % 50 == 0:
                save()          # an interrupted run (e.g. balance ran out) keeps its work
    save()
    missing = [q for q in queries if q not in done]
    if missing:
        logger.warning(f"{len(missing)} queries have no LLM rewrite; they fall back to raw")
    return done


def make_search(doc_emb: np.ndarray, ids: np.ndarray, pop_z: np.ndarray, name: str,
                weight: float, rewrite: dict[str, str] | None):
    import faiss

    index = faiss.IndexFlatIP(doc_emb.shape[1])
    index.add(doc_emb)
    _, q_prefix, _ = MODELS[name]
    query_cache: dict[str, np.ndarray] = {}

    def search(queries: list[str], k: int) -> list[list[int]]:
        texts = [rewrite.get(q, q) if rewrite else q for q in queries]
        missing = [t for t in texts if t not in query_cache]
        if missing:
            for t, e in zip(missing, encode(MODELS[name][0], [q_prefix + t for t in missing]),
                            strict=True):
                query_cache[t] = e
        q = np.stack([query_cache[t] for t in texts])
        sims, pos = index.search(q, 100)
        scores = sims + weight * pop_z[pos]
        order = np.argsort(-scores, axis=1)[:, :k]
        return [ids[pos[r, order[r]]].tolist() for r in range(len(queries))]

    return search


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="v2-baselines")
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--tags", action="store_true", help="also try docs + AniList themes")
    parser.add_argument("--llm", action="store_true", help="also try LLM-rewritten queries")
    parser.add_argument("--pop-weights", nargs="+", type=float, default=[0.0])
    args = parser.parse_args()

    cfg = load_config()
    lake = Path(cfg.paths.lake)
    catalog = searchable_catalog(lake).reset_index(drop=True)
    ids = catalog["anime_id"].to_numpy()
    pop = np.log1p(catalog["anilist_popularity"].fillna(0).to_numpy())
    pop_z = ((pop - pop.mean()) / pop.std()).astype(np.float32)
    tags = pd.read_parquet(lake / "catalog" / "tags_anilist.parquet")
    queries = intent_queries(lake) + paraphrase_queries(lake)
    rewrite = llm_rewrites([q["query"] for q in queries]) if args.llm else None

    rows = []
    for name in args.models:
        for doc_variant in (["base", "themes"] if args.tags else ["base"]):
            docs = search_documents(catalog, tags if doc_variant == "themes" else None,
                                    MODELS[name][2])
            emb = cached_doc_embeddings(name, docs, doc_variant)
            qs = queries if doc_variant == "base" else [q for q in queries
                                                         if q["set"] == "paraphrase"]
            for query_variant in (["raw", "llm"] if rewrite else ["raw"]):
                for w in args.pop_weights:
                    search = make_search(emb, ids, pop_z, name, w,
                                         rewrite if query_variant == "llm" else None)
                    res = evaluate_search(search, qs, k=10).assign(
                        model=name, docs=doc_variant, query=query_variant, pop_w=w)
                    rows.append(res)
                    logger.info(f"{name}/{doc_variant}/{query_variant}/w={w}:\n"
                                f"{res[['set', 'lang', 'ndcg@10', 'mrr@10']].to_string()}")

    table = pd.concat(rows, ignore_index=True)
    out = Path(cfg.paths.artifacts) / args.run_id / "content" / "search_comparison.csv"
    table.to_csv(out, index=False)
    pivot = table.pivot_table(index=["model", "docs", "query", "pop_w"],
                              columns=["set", "lang"], values="ndcg@10")
    print(pivot.round(3).to_string())
    logger.info(f"-> {out}")


if __name__ == "__main__":
    main()
