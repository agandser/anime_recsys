"""Benchmark for free-text title search (plot / mood queries), in Russian and English.

Two query sets, both with automatic ground truth:

* intents      benchmarks/search_intents.yaml — "time loop", "volleyball", ... ;
               relevant = titles carrying the AniList tag(s) with rank >= min_rank
* paraphrases  benchmarks/search_paraphrases.jsonl — an LLM retells a title's premise
               without naming it ("a boy finds a notebook that kills"); relevant = that
               title (grade 2) and the rest of its franchise (grade 1)

Generate paraphrases (one-off, needs LLM_API_KEY):
    python -m anime_recsys.evaluation.search_benchmark generate --n 300
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger

from anime_recsys.config import load_config
from anime_recsys.evaluation.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from anime_recsys.models.content import has_synopsis_mask

BENCH_DIR = Path("benchmarks")
PARAPHRASE_PROMPT = """You build a search benchmark for an anime recommender.
Below is the synopsis of one anime. Write how a viewer would describe it when they
half-remember the premise and want to find it, in two languages.

Rules:
- do NOT mention the title, character names, studio, or unique proper nouns;
- describe the premise / setting / mood in 1-2 natural sentences, like a search query;
- the Russian query must be natural Russian, not a word-by-word translation.

Return only JSON: {{"ru": "...", "en": "..."}}

Synopsis:
{synopsis}"""


def searchable_catalog(lake: Path) -> pd.DataFrame:
    cat = pd.read_parquet(lake / "catalog" / "anime.parquet")
    return cat.loc[has_synopsis_mask(cat) & ~cat["is_adult"].astype(bool)].copy()


# ------------------------------------------------------------------ query sets


def intent_queries(lake: Path) -> list[dict]:
    spec = yaml.safe_load((BENCH_DIR / "search_intents.yaml").read_text(encoding="utf-8"))
    tags = pd.read_parquet(lake / "catalog" / "tags_anilist.parquet")
    allowed = set(searchable_catalog(lake)["anime_id"])
    tags = tags.loc[(tags["rank"] >= spec["min_rank"]) & tags["anime_id"].isin(allowed)]
    by_tag = tags.groupby("tag")["anime_id"].apply(set).to_dict()
    out = []
    for it in spec["intents"]:
        rel = set.intersection(*(by_tag.get(t, set()) for t in it["all"]))
        if not rel:
            logger.warning(f"intent {it['all']} has no relevant titles, skipped")
            continue
        for lang in ("ru", "en"):
            out.append({"set": "intent", "lang": lang, "query": it[lang],
                        "relevant": {int(a): 1 for a in rel}, "key": "+".join(it["all"])})
    return out


def paraphrase_queries(lake: Path) -> list[dict]:
    path = BENCH_DIR / "search_paraphrases.jsonl"
    if not path.exists():
        return []
    cat = pd.read_parquet(lake / "catalog" / "anime.parquet")
    allowed = set(searchable_catalog(lake)["anime_id"])
    franchise = cat.set_index("anime_id")["franchise_id"]
    members = cat.loc[cat["anime_id"].isin(allowed)].groupby("franchise_id")["anime_id"].apply(set)
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        aid = int(row["anime_id"])
        rel = {int(a): 1 for a in members.get(franchise[aid], set())}
        rel[aid] = 2
        for lang in ("ru", "en"):
            out.append({"set": "paraphrase", "lang": lang, "query": row[lang],
                        "relevant": rel, "key": str(aid)})
    return out


# ------------------------------------------------------------------ evaluation


def evaluate_search(search_fn, queries: list[dict], k: int = 10) -> pd.DataFrame:
    """`search_fn(list[str], k) -> list[list[anime_id]]`. Returns metrics per set x lang."""
    rows = []
    for (qset, lang), group in pd.DataFrame(queries).groupby(["set", "lang"]):
        ranked = search_fn(group["query"].tolist(), k)
        pairs = list(zip(ranked, group["relevant"].tolist(), strict=True))
        rows.append({
            "set": qset, "lang": lang, "n": len(group),
            f"recall@{k}": np.mean([recall_at_k(r, g, k) for r, g in pairs]),
            f"ndcg@{k}": np.mean([ndcg_at_k(r, g, k) for r, g in pairs]),
            f"mrr@{k}": np.mean([mrr_at_k(r, g, k) for r, g in pairs]),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ generation


def generate(n: int, seed: int, workers: int = 6) -> None:
    from anime_recsys.llm.client import LLMClient

    cfg = load_config()
    cat = searchable_catalog(Path(cfg.paths.lake))
    cat = cat.sort_values("anilist_popularity", ascending=False).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    per = n // 3
    strata = [cat.iloc[:500], cat.iloc[500:1500], cat.iloc[1500:3000]]
    sample = pd.concat([s.iloc[rng.choice(len(s), per, replace=False)] for s in strata])

    # resumable: the sample is deterministic, titles already in the file are not re-asked
    path = BENCH_DIR / "search_paraphrases.jsonl"
    done: list[dict] = []
    if path.exists():
        done = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    done_ids = {d["anime_id"] for d in done}
    sample = sample.loc[~sample["anime_id"].isin(done_ids)]

    client = LLMClient()
    logger.info(f"{len(done_ids)} already done, generating {len(sample)} with {client.model}")

    def one(row) -> dict | None:
        prompt = PARAPHRASE_PROMPT.format(synopsis=row.synopsis[:1500])
        try:
            q = client.chat_json([{"role": "user", "content": prompt}], temperature=0.4)
            return {"anime_id": int(row.anime_id), "title": row.title,
                    "ru": q["ru"].strip(), "en": q["en"].strip()}
        except Exception as exc:  # noqa: BLE001 - one bad reply must not kill the batch
            logger.warning(f"{row.title}: {exc}")
            return None

    with ThreadPoolExecutor(workers) as pool:
        results = done + [r for r in pool.map(one, sample.itertuples()) if r]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n",
                    encoding="utf-8")
    logger.info(f"{path}: {len(results)} paraphrase pairs in total")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--n", type=int, default=300)
    args = parser.parse_args()
    if args.cmd == "generate":
        generate(args.n, seed=load_config().seed)


if __name__ == "__main__":
    main()
