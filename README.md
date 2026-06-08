# Anime Recommendation System

End-to-end anime recommender built around library-backed retrieval models,
CatBoost reranking, semantic title descriptions, and an optional GPT layer for
natural-language requests.

For the full research story and experiment decisions, see [REPORT.md](REPORT.md).

## Current MVP

- Dataset: `MRamazan/User-Animelist-Dataset`.
- Cleaned recommendation catalog: `4,970` anime.
- Users in processed train/test matrices: `151,651`.
- Train interactions: `13,415,653`.
- Candidate models: Popular, ALS, EASE, MultiVAE, BERT4Rec, external
  AnimeRecBERT-Hybrid, content embeddings, description embeddings.
- Final local reranker: CatBoost YetiRank.
- Semantic text signal: title descriptions encoded with
  `sentence-transformers/all-MiniLM-L6-v2`.
- Optional GPT mode: intent planning, GPT candidate proposals, and GPT reranking
  over catalog-matched candidates.
- Serving: FastAPI backend + Streamlit frontend.

## Results

The project keeps two evaluation views separate.

The first view is a classic known-user offline split. It is useful for comparing
retrieval models when the system already knows a user history from the train
matrix. Final ranker ablation was measured on a held-out sample of `6,000`
users:

| Model / signal | NDCG@10 | NDCG@20 | HitRate@10 |
| --- | ---: | ---: | ---: |
| CatBoost full | 0.5179 | 0.5272 | 0.7778 |
| EASE | 0.5127 | 0.5235 | 0.7603 |
| ALS | 0.4390 | 0.4566 | 0.6987 |
| MultiVAE | 0.3876 | 0.4103 | 0.6267 |
| BERT4Rec | 0.3811 | 0.4058 | 0.6308 |
| Popular | 0.1899 | 0.2151 | 0.3543 |
| Content | 0.1136 | 0.1332 | 0.1930 |

Interpretation: the strongest single signal is EASE, which means this dataset
has a very strong item-item collaborative structure. CatBoost improves it by
combining retrieval scores with user aggregates, item metadata, taxonomy, and
semantic text features.

The second view is the stricter product-like anonymous profile protocol. It
simulates the Streamlit demo: take a few explicit ratings from a user, hide the
rest, and ask the recommender to recover held-out positives. This is harder and
closer to the frontend behavior:

| Model / signal | NDCG@10 | NDCG@20 | HitRate@10 |
| --- | ---: | ---: | ---: |
| CatBoost full | 0.2687 | 0.2995 | 0.4698 |
| External AnimeRecBERT-Hybrid, positive-only | 0.2456 | 0.2768 | 0.4223 |
| External AnimeRecBERT-Hybrid, signed | 0.1494 | 0.1684 | 0.2593 |
| Our BERT4Rec, positive-only | 0.0356 | 0.0472 | 0.0757 |

This explains the final serving choice: CatBoost remains the default, while the
external AnimeRecBERT is exposed as a separate inspectable signal in the UI and
as evidence for the GPT reranker.

## Architecture

![Architecture](docs/architecture.svg)

The system is intentionally multi-stage:

```text
explicit ratings / user history
        |
        v
candidate retrieval from several model families
        |
        v
CatBoost reranking on retrieval scores + metadata + profile features
        |
        v
optional GPT-assisted candidate generation and GPT reranking for natural-language requests
```

This is a hybrid recommender rather than a single neural model. Retrieval models
are allowed to be narrow and specialized: each source brings candidates or a
score from one signal family. CatBoost then learns how to combine those signals.
GPT is only used when the user gives a natural-language intent. It can propose
candidate titles and rerank candidates, but the final feed is constrained to
titles validated against the local anime catalog and enriched with local
retrieval evidence.

The backend has two recommendation modes:

1. **Model ranking**  
   A user selects rated anime. Local models build a candidate pool, and the feed
   can be ranked by CatBoost or by online profile signals: EASE, ALS, BERT4Rec,
   external AnimeRecBERT-Hybrid, MultiVAE, description similarity, content
   embeddings, or popularity. CatBoost is the default demo ranking signal;
   the individual signals are exposed so their behavior can be inspected.

2. **GPT request**  
   A user writes a natural-language request, for example: "something dark and
   psychological after Monster, without battle shounen". GPT first plans which
   signals matter, then proposes extra title candidates, then reranks only
   catalog-matched candidates and writes short explanations. The GPT context
   includes local signal ranks, including external AnimeRecBERT when its
   artifact is available.

GPT is not a replacement for retrieval. It is a query-aware layer on top of the
local recommender.

## Model Roles

| Source / model | Pipeline role | Signal | Result and decision |
| --- | --- | --- | --- |
| ALS | Candidate retrieval and ranker feature | Latent collaborative taste from the selected profile | Useful and stable for small explicit profiles; kept as a core signal, but not the default because EASE/CatBoost are stronger overall. |
| EASE | Candidate retrieval and ranker feature | Item-item co-watch structure | Strongest single offline signal; kept as a core candidate source. CatBoost remains default because it can combine EASE with other signals and metadata. |
| Content embeddings | Candidate retrieval and ranker feature | Similarity from metadata/content representation | Useful for diversity and semantic-adjacent candidates, but weak as a single-signal ranker; kept as an auxiliary signal. |
| Description embeddings | Candidate retrieval and ranker feature | Synopsis-level semantic similarity | Useful for mood, plot, atmosphere, and natural-language constraints; kept especially for GPT-assisted flows. |
| AnimeRecBERT-Hybrid | Candidate retrieval, UI signal, GPT evidence | External genre-aware BERT signal trained on a larger anime-list dataset | Strong on short anonymous profiles, weaker than CatBoost as final default; exposed for inspection and GPT evidence, not used as the main ranker. |
| MultiVAE | Candidate retrieval and ranker feature | Nonlinear collaborative user-item patterns | Useful as an additional collaborative signal, but weaker than EASE/ALS/CatBoost; kept as an experiment/signal. |
| BERT4Rec | Candidate retrieval and ranker feature | Sequential or masked-list collaborative pattern | Reasonable known-user baseline, weak on short anonymous profiles; kept as a documented neural signal, not treated as a magic improvement. |
| CatBoost | Final local reranker | Learns a ranking function over retrieval scores, item metadata, profile aggregates, taxonomy, and text features | Default local model because it is the best aggregate and easiest to explain/deploy. |
| GPT layer | Optional planning, candidate generation, and reranking | Natural-language intent: mood, exclusions, examples, and tradeoffs between signals | Product layer for request understanding. It can suggest titles, but final recommendations are catalog-validated and tied back to local retrieval/ranking evidence. |

## Metrics

The project uses ranking metrics because the output is an ordered feed.

| Metric | What it measures | How to read it |
| --- | --- | --- |
| Recall@K / HitRate@K | Whether held-out positive items are retrieved into the top K | Useful for candidate generation: if recall is low, the final reranker never gets the right items. HitRate@K is a user-level variant: at least one positive appears in top K. |
| NDCG@K | Ranking quality with position discount | Higher means relevant items are not only present, but placed near the top. This is the main quality metric for the final feed. |
| MRR@K | Rank of the first relevant recommendation | Useful for user-facing "how quickly does the first good item appear?" behavior. |
| Coverage | Share of catalog items that can appear in recommendations | Guards against a recommender that only repeats a tiny set of popular titles. |

The main ranker metrics are computed on a retrieved candidate pool, not over
every possible anime in isolation. That matches the multi-stage architecture:
retrieval first decides what the reranker is allowed to see, then CatBoost or a
selected signal orders that pool. Separate full-catalog checks are used where
they are practical, but the default inference path is candidate retrieval followed by
reranking.

## Frontend

The demo is intentionally small and practical:

- search anime by title;
- add ratings to a temporary profile;
- get a recommendation feed;
- switch between local ranking signals;
- use GPT request mode for natural-language recommendations;
- inspect GPT intent, seed strategy, candidate matches, and item-level reasons.

Frontend screenshot:

![Frontend demo](docs/frontend_demo.png)

## Local Run

Install dependencies:

```bash
pip install -e ".[dev]"
```

For training/downloading neural and semantic artifacts, install the heavier
training extras:

```bash
pip install -e ".[dev,training]"
```

Run API:

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Run frontend:

```bash
streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

Open:

```text
http://127.0.0.1:8501
```

Swagger UI:

```text
http://127.0.0.1:8000/docs
```

## GPT Configuration

Classic local recommendations work without external API keys. GPT mode requires
an OpenAI-compatible chat API key:

```bash
set ANIME_RECSYS_LLM_API_KEY=...
set ANIME_RECSYS_LLM_BASE_URL=https://api.vsellm.ru/v1
set ANIME_RECSYS_LLM_MODEL=anthropic/claude-haiku-4.5
```

`OPENAI_API_KEY` is also accepted as a fallback key variable.

## Docker

The Docker setup is inference-only: the image contains application code and
dependencies, while trained artifacts are mounted from the local `artifacts/`
directory. This keeps model weights out of the image and makes retraining
artifacts replaceable without rebuilding Docker.

Required local artifacts:

```text
artifacts/
  mappings.pkl
  anime_meta.parquet
  train.parquet
  als/
  ease/
  ranker/
  bert4rec/score_matrix.npz
  bert4rec_online/online_bert4rec.npz
  multivae/score_matrix.npz
  multivae_online/online_multivae.npz
  external_animerecbert/pretrained_bert.pth
  external_animerecbert/dataset.pkl
  text_semantic/semantic_embeddings.npz
```

Build and run API + frontend:

```bash
docker compose up --build
```

API:

```text
http://localhost:8000/docs
```

Frontend:

```text
http://localhost:8501
```

Health check:

```bash
curl http://localhost:8000/health
```

Stop containers:

```bash
docker compose down
```

GPT mode is optional. Put `ANIME_RECSYS_LLM_API_KEY` in `.env` if you want
natural-language reranking inside Docker; local model ranking works without it.

## Project Layout

```text
configs/        training and data configuration
docs/           architecture, experiment notes, screenshots
frontend/       Streamlit demo
notebooks/      EDA, training, ablation, interpretation
scripts/        reproducible data/training/audit entrypoints
src/api/        FastAPI app and schemas
src/data/       preprocessing and feature engineering
src/evaluation/ metrics
src/models/     thin model wrappers
src/pipeline/   inference pipeline and GPT reranker
src/retrieval/  retrieval model adapters
src/training/   RecBole/content training helpers
tests/          API, metrics, model tests
```

## Main Endpoints

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/health` | GET | Check whether artifacts are loaded |
| `/anime/search` | GET | Search the trained anime catalog |
| `/recommend` | POST | Local recommendations from explicit ratings |
| `/recommend/gpt` | POST | Natural-language GPT reranking |
| `/recommend/{user_id}` | GET | Recommendations for an existing dataset user |
| `/similar/{anime_id}` | GET | Similar anime by ALS item embeddings |

Example local recommendation request:

```json
{
  "user_ratings": [
    { "anime_id": 1, "score": 9 },
    { "anime_id": 30, "score": 8 }
  ],
  "top_k": 10,
  "rank_by": "catboost"
}
```

Example GPT request:

```json
{
  "query": "Хочу мрачное психологическое аниме после Monster, без сёнен-турниров",
  "user_ratings": [
    { "anime_id": 19, "score": 10 }
  ],
  "top_k": 10,
  "candidate_pool_size": 60,
  "gpt_candidate_limit": 24,
  "seed_strategy": "auto"
}
```

## Experiments Worth Reading

- [REPORT.md](REPORT.md) — full project narrative and final MVP summary.
- [docs/gpt_reranker_interpretation.md](docs/gpt_reranker_interpretation.md) —
  how GPT planning/reranking is audited.
- [docs/external_animerecbert_mini_study.md](docs/external_animerecbert_mini_study.md) —
  public AnimeRecBERT-Hybrid checkpoint evaluation.
- [docs/cloud_bert_ranker_comparison.md](docs/cloud_bert_ranker_comparison.md) —
  cloud BERT4Rec and CatBoost comparison.

## Tests

```bash
python -m pytest -q
```

## Notes

Large data files and trained model artifacts are intentionally not part of the
repository. The local demo expects them in `data/` and `artifacts/`, both ignored
by git.
