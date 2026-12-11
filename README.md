# anime-recsys

A two-stage anime recommender trained on **148 M explicit ratings** from 1.77 M users.
It serves anonymous visitors with no login. A visitor rates a few titles and gets:

- a personalised feed;
- "more like this" for any title;
- plot search in plain Russian or English ("a boy finds a notebook that kills people");
- a vibe agent: describe a mood, and an LLM searches with our models as tools.

![Rating four titles re-ranks the feed; a title card with co-watch neighbours; the serendipity toggle adds a find; plot search in Russian](docs/demo.gif)

Try it locally without training: `make demo` (see [Run it](#run-it)).

## Highlights

All numbers are on held-out test users, NDCG@10 over the full catalog.

- **Feed: 0.536 NDCG@10, ×2.9 over popularity (0.187).** The CatBoost ranker beats every
  baseline in every scenario: +6.7 % over the best one on full profiles (masked-set
  Transformer 0.503, EASE 0.494) and +8.2 % over MultiVAE on 5-rating profiles. The
  baselines are strong published methods (EASE, MultiVAE, ALS, and ItemKNN / RP3beta,
  which beat many neural models in Dacrema et al., 2019), each tuned on validation users.
- **Less popularity bias at no accuracy cost.** The default post-ranking gives +31 % hits
  on niche titles from franchises the user has not seen, for −0.04 % NDCG. The serendipity
  mode gives ×2.8 for −4.1 %.
- **Plot search in Russian ×2.6** (0.175 → 0.464) on a 706-query benchmark of our own:
  bge-m3 + FAISS with a popularity prior.
- **A vibe agent that cannot invent titles.** The LLM calls our models as tools; the
  server drops any title that no tool returned.
- **~40 ms per fresh feed on CPU** (p90 ~55 ms), ~1 ms from the Redis cache. Capping BLAS
  threads made it ×7 faster.

```
React UI ─► FastAPI ─► 7 candidate sources ─► CatBoost ranker ─► filters + diversity ─► explanations
              │  ▲            (EASE, ALS, MultiVAE, masked-set Transformer,
              │  └ Redis       popularity, e5 text, tag embeddings)
              │                                                   bge-m3 FAISS (plot search)
              └──► ClickHouse events                                      LLM (query parsing, vibe agent)

Airflow weekly: AniList ► Spark ETL ► data checks ► ClickHouse ► train ► ranker ► quality gate ► promote ► hot reload
```

| layer | stack |
|---|---|
| data | PySpark (ETL in Docker), AniList GraphQL enrichment, Parquet lake, ClickHouse |
| models | PyTorch (MultiVAE, masked-set Transformer), EASE, implicit ALS, sentence-transformers (multilingual-e5, bge-m3), scikit-learn, CatBoost YetiRank |
| serving | FastAPI, FAISS, Redis, ClickHouse event log, optional LLM (any OpenAI-compatible API) |
| orchestration | Airflow (DockerOperator + GPU pool), Docker Compose, GitHub Actions CI |
| UI | React + Vite + TypeScript |

## Results

All numbers below are on **held-out test users the models never saw**. Metrics are
computed over the **full catalog**: a hidden positive that the candidate pool missed
still counts as a miss. Relevance is graded (1–3, from the user's z-scored rating).
Two scenarios are reported:

- **full**: the model sees 80 % of the user's ratings and has to recover the hidden 20 %;
- **5 / 20 ratings**: an anonymous visitor who rated only 5 or 20 random titles. This is
  what the web UI looks like.

### Candidate models (NDCG@10)

| model | full | 5 ratings | 20 ratings | recall@100 | coverage@10 |
|---|---:|---:|---:|---:|---:|
| Popular | 0.187 | 0.187 | 0.187 | 0.478 | 0.004 |
| EASE | 0.494 | 0.210 | 0.342 | 0.774 | 0.231 |
| ALS | 0.377 | 0.204 | 0.329 | 0.722 | 0.151 |
| ItemKNN (cosine, tuned) | 0.357 | 0.181 | 0.271 | 0.667 | 0.209 |
| RP3beta (graph walk, tuned) | 0.347 | 0.254 | 0.328 | 0.681 | 0.203 |
| MultiVAE | 0.475 | **0.288** | **0.406** | **0.781** | 0.238 |
| Masked-set Transformer | **0.503** | 0.266 | 0.405 | 0.775 | 0.199 |
| Text (e5) | 0.056 | 0.041 | 0.049 | 0.084 | 0.781 |
| Tags (TF-IDF+SVD) | 0.047 | 0.051 | 0.049 | 0.098 | 0.559 |

What the table shows:
- **Neighbourhood baselines.** ItemKNN and RP3beta are the classic baselines that beat
  many neural recommenders in Dacrema et al., 2019. Both are tuned on val users
  (`training/tune_neighbors.py`). Here they trail EASE clearly on long profiles. On
  5 ratings, RP3beta beats EASE and ALS and has the widest coverage (0.41).
- Linear EASE is very strong on long profiles.
- The two nonlinear models win clearly once the profile is short: MultiVAE +37 % over
  EASE at 5 ratings.
- The content models are weak at reconstructing profiles. That is not their job: they
  carry plot search and cold-start titles, and they are orthogonal signals for the
  ranker (coverage 0.78).

### Ranker

CatBoost YetiRank over the union pool (49 features, 8.9 M training rows, 1,500 trees):

| | full | 5 ratings | 20 ratings | recall@100 | coverage@10 |
|---|---:|---:|---:|---:|---:|
| strongest baseline | 0.503 (Transformer) | 0.288 (MultiVAE) | 0.406 (MultiVAE) | 0.781 | — |
| **ranker** | **0.536** | **0.312** | **0.434** | **0.808** | 0.207 |
| gain | +6.7 % | +8.2 % | +6.9 % | | |

The ranker beats the strongest baseline in every scenario. That baseline is a different
model on long and on short profiles, so any single model would lose somewhere.

**Ablation: what each source adds on top of all the others** (NDCG@10 change when the
source is removed and the ranker is retrained; 600 trees per run):

| removed | full | 5 ratings | 20 ratings | pool recall (full) |
|---|---:|---:|---:|---:|
| — (all sources) | 0.534 | 0.303 | 0.430 | 0.773 |
| Transformer | **−0.014** | −0.004 | **−0.014** | 0.756 |
| EASE | −0.011 | −0.000 | −0.001 | 0.718 |
| MultiVAE | −0.001 | **−0.012** | −0.011 | 0.752 |
| ALS | −0.001 | +0.000 | −0.000 | 0.768 |
| Popular | −0.000 | −0.002 | −0.000 | 0.771 |
| Text (e5) | +0.000 | −0.000 | +0.001 | 0.772 |
| Tags | +0.000 | +0.001 | +0.000 | 0.771 |

- The Transformer carries long and medium profiles. MultiVAE carries short ones. EASE
  matters only on long profiles, where it also brings the most unique candidates (pool
  recall drops 0.773 → 0.718 without it).
- ALS, popularity, text and tags add nothing measurable to the feed. They stay because they
  are cheap and have other jobs: popularity is the empty-profile fallback, text and tags
  power plot search and "more like this". ALS adds nothing to NDCG, but it finds the most
  niche hits that no other model finds (see Discovery below). It is the first candidate to
  drop in a lighter deployment, and the first to try as a source of finds.
- Feature importance agrees: `bert_rank`, `multivae_rank` and `ease_score` are the top
  three.

### Discovery: accuracy vs. finds

NDCG on a full profile mostly measures sequels: half of the hidden positives are titles
from franchises the user has already rated, and the ranker leans on them (61 % of its
top-10). It also drops most of the niche hits that only ALS finds (1,805 of 3,145).
So "pleasant surprise" gets its own metric. A **find** is a hidden positive from a
franchise the user has not rated and from outside the popularity head (the 178 titles that
hold a third of all ratings).

Post-ranking heuristics were tuned on 5 k val users that the ranker never saw, then
checked once on test with the serving code:

| test, full profile | NDCG@10 | finds / 100 users | what it does |
|---|---|---|---|
| ranker as is | 0.5336 | 14.7 | |
| **balanced** (default) | 0.5334 (−0.04 %) | 19.3 (+31 %) | − 0.1·popularity − 0.25·[franchise rated], on z-scored ranker scores |
| more new | 0.5302 (−0.6 %) | 25.3 (+72 %) | − 0.25·popularity − 0.5·[franchise rated] |
| surprise me | 0.5116 (−4.1 %) | 40.5 (×2.8) | the above + the 2 best finds pinned to #4 and #7 |
| finds only | 0.1028 | 104.6 (×7) | the whole list is finds, in the ranker's order: no sequels, no hits |
| + genre diversity (MMR, λ 0.85) | −0.3 % | ≈ | genre diversity of the top-10 0.772 → 0.781 |

With 20 / 5 ratings, "balanced" costs −0.27 % / −0.04 % and gives +15 % / +12 % finds;
"finds only" lands 91 / 66 finds per 100 users against 20 / 11.

The selector for the find slots was tested too: the ranker's own score lands 18 % of
slots. That beats a single model's top pick (7 %), a "minority vote" (a title in one
model's top-10 that the ranker keeps below its top-30: 2 %), consensus and vote counts
(17 %), and deep-tail-only titles (9 %). One model's lone conviction is mostly noise. More
finds come from more places for them, not from a cleverer pick: each extra slot lands a
little less (18 % at 2 slots, 14 % at 5, 11 % for a whole list).

How obscure a find must be is a user knob (`finds_depth`). A find has to stay out of the
popularity head, i.e. the most-rated titles that together hold a share of all ratings.
"Finds only", full profile, held-out val users:

| depth | head excluded | finds / 100 users | precision | median popularity rank shown |
|---|---|---|---|---|
| known (1/3 of ratings, default) | 178 titles | 108 | 10.8 % | 362 |
| deeper (1/2) | 413 | 78 | 7.8 % | 697 |
| underground (2/3) | 872 | 46 | 4.6 % | 1,620 |
| 0.8 (not offered) | 1,598 | 23 | 2.3 % | 3,688; 16 % of lists run out of candidates |

Each step deeper makes the shown titles about twice as obscure and roughly halves
precision. Past 2/3 the ranker's candidate pool runs dry: the candidate models barely
retrieve the deep tail, so going deeper would need a dedicated tail retriever.
Rejected after measurement:
- calibrated recommendations (Steck 2018): −5 % to −20 %;
- fusing ALS ranks into the ranker's list (RRF): −4 % to −8 %;
- filling the find slots from ALS instead of the ranker: fewer finds at a higher cost;
- one title per franchise: −3.8 %.

### Plot search

A separate benchmark ([`benchmarks/`](benchmarks)) has two query sets, each in Russian
and English:

- **themes**: 53 queries such as "high school baseball team". A title counts as relevant
  if it has the matching AniList tag.
- **paraphrases**: 300 half-remembered plot retellings written by an LLM from synopses,
  without names. The target is that title; the rest of its franchise gets partial credit.

| setup (NDCG@10) | themes en | themes ru | paraphrase en | paraphrase ru |
|---|---:|---:|---:|---:|
| multilingual-e5-base (first version) | 0.481 | 0.305 | 0.393 | 0.175 |
| e5-base + popularity prior | 0.530 | 0.353 | 0.395 | 0.202 |
| multilingual-e5-large + popularity prior | 0.577 | 0.469 | 0.509 | 0.415 |
| bge-m3 + popularity prior | **0.584** | **0.487** | 0.530 | 0.448 |
| **bge-m3 + themes in documents + popularity prior (served)** | — | — | **0.545** | **0.464** |

- **The encoder change is the big win.** Russian paraphrase search went from 0.175 to
  0.464, ×2.6. Russian is now at 85 % of English, up from 45 %, without an LLM in the
  loop.
- **Popularity prior.** The score is `cosine + 0.02 · z(log popularity)`, re-ranking the
  top-100. When two plots match equally, the title people actually watch wins. At weight
  0.05 the prior starts to override meaning and every model gets worse.
- **Themes in documents.** The documents get the title's top AniList tags appended
  ("Themes: revenge, time travel"). That adds about +0.015. It is measured on paraphrases
  only, because themes queries take their labels from those same tags.
- **Split from the ranker's text source.** The search index is built separately from the
  ranker's e5 text source. That source adds ~0 to the feed (see the ablation), so switching
  it would mean retraining the ranker for no gain. The index records its encoder and query
  prefix in `search.json`, so serving always encodes queries the way the index was built.

## How it works

### Data ([`data/etl.py`](src/anime_recsys/data/etl.py), Spark)

- **Cleaning.** Ratings are cleaned with an iterative k-core: at least 10 ratings per
  user and 20 per title. That leaves 144.7 M ratings over 16,183 titles.
- **Split.** Users are split by hash, 80/10/10. Val and test users hide 20 % of their
  ratings, and these are the target. The dataset has **no timestamps**, so a user-level
  split is the honest option, and it matches the product (new visitors).
- **Labels.** A positive is a rating ≥ 7. The grade (1..3) adds the user-normalised z-score
  computed **on the visible part only**, so held-out ratings never leak into the statistics.
- **Enrichment.** AniList adds synopses, studios, directors, ranked tags and the franchise
  graph. Franchise components need crossover handling, or *Detective Conan* and *Lupin III*
  would merge into one franchise. 2.5 k MAL-only titles have no AniList match and so no
  relations. 871 of them are attached by title ("JJK Season 2 Recaps" → JJK); a one-word
  base needs a part marker, so *Monster* does not absorb *Monster Musume*.
- **Warehouse.** Everything is loaded into ClickHouse. The pipeline reconciles warehouse
  row counts against the lake.

### Candidates ([`models/`](src/anime_recsys/models))

Every model supports **fold-in**: it scores a profile it was not trained on, which is
what an anonymous visitor is.

- **EASE.** Closed-form item-item model with a zero diagonal. It is linear, so the
  "because you liked X" explanations are an exact decomposition of its score.
- **ALS.** Implicit matrix factorisation; fold-in by an exact least-squares solve.
- **MultiVAE.** Liang et al., 2018: a nonlinear autoencoder over the profile as a bag.
- **Masked-set Transformer.** The BERT objective ("what is missing from this set?") adapted
  to data without timestamps:
  - no positional embeddings, so the model is permutation-invariant;
  - the rating is a token feature, so disliked titles are signal too;
  - only positives are masked, and their rating token is hidden;
  - every epoch sees a fresh random 128-title subset of each history.

  It was trained to a plateau (LR halved on stagnation, early stop) and warm-started from a
  checkpoint. A 20-epoch OneCycle run and the plateau run agree within 0.002 NDCG, so the
  model is trained out.
- **Content.** multilingual-e5 embeddings of title + genres + synopsis, and TF-IDF+SVD over a
  cleaned 1.7 k-tag taxonomy (MAL genres + ranked AniList tags, synonyms merged). Plot
  search has its own bge-m3 index, chosen on the search benchmark (see above).

### Ranker ([`ranking/`](src/anime_recsys/ranking))

- **Pool.** The candidate pool is the union of every source's top-N. Each candidate gets
  **every** source's score and rank, not only those of the source that nominated it.
- **Cross features.** "How does this user rate this studio / director / franchise" and
  "has seen and liked the prequel". They come from sparse products such as
  `profile_z @ studio @ studioᵀ`: one matmul per batch instead of a loop over pairs.
- **Profile-length augmentation.** 40 % of training users are shown with their full
  profile, and 20 % each with only 5, 10 or 20 ratings. The ranker learns when to trust
  personalisation and when to fall back to popularity.
- **Training.** CatBoost YetiRank on val users, early stopping on a user-disjoint share,
  reported on test users.
- **Ablation.** Leave-one-source-out: drop a source's features and the candidates only it
  nominated, then retrain. This answers "what does this model add on top of the others",
  which SHAP cannot do with correlated sources.

### Serving ([`serving/`](src/anime_recsys/serving))

- **Stateless.** The visitor's profile travels in the request (and lives in
  `localStorage`), so any replica can answer and no user database is needed.
- **Disliked franchises.** A title from a franchise the user rated low stays in the feed,
  and its explanation says so ("…, though you rated *Hellsing Ultimate* 4"). Hiding it is
  a user switch that is off by default. Measured on 5 k test users: such titles fill ~2 % of
  top-10 slots and are held-out positives 41 % of the time, against 22 % for unrelated
  titles. Hiding them costs ~1 % NDCG@10.
- **Filters.** Adult content and excluded titles are applied *before* each source's top-N,
  so filters never empty the candidate pool.
- **Redis.** Caches responses under a key that includes the model version, so a deploy
  never serves stale lists. A repeated request takes ~1 ms. A fresh `/recommend` with
  explanations takes ~40 ms on CPU (median for 5–20 ratings, p90 ~55 ms).
- **BLAS threads.** One request is one profile, so the BLAS work is a few tiny
  matrix-vector products. OpenBLAS starts a thread per core by default, and the threads
  fight over them. ALS fold-in took 120 ms instead of 0.3 ms, and the whole feed took
  ~270 ms. Capping BLAS at 4 threads (`BLAS_THREADS`) made the feed ×7 faster.
- **ClickHouse.** Receives every impression (position, score, model version), click,
  rating and query, written in batches from a background thread: the raw material for
  CTR, A/B tests and the next training set.
- **Feed settings.** `/recommend` takes `model`: `ranker` (the default), a candidate
  ranker from `ranker_*/` in the same run, or any single source, for looking at a baseline
  by eye. Each ranker scores its own candidate pool (the source list stored with it), so
  models that are loaded only for comparison never leak into a pool. After ranking, the
  post-rules apply in a fixed order: hide disliked franchises → discovery preset
  (`off` / `balanced` / `more` / `surprise`, see [Discovery](#discovery-accuracy-vs-finds))
  → genre diversity (MMR over AniList tags) → reserved find slots → at most *n* titles per
  franchise → franchise order (`model`, `release`: a franchise's slots are filled in
  release order, `grouped`: its titles move up next to the first one; they cost 0.9 % and
  1.4 % NDCG, so the default is `model`). The site's settings
  panel shows each model's offline NDCG@10 from `/health` and prints the resulting pipeline
  above the feed. Discovery is kept simple there: "balanced" is always on (it is free), and
  the user only switches surprise on or off. With surprise on, they can also choose a
  whole feed of finds and the depth. `off` and `more` stay in the API for experiments.
- **Hot reload.** `POST /admin/reload` hot-swaps to the run that the quality gate promoted.
- **Plot search.** FAISS `IndexFlatIP` with filters inside the search (`IDSelectorBatch`),
  so top-k is exact among allowed titles. On 20 k vectors exact search takes under a
  millisecond, and an approximate index would only lose recall.

### LLM, kept small ([`llm/query_parser.py`](src/anime_recsys/llm/query_parser.py))

The LLM only **parses** a request into a plan: English search text, years, formats, theme
tags, named example titles. Titles are picked by FAISS and the models, so the LLM cannot
hallucinate anime. Three safeguards came from live queries:

- **Tags re-rank instead of filtering.** The LLM adds plausible but unrequested tags.
- **A referenced title must appear in the request text.** For "a boy finds a notebook that
  kills" the LLM answered "Death Note", and "like X" mode would have hidden the right answer.
- **Date phrasing.** «не старше 2010» ("no older than 2010") means *from* 2010.

Without an API key, or when the API fails, a rule-based parser takes over: years,
formats, known tags and capitalised or quoted example titles ("в духе Monster", "like
Cowboy Bebop"). Thanks to bge-m3, Russian plot search works without an LLM.
The UI has an "LLM parsing" switch (`use_llm` in `/ask`), so both paths can be compared
on the same query.

### Vibe agent ([`llm/agent.py`](src/anime_recsys/llm/agent.py), `POST /agent`)

Plot search finds plots, not moods. "Something quiet and melancholic, like a rainy
evening, but warm in the end" needs judgement. That is the LLM's strength; picking titles
from memory is its weakness. So the LLM is the brain and our models are its tools
(the InteRecAgent pattern, Huang et al., 2023), via OpenAI function calling:

| tool | model behind it |
|---|---|
| `search_by_mood` | bge-m3 FAISS plot search, with year / format / episode filters |
| `similar_to` | co-watch neighbours + similar plots |
| `recommend_for_user` | the CatBoost ranker feed (optionally with surprise slots) |
| `score_for_user` | personal CF score as a catalog percentile (99 = top 1 % for this user) |
| `get_details` | synopsis, tags, year, format, episodes |
| `final_answer` | 5–8 titles, a reason each |

Guards:

- **No invented titles.** The answer may contain only ids that a tool returned in this
  conversation, and none the user rated. Everything else is dropped server-side.
- **The profile never passes through the LLM.** The server hands ratings to the tools.
- **Bounded cost.** At most 6 LLM turns; on the last one `final_answer` is forced.
- **No key, no problem.** Without an LLM, `/agent` falls back to the rule parser and plot search.
- **Bring your own key.** The UI's «Агент» tab is a chat with the agent. A visitor can
  plug in their own OpenAI-compatible key: it travels in `X-LLM-*` headers of that request
  only, is never stored or logged, and the server sends it only to an allowlist of
  provider URLs (`LLM_BYOK_BASE_URLS`), never to one the client names.

One real run ([`docs/agent_demo.md`](docs/agent_demo.md), `claude-haiku-4.5` through an
OpenAI-compatible proxy). The profile is Mushishi 9, Natsume 9, Violet Evergarden 10,
Clannad: After Story 9, A Silent Voice 8, Death Note 6, Sword Art Online 4. The request
was «тихое и меланхоличное, как дождливый вечер, но чтобы в конце стало тепло, до 26 серий».

- **4 LLM turns, 6 tool calls.** Two mood searches with different English phrasings, then
  details and personal scores for the shortlist, twice.
- **The answer:** Girls' Last Tour, Kino's Journey, After the Rain, The Garden of Words,
  Tari Tari, Penguindrum. All are at the 95–99.5th percentile for this user. Each comes
  with a reason that links the mood to the user's titles.
- **0 dropped ids** (nothing invented). 15.2 k input / 1.4 k output tokens, 12.4 s.
- **One slip:** the message says "all up to 13 episodes", yet lists Penguindrum (24). The
  filter held, but the LLM's prose did not.

This is a demo, not a measurement: one run, no benchmark of agent answers.

### Pipeline ([`airflow/dags/anime_recsys_retrain.py`](airflow/dags/anime_recsys_retrain.py))

```
refresh_anilist → build_catalog → spark_etl → data_checks ┬→ load_clickhouse → reconcile_clickhouse
                                                           ├→ train_{popular,als}             (CPU, parallel)
                                                           ├→ train_{ease,multivae,bert}      (pool "gpu", 1 slot)
                                                           └→ content_embeddings              (pool "gpu")
     → merge_metrics → train_ranker → quality_gate_and_promote → reload_api → smoke_test
```

- **Orchestration only.** Airflow does not compute: each task is a container (Spark or
  CUDA image) running one idempotent CLI of this package, started through a Docker socket
  proxy.
- **Quality gate.** It compares the new run with production on full **and** short
  profiles, so "better on average, worse for newcomers" cannot ship. It also checks
  absolute floors and coverage, and requires the run to beat popularity. Promotion is an
  atomic pointer swap (`artifacts/runs/production.json`). A failed run never touches
  production.

## Run it

Without training: `make demo` downloads the trained models and the catalog (1.4 GB,
[Agandser/anime-recsys-artifacts](https://huggingface.co/Agandser/anime-recsys-artifacts))
and starts the API + web UI in Docker on http://localhost:5173.

From scratch:

```bash
cp .env.example .env                 # optional: LLM_API_KEY, ADMIN_TOKEN
make up                              # ClickHouse + Redis
make etl catalog load-ch             # Spark ETL (Docker), AniList enrichment, warehouse
python -m anime_recsys.training.candidates --run-id v2-baselines
python -m anime_recsys.training.content --run-id v2-baselines
python -m anime_recsys.ranking.train --run-id v2-baselines --ablation
make api                             # API :8000 (/docs) + web UI :5173
make airflow                         # Airflow :8080, DAG anime_recsys_retrain
make test lint                       # pytest + ruff
```

The one-off studies behind the Discovery and Serving numbers are in [`experiments/`](experiments).

The raw dataset is [User-Animelist-Dataset](https://huggingface.co/datasets/MRamazan/User-Animelist-Dataset)
(`ratings.csv`, `animes.csv` → `data/mramazan/`). Config: [`configs/pipeline.yaml`](configs/pipeline.yaml).

## Limitations and what I'd do next

- **No timestamps and no watch status** in the source data. That rules out a temporal
  split and sequence models, and "didn't watch" cannot be told apart from "never heard
  of it". Next: build the time-split dataset from the ClickHouse event log the API already
  writes.
- **Russian search is still behind English** (0.46 vs 0.55 on paraphrases): synopses are
  English only. Next: fine-tune the encoder on query–title pairs; the paraphrase generator
  already produces them.
- **The vibe agent is shown, not measured.** One real run; judging mood fit needs
  human or LLM-as-judge labels.
- **The LLM's query rewrite is not benchmarked.** The API balance ran out after 84 of
  706 queries. The rewrite's measured value so far is the safeguards above, not NDCG.
- **Popularity bias everywhere.** The data, the users we learn from and therefore every
  collaborative model lean to popular titles. The ranker shows 84 % head titles for a
  5-rating profile. Collaborative signals cannot judge an item by its content, and the
  content models here (synopsis embeddings, tags) capture topic rather than quality. So the
  only correction is post-ranking: the discovery presets are a popularity-bias mitigation
  in the spirit of popularity-aware re-ranking (Abdollahpouri et al., 2019), measured by
  finds. Judging titles by their plot and form, e.g. with an LLM, is the real fix. It is a
  separate, hard task, out of scope here.
- **Offline ≠ online.** Next: A/B test or interleave over the logged impressions, with
  CTR by position and model version.
