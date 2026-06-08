# Cloud BERT4Rec + CatBoost comparison

## Setup

- Dataset: cleaned MRamazan/User-Animelist sample.
- Catalog: 4,970 anime after removing noisy specials/recaps/PV and sparse tail.
- Users in train/test matrices: 151,651.
- Cloud GPU: 1x RTX 5090.
- Candidate models in ranker: ALS, Popular, Content, EASE, MultiVAE, BERT4Rec.
- Ranker: CatBoost YetiRank on GPU, 6,000 ranker users, top 100 candidates per model.

## BERT4Rec training

The cloud BERT4Rec run used the full cleaned user set and exported top-500 full-sort scores:

| Metric | Value |
| --- | ---: |
| Valid NDCG@20 | 0.1108 |
| Test NDCG@10 | 0.0813 |
| Test NDCG@20 | 0.1126 |
| Test Recall@20 | 0.2976 |
| Test Recall@50 | 0.5063 |

The validation curve plateaued around epoch 4-6, so the 8-epoch run was enough for this configuration. More epochs with the same architecture are unlikely to help much; a larger architecture or different objective would be the next meaningful experiment.

## AnimeRecBERT reference

AnimeRecBERT is the closest external reference for this project:

- `MRamazan/AnimeRecBERT` reports a BERTRec model trained on 560k users and 54M ratings.
- `MRamazan/AnimeRecBERT-Hybrid` reports the full 1.77M-user / 148M-rating version and adds genre embeddings to BERT item embeddings.
- Both projects remove positional encoding because the dataset has no real temporal order.

Published reference metrics:

| Reference | Dataset scale | Extra item signal | NDCG@10 | NDCG@20 | Recall@10 | Recall@20 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| AnimeRecBERT | 560k users / 54M ratings | item id only | 0.7150 | 0.7270 | 0.9190 | 0.9670 |
| AnimeRecBERT-Hybrid | 1.77M users / 148M ratings | genre embeddings | 0.7714 | 0.7784 | 0.9593 | 0.9863 |
| Our cloud BERT4Rec | 151.7k users / cleaned 4,970-title catalog | item id only | 0.0813 | 0.1126 | 0.1732 | 0.2976 |

This table should not be read as a direct leaderboard. AnimeRecBERT evaluates each held-out positive against 100 sampled random negatives. Our cloud BERT4Rec metrics are from RecBole full-sort evaluation over the cleaned catalog, which is harder and closer to the demo retrieval setting. The useful takeaway is architectural: their genre-aware BERT is a good future candidate, but their published NDCG values are not directly comparable with our full-catalog metrics.

## External AnimeRecBERT-Hybrid checkpoint

We also downloaded and tested the public `pretrained_bert.pth` checkpoint from the AnimeRecBERT-Hybrid Kaggle artifact on our own cleaned catalog and split. The MAL id mapping covered all 4,970 titles in our cleaned catalog, so this is a fair coverage test for our serving scope.

Important caveat: this checkpoint was trained on the broad source dataset family, so the test is not a clean cold benchmark. It is best read as an external pretrained reference / sanity check under our evaluation protocol.

| Model / protocol | NDCG@10 | NDCG@20 | HitRate@10 |
| --- | ---: | ---: | ---: |
| External AnimeRecBERT-Hybrid, candidate set | 0.3783 | 0.4014 | 0.5998 |
| External AnimeRecBERT-Hybrid, full cleaned catalog | 0.3774 | 0.3999 | 0.5973 |
| Our cloud BERT4Rec, candidate set | 0.3811 | 0.4058 | 0.6308 |

The external HybridBERT did not beat our cloud BERT4Rec on this split, despite having genre embeddings inside the BERT architecture. That does not mean genre embeddings are useless; it means that on our cleaned catalog and protocol, the external checkpoint does not add a stronger retrieval signal than the models we already trained and calibrated.

## Ranker comparison

Final ranker run included semantic text features from title descriptions.

| Model / signal | NDCG@10 | NDCG@20 | HitRate@10 |
| --- | ---: | ---: | ---: |
| CatBoost full | 0.5179 | 0.5272 | 0.7778 |
| CatBoost + external AnimeRecBERT-Hybrid score | 0.5164 | 0.5254 | 0.7773 |
| EASE | 0.5127 | 0.5235 | 0.7603 |
| ALS | 0.4390 | 0.4566 | 0.6987 |
| MultiVAE | 0.3876 | 0.4103 | 0.6267 |
| BERT4Rec | 0.3811 | 0.4058 | 0.6308 |
| External AnimeRecBERT-Hybrid | 0.3783 | 0.4014 | 0.5998 |
| Content | 0.1136 | 0.1332 | 0.1930 |
| Popular | 0.1899 | 0.2151 | 0.3543 |

Adding the external AnimeRecBERT-Hybrid score to CatBoost did not improve the ranker:

| Ranker variant | NDCG@10 | NDCG@20 | HitRate@10 |
| --- | ---: | ---: | ---: |
| Current default CatBoost | 0.5179 | 0.5272 | 0.7778 |
| CatBoost retrained with external AnimeRecBERT-Hybrid | 0.5164 | 0.5254 | 0.7773 |

The external score received a modest CatBoost importance of `2.42`, below EASE,
ALS, our cloud BERT4Rec, MultiVAE, content score, and user activity. Because it
makes the final known-user CatBoost ranker slightly worse, it should not replace
the default CatBoost feature set. It is still useful as a separate serving
signal for inspection and GPT evidence, especially after the stricter anonymous
profile evaluation.

Compared with the previous small BERT4Rec (`NDCG@10=0.1049`, `NDCG@20=0.1297` in the ranker ablation), the cloud BERT4Rec is much stronger:

| Signal | Old BERT4Rec | Cloud BERT4Rec |
| --- | ---: | ---: |
| NDCG@10 | 0.1049 | 0.3811 |
| NDCG@20 | 0.1297 | 0.4058 |

## Feature importance

Top CatBoost features:

| Feature | Importance |
| --- | ---: |
| ease_score | 22.84 |
| als_score | 21.36 |
| bert4rec_score | 11.00 |
| multivae_score | 10.48 |
| content_score | 9.22 |
| user_n_rated | 7.34 |
| item_high_rating_share | 2.21 |
| item_train_count | 1.67 |
| popular_score | 1.61 |

Text semantics were included in the final CatBoost run:

- `text_semantic_dot`, `text_semantic_l2`;
- compact user text profile embeddings: `text_user_emb_00` ... `text_user_emb_15`;
- compact item description embeddings: `text_item_emb_00` ... `text_item_emb_15`;
- elementwise user-item semantic interactions: `text_cross_emb_00` ... `text_cross_emb_15`.

The text features came from title descriptions encoded with a sentence-transformer model and reduced to compact ranker features. They do help, but their total contribution is smaller than collaborative model scores. That is expected: synopsis embeddings capture plot/theme similarity, while ratings capture franchise continuation, shared taste, and hidden collaborative structure.

## Interpretation

The cloud BERT4Rec is worth keeping: it is now close to MultiVAE as a single-signal model and has meaningful ranker importance. However, EASE remains the strongest single signal on this cleaned catalog, so the final gain from CatBoost is modest. This is not a failure of BERT4Rec; it means the dataset has a very strong item-item collaborative structure, and the boosting stage mostly learns how to combine EASE, ALS, BERT4Rec, MultiVAE, text semantics, popularity, and user/item statistics without overcomplicating the serving pipeline.

The text embeddings help as auxiliary features, but their importance is lower than collaborative scores. That is expected: descriptions explain themes and plot, while user ratings reveal taste and season/franchise continuation behavior.

Later anonymous-profile testing changed the serving interpretation of the
external AnimeRecBERT-Hybrid checkpoint. It did not improve CatBoost as a
feature, but it was much stronger than our BERT4Rec when the frontend only has a
short explicit rating profile. For that reason it is exposed as an individual
ranking signal and as GPT reranker evidence, while CatBoost remains the default
local ranker.

## Feature audit

Covered signals:

- Collaborative item-item structure: EASE, ALS, MultiVAE, BERT4Rec.
- Popularity and catalog priors: members, favorites, scored_by, rank, popularity, item train counts, high-rating share.
- User profile aggregates: mean/std/min/max rating, activity size, average preferred score/popularity/episodes/year/source frequency.
- Item metadata: type, source frequency, episodes, duration, aired year, sequel flag, rating, score, rank, popularity.
- Taxonomy: genres and detailed tags, plus user-item taxonomy match.
- Semantic text: sentence-transformer synopsis embeddings for user profile, item, and user-item cross features.

Weak / missing signals:

- AnimeRecBERT-Hybrid-style genre embeddings inside BERT itself. We use taxonomy in CatBoost, but our BERT4Rec candidate model is item-id only.
- True full-dataset scale. We train on the cleaned 200k-user sample, not all 1.77M users.
- Explicit sequel graph / franchise graph. We approximate it through title normalization, sequel tags, and serving-time continuation heuristics, but a graph feature would be cleaner.
- Full negative/candidate ablations. We have model-score baselines and feature importance, but not yet leave-one-model-out retraining for each candidate model.
