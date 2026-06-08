# External AnimeRecBERT-Hybrid Mini Study

## Question

We wanted to check whether the public `MRamazan/AnimeRecBERT-Hybrid` checkpoint adds a useful signal to our cleaned anime recommender pipeline.

The hypothesis was reasonable: AnimeRecBERT-Hybrid injects genre information directly into the BERT-style sequential model, while our default ranker uses metadata, taxonomy, text semantics, and collaborative model scores mostly at the CatBoost stage.

## Protocol

- External model: public `pretrained_bert.pth` from AnimeRecBERT-Hybrid.
- External model data: public `dataset.pkl` with MAL id mappings.
- Our catalog: 4,970 cleaned anime titles.
- Catalog coverage: 100% by MAL `anime_id`.
- Evaluation split: the same sampled ranker/final split used by our CatBoost experiment.
- Candidate protocol: the same candidate set produced by ALS, EASE, MultiVAE, BERT4Rec, content, and popularity generators.
- Additional check: full cleaned catalog scoring, with already-seen titles masked.
- Ranker check: retrain CatBoost with one extra feature, `external_animerecbert_score`.
- Anonymous profile check: simulate the frontend by giving only a small set of
  explicit ratings and evaluating recovery of hidden positive titles.

The published AnimeRecBERT numbers are not used as a direct leaderboard target because their paper/project evaluation uses sampled negatives. Our evaluation is stricter for serving: candidates or full cleaned catalog ranking.

## Standalone Results

| Model / protocol | NDCG@10 | NDCG@20 | HitRate@10 |
| --- | ---: | ---: | ---: |
| External AnimeRecBERT-Hybrid, candidate set | 0.3783 | 0.4014 | 0.5998 |
| External AnimeRecBERT-Hybrid, full cleaned catalog | 0.3774 | 0.3999 | 0.5973 |
| Our cloud BERT4Rec, candidate set | 0.3811 | 0.4058 | 0.6308 |

The external HybridBERT is close to our cloud BERT4Rec, but it does not beat it on our cleaned split.

## Anonymous Profile Results

The anonymous profile protocol is stricter and closer to the Streamlit demo. It
uses a few explicit train-profile ratings as the visible user profile and checks
whether the model ranks the user's held-out positives near the top.

| Model / signal | NDCG@10 | NDCG@20 | HitRate@10 |
| --- | ---: | ---: | ---: |
| CatBoost full | 0.2687 | 0.2995 | 0.4698 |
| CatBoost + external AnimeRecBERT-Hybrid | 0.2662 | 0.2979 | 0.4763 |
| External AnimeRecBERT-Hybrid, positive-only | 0.2456 | 0.2768 | 0.4223 |
| External AnimeRecBERT-Hybrid, signed | 0.1494 | 0.1684 | 0.2593 |
| Our BERT4Rec, positive-only | 0.0356 | 0.0472 | 0.0757 |

This changed the serving decision. The external AnimeRecBERT-Hybrid is much
stronger than our BERT4Rec for short anonymous profiles, so it is now exposed in
the frontend as a separate ranking signal and included as evidence for GPT
reranking. It still does not replace the default CatBoost ranker, because adding
it as a CatBoost feature did not improve NDCG in this protocol.

## Ranker Results

| Ranker variant | NDCG@10 | NDCG@20 | HitRate@10 |
| --- | ---: | ---: | ---: |
| Current default CatBoost | 0.5179 | 0.5272 | 0.7778 |
| CatBoost + external AnimeRecBERT-Hybrid score | 0.5164 | 0.5254 | 0.7773 |

Adding the external score slightly hurts the final ranker. CatBoost assigns it modest importance (`2.42`), below EASE, ALS, our cloud BERT4Rec, MultiVAE, content score, and user activity.

## Interpretation

The experiment supports keeping the current default stack:

- EASE and ALS already capture very strong item-item collaborative structure.
- Our cloud BERT4Rec is competitive with the external HybridBERT under the
  known-user split, but much weaker on short anonymous profiles.
- Genre and item metadata are already used by CatBoost, so the external genre-aware BERT does not add enough independent signal.
- Text-description semantic features are still useful as a different signal family, but they are auxiliary compared with collaborative scores.

The result is useful even though it is mixed: we tested a strong external
reference model, measured it on the same data, and used it where it actually
helps. It is useful as an inspectable short-profile signal, but not as a default
replacement for CatBoost.

## Artifacts

- Evaluation script: `scripts/evaluate_external_animerecbert.py`
- External checkpoint: `artifacts/external_animerecbert/pretrained_bert.pth`
- External mapping dataset: `artifacts/external_animerecbert/dataset.pkl`
- Candidate metrics: `artifacts/external_animerecbert/eval/candidate_metrics.csv`
- Full catalog metrics: `artifacts/external_animerecbert/eval/full_catalog_metrics.csv`
- Ranker-with-external metrics: `artifacts/external_animerecbert/eval_with_ranker/ranker_with_external_metrics.csv`
- Ranker-with-external feature importance: `artifacts/external_animerecbert/eval_with_ranker/ranker_with_external_feature_importance.csv`
- Anonymous profile comparison:
  `artifacts/external_animerecbert/anonymous_ranker_eval/anonymous_external_comparison.csv`
