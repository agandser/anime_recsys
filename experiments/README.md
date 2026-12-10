# Experiments

One-off studies behind the numbers in the main README. They read the trained run
(`artifacts/runs/v2-baselines`) and the lake. Intermediate files go to
`artifacts/experiments/`. Run from the repo root, e.g. `python experiments/rerank_eval.py full`.

Tuning used **val users the ranker was not trained on**. Only the final check touched test.

| script | question | README section |
|---|---|---|
| `baseline_profile.py` | What is each candidate model good at: accuracy, popularity, sequels, exclusive hits? (val) | Ranker, Discovery |
| `ranker_hit_types.py` | Does the ranker keep the niche hits that only ALS finds? (test) | Discovery |
| `rerank_cache.py` | Caches the ranker's top-150 for 5 k fresh val users. Run this first. | — |
| `rerank_eval.py` | Post-ranking heuristics: popularity / franchise penalties, MMR, calibration, RRF, slots | Discovery |
| `gems_eval.py` | Who picks the titles for the find slots | Discovery |
| `depth_eval.py` | How obscure a find may be: the `finds_depth` knob | Discovery |
| `discovery_test.py` | Final check of the presets on test users with the serving code | Discovery |
| `franchise_order_eval.py` | NDCG cost of the `release` / `grouped` franchise order | Serving |
| `neg_signal.py`, `neg_calibration.py`, `neg_rule_cost.py` | Titles from disliked franchises: does a low rating push them down, are they still hits, and what does hiding them cost? | Serving |
| `agent_demo.py` | One real run of the vibe agent; writes [`docs/agent_demo.md`](../docs/agent_demo.md). Needs `LLM_API_KEY` in the environment. | Vibe agent |
