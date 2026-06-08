# GPT reranker interpretation

## Why this layer exists

The local candidate models are strong, but they optimize the dataset task:
recover held-out user-item interactions. That task is not identical to a human
request like "dark detective anime after Monster, but less shounen" or "short
warm slice of life for tonight". MAL ratings are noisy, users watch for random
reasons, and the user-item matrix does not directly encode momentary intent.

The GPT layer is therefore not a replacement for retrieval. It is an
intent-aware control layer over a candidate pool:

1. local models generate a broad candidate union;
2. a GPT intent planner interprets the request and chooses useful signal types;
3. a separate GPT candidater proposes extra titles from the natural-language
   request;
4. proposed GPT titles are matched back into the trained catalog;
5. GPT reranks only catalog candidates and writes short explanations.

This keeps the collaborative models as the source of statistical evidence while
letting the user ask for mood, trope, theme, pacing, exclusions, or examples.

## Candidate model guide used by GPT

The API passes a compact model guide to GPT:

| Signal | Interpretation |
| --- | --- |
| `catboost` | Best general default, but in anonymous profiles some user aggregate features are unavailable. |
| `ease` | Strong item-item audience signal; good for co-watch/franchise evidence, not proof of semantic fit. |
| `als` | Clean small-profile taste signal; useful for franchise-adjacent and taste-adjacent cold-start picks. |
| `bert4rec` | Our RecBole masked-list BERT signal. Available online for anonymous profiles, but weak on short profiles, so treat it as secondary evidence. |
| `external_animerecbert` | External MRamazan AnimeRecBERT-Hybrid signal. Stronger than our BERT4Rec on short anonymous profiles; useful evidence, not a default replacement for CatBoost. |
| `multivae` | Diversity and nonlinear collaborative signal. Available online for anonymous profiles, but should not override precise mood/story constraints. |
| `content` | Broad metadata/content similarity; useful, but noisier than `text_description` for mood/story matching. |
| `text_description` | Strongest local signal for mood, plot, atmosphere, and natural-language constraints. |
| `popular` | Global safety prior; use as confidence/support, not as the main signal for specific asks. |
| `gpt_candidate` | Separate GPT candidate source for niche semantic requests. |

GPT receives per-candidate `signal_ranks` rather than raw uncalibrated scores,
because raw model scores are not comparable across EASE, ALS, BERT4Rec,
external AnimeRecBERT, MultiVAE, content and popularity.

## Serving flow

Endpoint: `POST /recommend/gpt`

Inputs:

- `query`: free-form user request;
- optional `user_ratings`: the same profile seeds used by classic `/recommend`;
- `candidate_pool_size`: how many local candidates are shown to GPT;
- `gpt_candidate_limit`: how many separate GPT candidate proposals to attempt;
- `seed_strategy`: optional override. Default is `auto`, where GPT chooses the
  strategy. Manual values are `profile_only`, `prompt_titles_only`,
  `profile_and_prompt`, and `gpt_candidates_only`.

Before local retrieval, GPT now chooses a seed strategy:

- `profile_only`: build local candidates only from the user's rated profile;
- `prompt_titles_only`: ignore the broader profile and build local candidates
  only from catalog titles explicitly mentioned in the prompt;
- `profile_and_prompt`: mix rated profile and prompt-mentioned titles;
- `gpt_candidates_only`: skip personalized local seeds and rely on global
  context plus catalog-matched GPT candidates.

This lets the system handle requests like "ignore my profile, recommend based
strictly on Monster and Death Note" without requiring a manual UI switch. The
frontend still exposes a small `Seed mode` control for debugging and power
users; `Auto` keeps the GPT-decided behavior.

LLM usage happens only in this endpoint:

- one GPT call for intent planning;
- one GPT call for extra candidates;
- one GPT call for final intent-aware reranking;
- no GPT calls in classic `/recommend`.

The API key must be provided as `ANIME_RECSYS_LLM_API_KEY`; it is not stored in
the repository.

## Manual output audit

I audited the candidate signals on five representative tasks. The script writes
raw output to the ignored local file `artifacts/gpt_reranker_audit.json` for
inspection. The audit is reproducible:

```bash
python scripts/audit_gpt_reranker.py
```

If the API is started with `ANIME_RECSYS_LLM_API_KEY`, the same script also runs
the live GPT endpoint and records `intent`, `selected_models`, `model_weights`,
matched GPT candidates, and final explanations. Without the key, the local
ranker audit still runs and the GPT section records the expected 503 skip.

Profiles:

- psychological/dark: `Death Note`, `Monster`;
- space/adult/cool: `Cowboy Bebop`, `Cowboy Bebop: The Movie`;
- battle/franchise: `Naruto`, `Attack on Titan`, `One Punch Man`;
- cozy/music/drama: `K-ON!`, `K-ON! Season 2`, `Nana`;
- mainstream beginner: no profile, request-only.

Observed behavior:

- `ALS` behaved well for explicit cold-start taste. For `Cowboy Bebop`, it
  surfaced `Samurai Champloo`, `Trigun`, `Akira`, and `Black Lagoon`.
- `text_description` was the best semantic/mood signal. It found space
  sci-fi candidates for `Cowboy Bebop` and music/drama candidates for `K-ON!`
  plus `Nana`.
- `popular` was stable but generic: it repeatedly returned global classics
  such as `Fullmetal Alchemist: Brotherhood`, `Attack on Titan`, and
  `Hunter x Hunter`.
- `EASE` was useful as audience/co-watch evidence, but sometimes jumped to
  broad classics or unrelated high co-watch titles.
- `AnimeRecBERT external` is useful for short anonymous profiles and is exposed
  as a separate signal, but precise mood/story requests still need text and
  catalog evidence.
- `BERT4Rec` and `MultiVAE` are valuable trained neural signals, but in
  anonymous prompt/profile flows they are support/diversity signals rather than
  primary drivers.
- `CatBoost` remains the strongest offline aggregate, but the audit confirms
  the user's hypothesis: optimizing held-out matrix reconstruction can produce
  recommendations that are statistically plausible yet misaligned with a
  momentary human request.
- Request-only tasks have no personalized local profile. In that case the
  server falls back to global popular candidates plus catalog-matched GPT
  candidates. GPT should use `popular` as safety evidence and `gpt_candidate`
  for intent coverage.

Resulting prompt policy:

- For natural-language mood/theme/story requests, weight `text_description`,
  `ALS`, and catalog-matched `gpt_candidate` more heavily.
- For "more like my profile" requests, start with `catboost` and `ALS`.
- For franchise/continuation/co-watch requests, use `EASE` and `ALS`, with
  `catboost` as support.
- For mainstream accessible recommendations, allow `popular` to support the
  final list.
- For anonymous profiles, expect direct ALS/EASE/content/text/popular evidence;
  `external_animerecbert` can be a strong short-profile collaborative signal,
  while `bert4rec` and `multivae` should usually be treated as support.

## GPT test rubric

For each live GPT test, inspect:

- `intent`: should restate the actual user need, including exclusions;
- `seed_strategy`: should decide whether the rated profile, prompt titles, both,
  or only GPT candidates should drive local retrieval;
- `selected_models`: should match the task family;
- `model_weights`: should not over-weight signals absent from the candidate pool;
- `gpt_candidate_matches`: should be catalog titles and should not rely on
  mismatched public MAL ids;
- final reasons: should explain user-intent fit, not merely model score.

Expected signal choices:

| Task | Expected primary signals | Expected support |
| --- | --- | --- |
| Dark psychological after `Death Note` / `Monster` | `text_description`, `gpt_candidate`, `als` | `ease`, `catboost` |
| Adult space sci-fi after `Cowboy Bebop` | `text_description`, `als`, `gpt_candidate` | `catboost`, `ease` |
| Battle/franchise action | `als`, `ease`, `catboost` | `popular`, `text_description` |
| Cozy music / slice of life | `text_description`, `als`, `gpt_candidate` | `content`, `ease` |
| Mainstream beginner | `popular`, `catboost`, `gpt_candidate` | `ease` |
| Explicitly ignore profile, use prompt titles | `text_description`, `gpt_candidate`, `als` | `ease`, `catboost` |

## Live GPT audit result

After tightening the prompt policy and adding server-side signal normalization,
the live GPT endpoint was tested on the five tasks above. The raw audit output
is generated locally by `scripts/audit_gpt_reranker.py` and is not committed.

| Task | Intent quality | Selected signals | Top recommendation pattern |
| --- | --- | --- | --- |
| Dark psychological | Correctly captured dark psychological thriller, excluded action-shounen/comedy | `text_description`, `gpt_candidate`, `als`, `ease`, `content` | `Psycho-Pass`, `Serial Experiments Lain`, `Paranoia Agent`, `Higurashi`, `Steins;Gate` |
| Adult space sci-fi | Correctly captured mature stylish Bebop-like sci-fi/noir and no school romance | `gpt_candidate`, `text_description`, `als`, `ease`, `content` | `Space Dandy`, `Samurai Champloo`, `Trigun`, `Ghost in the Shell SAC`, `Outlaw Star` |
| Battle/franchise | Correctly captured energetic battle shounen plus sequels/mainstream action | `gpt_candidate`, `ease`, `als`, `popular` | `My Hero Academia`, `Jujutsu Kaisen`, `Demon Slayer`, `Chainsaw Man`, `Gurren Lagann` |
| Cozy music | Correctly captured cozy school/music slice-of-life and avoided dark/violent titles | `gpt_candidate`, `text_description`, `als`, `ease`, `content` | `Lucky Star`, `Tari Tari`, `Aria`, `Barakamon`, `Nichijou` |
| Mainstream beginner | Correctly captured safe high-confidence beginner recommendations | `popular`, `catboost`, `gpt_candidate`, `ease`, `als` | `Cowboy Bebop`, `Death Note`, `Attack on Titan`, `Steins;Gate`, `Spirited Away` |

Important fixes from the live audit:

- GPT sometimes returned model ids as `EASE` / `ALS`. The server now normalizes
  model ids to lowercase canonical names.
- GPT sometimes used GPT-candidate evidence in final reasons but forgot to list
  `gpt_candidate` in `selected_models`. The server now repairs this report when
  chosen recommendations have `signal_ranks.gpt_candidate` or
  `candidate_sources` contains `gpt_candidate`.
- The planner/reranker prompt now explicitly prevents `popular`, `bert4rec`,
  `external_animerecbert`, or `multivae` from dominating precise mood/story
  requests without text/intent support.
- GPT now chooses seed strategy before retrieval. The server uses that plan to
  decide whether local candidates come from the full profile, only prompt
  titles, both, or no personalized local seeds.

Verdict: the GPT layer is now using the right signal families for the tested
request types. Remaining quality risk is mostly taste calibration inside a
valid family, not gross signal selection. For example, `Space Dandy` as the top
Bebop-like pick is defensible but debatable for a strict noir request; this is a
reranking taste issue, not a candidate-source failure.

## Guardrails

- GPT cannot directly add arbitrary output titles. The GPT candidater returns
  candidate titles, but the server resolves them to `anime_meta` before they
  enter the pool. Title matching has priority over GPT-provided ids when the
  two disagree, because dataset ids may not be the same as public MAL ids.
- The final GPT reranker is instructed to choose only from the provided
  candidates.
- If the GPT final answer omits enough valid catalog ids, the API fills the
  remainder from the strongest local candidate baseline.
- Adult/Hentai catalog items are filtered out before candidates are exposed.

## Engineering caveat

This does not "fix" offline NDCG. It adds a different serving objective:
responding to explicit user intent. The right evaluation for this layer is
qualitative prompt tests, side-by-side user studies, and eventually online
acceptance, not only held-out matrix reconstruction.
