# Anime Recommender Frontend

Streamlit demo for the FastAPI recommendation service.

The UI has two modes:

- **Model ranking**: rank the selected rating profile with CatBoost or an
  individual retrieval signal such as EASE, ALS, BERT4Rec, external
  AnimeRecBERT-Hybrid, MultiVAE, description similarity, content embeddings,
  or popularity.
- **GPT request**: send a natural-language request to the GPT endpoint and show
  intent, seed strategy, catalog-matched GPT candidates, local signal ranks,
  and explanations.

Run locally after starting the API:

```bash
streamlit run frontend/app.py
```

Or run both services:

```bash
docker compose up --build
```

The app uses `ANIME_RECSYS_API_URL`; by default it expects the API at
`http://localhost:8000`.
